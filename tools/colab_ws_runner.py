"""Persistent Jupyter WebSocket client for Google Colab API runtimes.

Keeps a live Jupyter kernel WebSocket connection open (identical to Colab's own
frontend / google-colab-cli), streams live training stdout/stderr to a local log,
automatically reconnects with refreshed tokens from auth_json before the 1-hour
proxy token expires, and immediately downloads finished ablation summaries/logs
to local disk as soon as each experiment completes.
"""

import argparse
import json
import os
import sys
import time
import urllib.parse
import uuid

import requests
import websocket


def load_auth(auth_path: str):
    with open(auth_path, "r", encoding="utf-8") as f:
        return json.load(f)


def api_headers(token: str):
    return {
        "X-Colab-Runtime-Proxy-Token": token,
        "Content-Type": "application/json",
    }


def ensure_kernel(auth_path: str, state_path: str) -> str:
    auth = load_auth(auth_path)
    base = auth["url"].rstrip("/")
    tok = auth["token"]

    if os.path.exists(state_path):
        st = json.load(open(state_path, "r", encoding="utf-8"))
        kid = st.get("kernel_id")
        if kid:
            r = requests.get(f"{base}/api/kernels/{kid}", headers=api_headers(tok), timeout=30)
            if r.status_code == 200:
                print(f"[WS] Reusing existing kernel {kid} (state={r.json().get('execution_state')})", flush=True)
                return kid

    r = requests.post(f"{base}/api/kernels", headers=api_headers(tok), json={"name": "python3"}, timeout=30)
    r.raise_for_status()
    kid = r.json()["id"]
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump({"kernel_id": kid, "created_at": time.time()}, f)
    print(f"[WS] Created new kernel {kid}", flush=True)
    return kid


def download_remote(auth_path: str, remote_path: str, local_path: str) -> bool:
    auth = load_auth(auth_path)
    base = auth["url"].rstrip("/")
    tok = auth["token"]
    rp = remote_path.lstrip("/")
    url = f"{base}/files/{rp}"
    try:
        r = requests.get(url, headers={"X-Colab-Runtime-Proxy-Token": tok}, timeout=120, stream=True)
        if r.status_code != 200:
            print(f"[SYNC] Skip /{rp} (HTTP {r.status_code})", flush=True)
            return False
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        n = 0
        with open(local_path, "wb") as out:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    out.write(chunk)
                    n += len(chunk)
        print(f"[SYNC] Downloaded /{rp} ({n / 1e6:.2f} MB) -> {local_path}", flush=True)
        return True
    except Exception as e:
        print(f"[SYNC] Error downloading /{rp}: {e}", flush=True)
        return False


def sync_experiment(auth_path: str, exp_name: str, local_root: str):
    remote_root = "content/abl_work/outputs_ablations"
    download_remote(auth_path, f"{remote_root}/ablation_summary.md", os.path.join(local_root, "ablation_summary.md"))
    download_remote(auth_path, f"{remote_root}/ablation_queue.log", os.path.join(local_root, "ablation_queue.log"))
    for rel in ["summary.json", "DONE", "stage1.log", "stage2.log"]:
        download_remote(
            auth_path,
            f"{remote_root}/{exp_name}/{rel}",
            os.path.join(local_root, exp_name, rel),
        )


def make_execute_request(code: str, session_id: str) -> tuple[str, str]:
    msg_id = str(uuid.uuid4())
    msg = {
        "header": {
            "msg_id": msg_id,
            "username": "colab-api",
            "session": session_id,
            "msg_type": "execute_request",
            "version": "5.3",
        },
        "parent_header": {},
        "metadata": {},
        "content": {
            "code": code,
            "silent": False,
            "store_history": False,
            "user_expressions": {},
            "allow_stdin": False,
            "stop_on_error": True,
        },
        "buffers": [],
        "channel": "shell",
    }
    return msg_id, json.dumps(msg)


def run_ws_loop(auth_path: str, code_path: str, state_path: str, log_path: str, sync_dir: str):
    session_id = str(uuid.uuid4())
    kernel_id = ensure_kernel(auth_path, state_path)
    code = open(code_path, "r", encoding="utf-8").read()
    sent_execute = False
    exec_msg_id = None
    finished = False
    synced_exps = set()

    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    log_fp = open(log_path, "a", encoding="utf-8", buffering=1)

    def log_line(text: str):
        ts = time.strftime("%H:%M:%S")
        for ln in text.splitlines():
            line = f"[{ts}] {ln}"
            print(line, flush=True)
            log_fp.write(line + "\n")

    while not finished:
        auth = load_auth(auth_path)
        base = auth["url"].rstrip("/")
        tok = auth["token"]
        parsed = urllib.parse.urlparse(base)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        ws_url = f"{ws_scheme}://{parsed.netloc}/api/kernels/{kernel_id}/channels?session_id={session_id}"
        headers = [f"X-Colab-Runtime-Proxy-Token: {tok}"]
        conn_start = time.time()

        log_line(f"[WS] Connecting to {ws_url} (sent_execute={sent_execute}) ...")
        ws = None
        try:
            ws = websocket.create_connection(
                ws_url,
                header=headers,
                origin=base,
                timeout=60,
                enable_multithread=False,
            )
            ws.settimeout(30)
            log_line("[WS] Connected!")

            if not sent_execute:
                exec_msg_id, payload = make_execute_request(code, session_id)
                ws.send(payload)
                sent_execute = True
                log_line(f"[WS] Sent execute_request msg_id={exec_msg_id}")

            last_ping = time.time()
            while True:
                # Proactively reconnect every 40 minutes to pick up refreshed token
                if time.time() - conn_start > 2400:
                    log_line("[WS] 40m elapsed; recycling socket to load refreshed token...")
                    break

                # Periodic WebSocket ping to keep proxy/NAT socket alive
                if time.time() - last_ping > 25:
                    ws.ping()
                    last_ping = time.time()

                try:
                    raw = ws.recv()
                except websocket.WebSocketTimeoutException:
                    continue

                if not raw:
                    log_line("[WS] Empty frame / closed by peer; will reconnect...")
                    break

                try:
                    msg = json.loads(raw)
                except Exception:
                    continue

                mtype = msg.get("msg_type") or msg.get("header", {}).get("msg_type", "")
                parent_id = msg.get("parent_header", {}).get("msg_id")
                content = msg.get("content", {})

                if mtype == "stream":
                    txt = content.get("text", "")
                    if txt:
                        log_line(txt.rstrip("\n"))
                        # Auto-sync completed experiment immediately!
                        for line in txt.splitlines():
                            if "[DONE] " in line and " finished in " in line:
                                exp = line.split("[DONE] ", 1)[1].split(" ", 1)[0].strip()
                                if exp and exp not in synced_exps:
                                    synced_exps.add(exp)
                                    log_line(f"[SYNC] Detected completion of {exp}; pulling artifacts to Windows...")
                                    sync_experiment(auth_path, exp, sync_dir)
                elif mtype == "error":
                    tb = "\n".join(content.get("traceback", []))
                    log_line(f"[KERNEL ERROR] {content.get('ename')}: {content.get('evalue')}\n{tb}")
                    if parent_id == exec_msg_id:
                        finished = True
                        break
                elif mtype == "execute_reply" and parent_id == exec_msg_id:
                    status = content.get("status")
                    log_line(f"[WS] execute_reply status={status}")
                    finished = True
                    break
                elif mtype == "status" and parent_id == exec_msg_id:
                    st = content.get("execution_state")
                    if st == "idle":
                        log_line("[WS] Target execution returned to idle.")
                        # Confirm completion by checking if queue is still running
                        finished = True
                        break

        except Exception as e:
            log_line(f"[WS] Socket error: {type(e).__name__}: {e}")
            # Check if runtime is still alive before reconnecting
            try:
                auth2 = load_auth(auth_path)
                r = requests.get(
                    f"{auth2['url'].rstrip('/')}/api/kernels/{kernel_id}",
                    headers=api_headers(auth2["token"]),
                    timeout=15,
                )
                if r.status_code == 404:
                    log_line("[WS] Kernel/runtime returned 404 — exiting loop.")
                    break
            except Exception:
                pass
            time.sleep(5)
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass

    # Final summary sync
    download_remote(
        auth_path,
        "content/abl_work/outputs_ablations/ablation_summary.md",
        os.path.join(sync_dir, "ablation_summary.md"),
    )
    log_line("[WS] Runner exiting cleanly.")
    log_fp.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--auth", required=True)
    p.add_argument("--code", required=True)
    p.add_argument("--state", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--sync-dir", required=True)
    args = p.parse_args()
    run_ws_loop(args.auth, args.code, args.state, args.log, args.sync_dir)
