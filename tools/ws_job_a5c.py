import glob
import os
import subprocess
import sys
import tarfile
import threading
import time

repo_dir = "/content/JiT-MR-TO-CT-contrastive-patchnce"
ra_path = os.path.join(repo_dir, "run_ablations.py")
abl_root = "/content/abl_work/outputs_ablations"
os.makedirs(abl_root, exist_ok=True)
qlog = os.path.join(abl_root, "ablation_queue_a5c.log")

stop_evt = threading.Event()
sync_lock = threading.Lock()
synced_mtimes = {}


def rclone_sync_file(local_path: str, rel_from_abl: str):
    dst = f"gdrive:mr2ct_project/outputs_ablations/{rel_from_abl}"
    cmd = [
        "rclone", "copyto", local_path, dst,
        "--drive-chunk-size", "128M",
        "--retries", "3",
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode == 0:
        sz = os.path.getsize(local_path) / 1e6
        print(f"[DRIVE-LIVE] Synced {rel_from_abl} ({sz:.1f} MB)", flush=True)
        return True
    else:
        print(f"[DRIVE-LIVE WARN] Failed {rel_from_abl}: {p.stdout[-200:]}", flush=True)
        return False


def live_drive_sync_loop():
    """Continuously backs up newly written checkpoints/DONE/logs to Drive so restarts never lose work."""
    watch_patterns = [
        "*/stage1/checkpoint-best.pth",
        "*/stage1/checkpoint-last.pth",
        "*/stage1/DONE",
        "*/stage2/checkpoint-best.pth",
        "*/stage2/checkpoint-last.pth",
        "*/stage2/DONE",
        "*/summary.json",
        "*/DONE",
    ]
    while not stop_evt.wait(120):
        with sync_lock:
            for pat in watch_patterns:
                for p in glob.glob(os.path.join(abl_root, pat)):
                    try:
                        st = os.stat(p)
                        # Wait until file hasn't been written for >=5s to avoid mid-write copy
                        if time.time() - st.st_mtime < 5:
                            continue
                        key = (st.st_mtime_ns, st.st_size)
                        if synced_mtimes.get(p) != key and st.st_size > 0:
                            rel = os.path.relpath(p, abl_root).replace("\\", "/")
                            if rclone_sync_file(p, rel):
                                synced_mtimes[p] = key
                    except Exception as e:
                        print(f"[DRIVE-LIVE ERR] {p}: {e}", flush=True)


def heartbeat():
    while not stop_evt.wait(60):
        try:
            gpu = subprocess.check_output(
                "nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader",
                shell=True,
                text=True,
            ).strip()
        except Exception as e:
            gpu = f"gpu_err={e}"
        latest_line = ""
        logs = sorted(glob.glob(f"{abl_root}/*/stage*.log"), key=os.path.getmtime)
        if logs:
            try:
                lines = [ln.strip() for ln in open(logs[-1], errors="replace").read().splitlines() if ln.strip()]
                if lines:
                    latest_line = f"{os.path.relpath(logs[-1], abl_root)} | {lines[-1][:180]}"
            except Exception:
                pass
        print(f"[HEARTBEAT] GPU=({gpu}) | {latest_line}", flush=True)


def restore_from_drive(exp_name: str):
    src = f"gdrive:mr2ct_project/outputs_ablations/{exp_name}"
    dst = os.path.join(abl_root, exp_name)
    os.makedirs(dst, exist_ok=True)
    # Check if remote dir exists first
    chk = subprocess.run(["rclone", "lsf", src], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if chk.returncode == 0 and chk.stdout.strip():
        print(f"[DRIVE-RESUME] Restoring existing progress for {exp_name} from Drive...", flush=True)
        p = subprocess.run(
            ["rclone", "copy", src, dst, "--transfers", "8", "--drive-chunk-size", "128M", "-v"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        print("\n".join(p.stdout.splitlines()[-10:]), flush=True)
        # Pre-seed synced_mtimes so we don't immediately re-upload restored files
        for dp, _, fns in os.walk(dst):
            for fn in fns:
                fp = os.path.join(dp, fn)
                st = os.stat(fp)
                synced_mtimes[fp] = (st.st_mtime_ns, st.st_size)


def archive_and_upload_to_drive(exp_name: str):
    with sync_lock:
        exp_dir = os.path.join(abl_root, exp_name)
        s2_dir = os.path.join(exp_dir, "stage2")
        ev_dir = os.path.join(s2_dir, "eval_images")
        tar_path = os.path.join(s2_dir, "eval_images.tar.gz")
        if os.path.isdir(ev_dir) and not os.path.exists(tar_path):
            print(f"[DRIVE] Packing {ev_dir} -> {tar_path} ...", flush=True)
            with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
                tf.add(ev_dir, arcname="eval_images")
            print(f"[DRIVE] Packed eval_images.tar.gz ({os.path.getsize(tar_path)/1e6:.1f} MB)", flush=True)

        dst = f"gdrive:mr2ct_project/outputs_ablations/{exp_name}"
        cmd = [
            "rclone", "copy", exp_dir, dst,
            "--exclude", "checkpoint-last.pth",
            "--exclude", "eval_images/**",
            "--transfers", "8",
            "--drive-chunk-size", "128M",
            "--stats", "15s",
            "--stats-one-line",
            "-v",
        ]
        print(f"[DRIVE] Final upload {exp_name} -> {dst} ...", flush=True)
        t0 = time.time()
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        dt = time.time() - t0
        tail = "\n".join(p.stdout.splitlines()[-12:])
        print(f"[DRIVE] Upload {exp_name} rc={p.returncode} in {dt:.1f}s\n{tail}", flush=True)
        # Clean up temporary checkpoint-last.pth on Drive once experiment is DONE
        for stg in ["stage1", "stage2"]:
            subprocess.run(
                ["rclone", "deletefile", f"{dst}/{stg}/checkpoint-last.pth"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )


t_hb = threading.Thread(target=heartbeat, daemon=True)
t_hb.start()
t_sync = threading.Thread(target=live_drive_sync_loop, daemon=True)
t_sync.start()

exps = ["A5c_unified_filtered_cross_neg"]
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"

print("=== STARTING FOREGROUND WS ABLATION QUEUE (A5c, LIVE DRIVE SYNC) ===", flush=True)
try:
    for exp in exps:
        restore_from_drive(exp)
        cmd = [
            "python", "-u", ra_path,
            "--data_path", "/content/data/dataset",
            "--repo_dir", repo_dir,
            "--full_stage1_ckpt", "",
            "--abl_root", abl_root,
            "--epochs", "60",
            "--only", exp,
        ]
        with open(qlog, "a") as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=repo_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Ablation {exp} failed with exit code {rc}")
        archive_and_upload_to_drive(exp)
finally:
    stop_evt.set()

print("=== A5c ABLATION QUEUE & DRIVE SYNC COMPLETED ===", flush=True)

