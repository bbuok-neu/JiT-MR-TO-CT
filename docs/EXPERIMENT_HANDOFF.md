# 实验交接文档（新会话 / 其他 agent 直接读这一份即可继续）

更新：2026-12-12 · 代码分支 `feat/twostage-bezier-controlnet` · 当前提交 `1efcd0b`

## 1. 背景
- 任务：**零样本 MRI→CT 合成**（盆腔，Gold Atlas）。训练只用 CT，从未见过 MRI。
- 数据：训练 `p01–p16`（CT 1508 张，每例 65–115 层，均为下→上扫描）；测试 `p17–p19`（247 对 MR/CT）。MRI 只在测试时输入。
- 方法（无 MIND，两阶段）：
  - **Stage 1**：CT 自监督对比学习，训练结构编码器 `StructuralControlNet`（MONAI ControlNet 主干，浅层 InstanceNorm，`DNS2D` 自相似模块）。两个 Bézier 强度增强视图同坐标为正样本，`down0/1/2` 三层做 PatchNCE。
  - **Stage 2**：冻结编码器，训练 Flow-Matching 扩散 UNet + ControlNet 注入桥（含 `FiLM(t)`）。测试时用 MRI 作条件，50 步 Heun 采样。
- 评测（247 张，Ep59 取值）：Raw / AirClean（`pred<0.02→0`）/ Body（人体前景）三套 PSNR、SSIM、MAE。**主指标看 Body PSNR 与 AirClean。**

## 2. 已完成结果（60+60 ep，同口径）
| 实验 | 设定 | Raw PSNR | Body PSNR / SSIM | AirClean PSNR / SSIM |
|---|---|---|---|---|
| **A5** 🏆 | 仅同切片 PatchNCE（`cross_neg=0, slice_nce=0`） | **27.64** | **23.99 / 0.7246** | **27.75 / 0.8566** |
| A5b | 去 SliceInfoNCE，保留旧跨层 512 | 27.58 | 23.93 / 0.7219 | 27.69 / 0.8549 |
| Full v1 (100+60) | 旧跨层 512 + SliceInfoNCE 0.1 | 27.55 | 23.88 / 0.7214 | 27.66 / 0.8552 |
| A4 去 InstanceNorm | | 27.55 | 23.87 | 27.66 |
| A2 解冻 Stage1 | | 27.53 | 23.85 | 27.65 |
| A6 去 FiLM(t) | | 27.49 | 23.85 | 27.61 |
| A5a 仅去跨层负样本 | 保留 SliceInfoNCE | 27.48 | 23.81 | 27.59 |
| A3 去 DNS2D | | 27.33 | 23.58 | 27.43 |
参考：Full v1 100+100 ep = Raw 27.57 / Body 23.95。完整报告见 Drive 的 `ablation_study_report.md`。

**结论**：DNS2D 最关键；FiLM(t)、冻结主干有益；移除 `SliceInfoNCE` 是 A5 提点主因（训练 `slice_nce`≈0.004，验证≈0.14，明显过拟合）；旧跨层负样本略有害。
**旧跨层实现的缺陷**：跨患者没有高度过滤，跨层没有平面半径屏蔽；同层半径还写成特征图格子数（三层对应原图 5/10/20 px）。

## 3. 当前任务（未完成）
**`A5c_unified_filtered_cross_neg`**：在 A5 基础上只改跨层/跨患者负样本，其余不动：
- 同层负样本规则不变（格子数 `min_neg_distance=5`），`slice_nce_weight=0`；
- 跨层与跨患者统一用归一化高度 `|Δz_norm| ≥ 0.25`（`--slice_height_norm --unified_height_filter --min_slice_distance 0.25`）；
- 跨层负样本加平面屏蔽，归一化坐标半径 `0.10`（`--patchnce_cross_radius_norm 0.10`），跨层 512 个。
- 对照 A5：`A5c > A5`（Body > 23.99）则用 A5c 作最终配置。单测已通过（`cross_neg=0` 时与旧 A5 损失逐位一致）。
- **阻塞**：Colab 额度几乎用完，且 G4 / L4 申请都返回 `Precondition check failed`（缺货或额度不足）。目前无在线实例，无需释放。
- 后续（视额度）：最优配置跑 Full v2（Stage1 100 + Stage2 120 ep）；补 MIND-ControlNet、CycleGAN、CUT 基线。

## 4. 代码、数据与存储
| 内容 | 位置 |
|---|---|
| 代码 | GitHub `git@github.com:bbuok-neu/JiT-MR-TO-CT.git`，分支 `feat/twostage-bezier-controlnet`（SSH 免密，本机已配） |
| 数据集 | Drive `MyDrive/mr2ct_project/dataset.zip`（解压后 `dataset/{ct/train,ct/test,mr/test}`） |
| 权重与结果 | Drive `MyDrive/mr2ct_project/outputs_ablations/<实验名>/`：`stage1|stage2/checkpoint-best.pth`、`stage2/eval_images.tar.gz`、`summary.json`、日志 |
| 完整报告与对比图 | 同目录 `ablation_study_report.md`、`ablation_a5_2x2_comparison.png` |
| 本地副本 | `c:\Users\bbuok\supervised-mr2ct\colab_sync\outputs_ablations\` |
| Full v1 / Stage1 基准权重 | Drive `mr2ct_project/outputs_twostage/`（`stage1_patchnce`、`stage2_diffusion`） |

## 5. 全链路操作
**挂载 Drive**：用 `rclone`（远端名 `gdrive`）。配置文件 `%APPDATA%\rclone\rclone.conf`，使用 GCP 项目 `vhvyvgh` 自建 Desktop OAuth 客户端（不要用 rclone 默认公共客户端，会被限流）。**该文件含 token，不入库。**丢失时重做：下载客户端 JSON，运行 `rclone authorize drive <client_id> <client_secret>`，在 Chrome 点允许。Windows 上用 `~/.local/bin/rclone.exe`，需设 `HTTP(S)_PROXY=http://127.0.0.1:7897`。

**申请算力**：MCP `google-colab`（官方 Remote MCP，项目 `vhvyvgh`）。`create_runtime`（L4 或 G4，`SHAPE_STANDARD`）。缺货时间隔 2–3 分钟重试。**不要用旧的 `colab-mcp` 浏览器扩展。**

**新实例引导**（`execute_code`，约 1 分钟）：
1. 本机把 `rclone.conf` 经 `PUT {url}/api/contents/content/.rclone.conf`（头 `X-Colab-Runtime-Proxy-Token`）传到实例；实例内移到 `/root/.config/rclone/rclone.conf`。
2. `curl https://rclone.org/install.sh | bash`；`pip install monai tensorboard`。
3. `git clone --depth 1 -b feat/twostage-bezier-controlnet https://github.com/bbuok-neu/JiT-MR-TO-CT.git /content/JiT-MR-TO-CT-contrastive-patchnce`
4. `rclone copy gdrive:mr2ct_project/dataset.zip /content/data`，解压到 `/content/data/dataset`。

**训练**（`run_ablations.py` 顺序执行 Stage1→Stage2→评测，每组 `summary.json`）：
```
python -u run_ablations.py --data_path /content/data/dataset \
  --repo_dir /content/JiT-MR-TO-CT-contrastive-patchnce --full_stage1_ckpt "" \
  --abl_root /content/abl_work/outputs_ablations --epochs 60 --only A5c_unified_filtered_cross_neg
```
可用实验名见 `build_ablation_specs`。加新实验就在该函数里加一项。A2/A6 需要 `--full_stage1_ckpt` 指向 Full v1 的 Stage1 权重。

**保活（关键）**：账号是 Colab Pro，**无 WebSocket 连接时实例约 30–45 分钟被回收**。必须在本机运行 `tools/colab_ws_runner.py`（保持 Jupyter WebSocket，自动重连）：
```
python -u tools/colab_ws_runner.py --auth runtime_auth.json --code tools/ws_job_a5c.py --state ws_state.json --log ws.log --sync-dir <本地同步目录>
```
`runtime_auth.json` 含 `url/token/expireTime`（来自 `create_runtime`/`get_runtime`）。代理 token 约 1 小时过期，**每 30 分钟调用 `get_runtime` 并覆盖该 json**。`ws_job_a5c.py` 在实例内跑队列，每 120 秒把新的 `checkpoint-*.pth`、`DONE`、`summary.json` 实时同步到 Drive；重启后自动从 Drive 恢复断点续训。

**评测/汇总**：`run_ablations.py` 在 Ep30 与 Ep59 的 `eval_images` 上算 247 张三套指标，写 `summary.json`。出图用 `eval_images.tar.gz`（含 `*_ct_pred.png`、`*_ct_true.png`）。

## 6. 踩坑清单
- Windows `curl.exe` 过代理会 TLS 失败，下载用 Python；`git push` 用 SSH，不用 HTTPS。
- 本机后台服务偶尔重启，会中断监控任务，实例断连超 45 分钟就会被回收；所以断点必须实时同步 Drive。
- 单次 `execute_code` 超过约 3 分钟会超时，长任务一律走 WebSocket 脚本。
- 对比 A5 时，不要同时改同层半径，否则无法归因。
- 额度紧张时：只跑 `A5c` 一组（约 4.3 小时，约 8 CU）。
