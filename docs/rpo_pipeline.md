# RPO HDMI 全流程

这份说明是 **hirobotai/PartyMimic_RPO** 实际走通的路径：用 PartyMimic 的训练器，读 **any4hdmi qpos**，训 **RoboParty RPO（23 DoF）**。  
作者原版 README（G1 / RP1、4090 配方）备份在 [`docs/upstream_README.md`](upstream_README.md)。上游代码： [Roboparty/PartyMimic](https://github.com/Roboparty/PartyMimic)。

不要把 token、cookie、签名 URL 写进仓库或日志。本仓库不包含 `.pt` 权重、训练 `logs/`、BONES-SEED 原始数据。

## 数据流

```
BONES-SEED soma_uniform.tar.gz          许可：BONES-SEED，自行下载
        │  tools/rpo/download/download.sh
        ▼
soma_uniform/bvh/**/*.bvh               人体 BVH，120 Hz
        │                                    │
        │ SOMA Retargeter（本仓库外）         │ tools/rpo/body/pack
        ▼                                    ▼
rpo_uniform/**/*.csv                    .pm_soma.npy
RPO 23 关节，120 Hz                     26 个人体点，和 qpos 同帧
        │  tools/rpo/qpos/convert_rpo_soma.py
        ▼
hdmi/soma_uniform/                      format_version 2，qpos (T,30)，50 Hz
        │  tools/rpo/qpos/filter_hdmi.py
        ▼
hdmi/soma_uniform_clean/                关节相邻帧 ≤ 0.5 rad
        │  可选 tools/rpo/qpos/make_subset.py → soma_tiny
        ▼
bash scripts/train_rpo.sh               --robot rpo  load_hdmi
        ▼
last.pt（含 critic + optimizer）
        │  bash scripts/eval_rpo.sh
        ▼
eval.json + rpo.onnx + traj.npz + rpo.mp4
```

`qpos` 一行 30 维：根位置 xyz + 根四元数 **wxyz** + 23 个关节（顺序见 `src/partymimic/rpo/rpo_constants.py` 的 `JOINT_NAMES`）。控制周期 **50 Hz**（`CONTROL_DT = 0.02`）。已经是 50 Hz 的 HDMI 不再重采样。

单条 BeyondMimic 风格 CSV（米、根 xyzw，例如 getup 30 Hz）：

```bash
PYTHONPATH=src python tools/rpo/qpos/convert_rpo_csv.py \
    --source-csv /path/to/getup_supin2prone.csv \
    --out-dir /path/to/hdmi/getup
```

可选、训练不用：`tools/rpo/qpos/hdmi_qpos_to_lean.py` 把 HDMI 改写成 lean BeyondMimic npz。

人体 26 点不经过 SOMA。`tools/rpo/body/pack` 对 BVH 做正运动学，留髋、脊柱、头、肩臂手、腿脚共 26 个点，减掉髋、改成米和 Z 朝上，再按和 `qpos` 同一套 120→50 Hz 插值。结果是数据集根目录的 `.pm_soma.npy`（N, 26, 3）和 `.pm_soma_quat.npy`（N, 4），行号用现成的 `.pm_qpos_off.npy`。Python 对照脚本是 `tools/rpo/body/extract_soma_bvh.py`。

## 机器人文件（本仓库）

`assets/rpo/` 是 Roboparty 的 RPO 描述，相对路径不要拆开：

| 路径 | 用途 |
|---|---|
| `mjcf/rpo.xml` | PartyMimic / MuJoCo Warp 仿真 |
| `urdf/rpo.urdf` | URDF，mesh 为 `../meshes/*.STL` |
| `meshes/*.STL` | 视觉 / 碰撞 |
| `mjcf/rpo_terrain.xml`、`rpo_stairs.xml`、`terrain_assets/` | 地形 MJCF |

训练读 MJCF。URDF 给部署 / 其它仿真用。RPO 没有手腕，`--wrist_payload 0 --wrist_kernel 0`。

G1 / RP1 的 **代码和资源仍在**（`src/partymimic/g1*`、`rp1`）。去掉的只是作者附带的 `checkpoints/*.pt`。

## 下载人体库

先在 [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) 接受许可。默认走 ModelScope，脚本不打印跳转链接。Hugging Face 用 `--source hf`，在自己终端 `hf auth login`，不要把密钥写进文件。

```bash
bash tools/rpo/download/download.sh --file soma_uniform.tar.gz --out-dir /path/to/seed --extract
```

更细的源、体积、`g1.tar.gz`：[`docs/hdmi.md`](hdmi.md)。

BVH → RPO CSV 用 SOMA Retargeter，不在这个 git 里。CSV 表头在帧号和 6 列根之后必须等于 `JOINT_NAMES`。

## 转 HDMI、过滤、抽子集

```bash
PYTHONPATH=src python tools/rpo/qpos/convert_rpo_soma.py \
  --csv-dir /path/to/rpo_uniform_csv \
  --out-dir /path/to/hdmi/soma_uniform

PYTHONPATH=src python tools/rpo/qpos/filter_hdmi.py \
  --src /path/to/hdmi/soma_uniform \
  --out /path/to/hdmi/soma_uniform_clean

PYTHONPATH=src python tools/rpo/qpos/make_subset.py \
  --src /path/to/hdmi/soma_uniform_clean \
  --out /path/to/hdmi/soma_tiny --n 16
```

`filter_hdmi.py`：有限、形状 `(T,30)`、关节相邻差 ≤ 0.5 rad。  
全量 `soma_uniform` 大约 14 万条；lazy FK 显存随帧数涨，显存不够就用 clean 或 tiny。

## 训练

```bash
HDMI=/path/to/hdmi/soma_uniform_clean bash scripts/train_rpo.sh logs/rpo --pipeline

# 续训：last.pt 带 world model / policy / critic / 三个 optimizer
HDMI=/path/to/hdmi/soma_uniform_clean bash scripts/train_rpo.sh logs/rpo \
  --pipeline --resume logs/rpo/last.pt --iterations 12000
```

`scripts/train_rpo.sh` 默认 `--amp none`、`--wrist_* 0`。支持 bf16 的卡可再传 `--amp bf16`。`num_envs` / batch 按显存自行加大。

| 开关 | 作用 |
|---|---|
| `--pipeline` | 作者可选双卡：cuda:0 采集+世界模型，cuda:1 策略+critic，晚 1 个 iteration |
| `--eager` | 关掉 `torch.compile` 和 CUDA graph，只适合短测 |
| `--precompile` | 跑到 CUDA graph 录完就退出，把 inductor/triton 缓存写到 `~/.cache/partymimic/torchinductor`；之后同样形状的训练进程复用，不必每次编 15 min |
| `--resume last.pt` | 续权重和优化器。`ckpt_*.pt` 往往只有策略，不能 `--init` 当完整 ckpt |

作者论文配方是单卡、默认环境数、不强制 `--pipeline`。`--pipeline` 用来叠采集和策略更新，不是为了两边显存均分。

CUDA graph **不能**写进 `last.pt`。inductor 缓存默认在 `~/.cache/partymimic/torchinductor`（不要用 `/tmp`，重启会丢）。第一次仍要编；先跑 `--precompile --pipeline`，以后同 `--num_envs` / `--amp` / batch 的进程走缓存。`PM_COMPILE_THREADS` 随主机内存自动封顶（不要用 PyTorch 默认的 nproc）。qpos pack 在 MemAvailable 够时预载进 RAM（`PM_MOTION_PRELOAD=0` 可改回 mmap）。两卡无 P2P 时跨卡仍走 pinned host。正式长训不要加 `--eager`。

## 评估 / 部署 / 看视频

```bash
HDMI=/path/to/hdmi/soma_tiny bash scripts/eval_rpo.sh logs/rpo_tiny
```

内部顺序：`partymimic.evaluate`（写 `traj.npz`、`eval.json`）→ `tools/export_onnx.py` → `tools/play_onnx.py` → 有 ffmpeg 时 `tools/render.py`。  
渲染已去掉 RPO MJCF 自带地面和第二层 floor 的 z-fight，并关掉 haze。README 页顶的 [`rpo_tiny_bal.mp4`](static/videos/rpo_tiny_bal.mp4) 是 16 条 tiny、4096 env、800 iteration、约 30 分钟的关节跟踪。

人体 26 点推理不要走 `play_onnx.py`（那是关节接口）。ckpt 里要有 `tok.human`，ONNX 只含 decoder：

```bash
PYTHONPATH=src python tools/export_onnx.py --robot rpo \
  --ckpt logs/rpo/ckpt_002000.pt --out logs/rpo/rpo_human.onnx
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python tools/play_token_pico.py \
  --onnx logs/rpo/rpo_human.onnx --ckpt logs/rpo/ckpt_002000.pt \
  --motion /path/to/hdmi/soma_uniform/some_clip.npz --out logs/pico_sim
MUJOCO_GL=egl PYTHONPATH=src python tools/render.py \
  logs/pico_sim/pico_traj.npz logs/pico_sim/pico.mp4 \
  --robot rpo --ghost human --drive policy
```

`--ghost human` 画 SMPL 人；`--drive policy` 用策略关节，不是把 HDMI qpos 播给机器人。示例视频：[`docs/static/videos/rpo_pico.mp4`](static/videos/rpo_pico.mp4)。

## Git

本仓库与上游 [Roboparty/PartyMimic](https://github.com/Roboparty/PartyMimic) 没有共同 commit。`origin` 指向本仓库，`upstream` 指向作者仓库（只拉不推）。
