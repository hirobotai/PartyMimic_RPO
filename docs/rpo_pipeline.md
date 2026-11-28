# RPO HDMI 全流程

这份说明是 **hirobotai/PartyMimic_RPO** 实际走通的路径：用 PartyMimic 的训练器，读 **any4hdmi qpos**，训 **RoboParty RPO（23 DoF）**。  
作者原版 README（G1 / RP1、4090 配方）备份在 [`docs/upstream_README.md`](upstream_README.md)。上游代码： [Roboparty/PartyMimic](https://github.com/Roboparty/PartyMimic)。

不要把 token、cookie、签名 URL 写进仓库或日志。本仓库不包含 `.pt` 权重、训练 `logs/`、BONES-SEED 原始数据。

## 数据流

```
BONES-SEED soma_uniform.tar.gz     许可：BONES-SEED，自行下载
        │  tools/download_hdmi.sh
        ▼
soma_uniform/bvh/**/*.bvh          人体 BVH，120 Hz
        │  SOMA Retargeter（本仓库外，GPU IK）
        ▼
rpo_uniform/**/*.csv               RPO 23 关节，cm + euler deg，120 Hz
        │  tools/data/hdmi/convert_rpo_soma.py
        ▼
hdmi/soma_uniform/                 format_version 2，qpos (T,30)，50 Hz
        │  tools/data/hdmi/filter_hdmi.py
        ▼
hdmi/soma_uniform_clean/           关节相邻帧 ≤ 0.5 rad
        │  可选 make_subset.py → soma_tiny（16 条，编译/冒烟）
        ▼
bash scripts/train_rpo.sh          --robot rpo  load_hdmi
        ▼
last.pt（含 critic + optimizer）
        │  bash scripts/eval_rpo.sh
        ▼
eval.json + rpo.onnx + traj.npz + rpo.mp4
```

`qpos` 一行 30 维：根位置 xyz + 根四元数 **wxyz** + 23 个关节（顺序见 `src/partymimic/rpo/rpo_constants.py` 的 `JOINT_NAMES`）。控制周期 **50 Hz**（`CONTROL_DT = 0.02`）。已经是 50 Hz 的 HDMI 不再重采样。

单条 BeyondMimic 风格 CSV（米、根 xyzw，例如 getup 30 Hz）：

```bash
PYTHONPATH=src python tools/data/hdmi/convert_rpo_csv.py \
  --source-csv /path/to/getup_supin2prone.csv \
  --out-dir /path/to/hdmi/getup
```

可选、训练不用：`tools/data/hdmi_qpos_to_lean.py` 把 HDMI 改写成 lean BeyondMimic npz。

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
bash tools/download_hdmi.sh --file soma_uniform.tar.gz --out-dir /path/to/seed --extract
```

更细的源、体积、`g1.tar.gz`：[`docs/hdmi.md`](hdmi.md)。

BVH → RPO CSV 需要本机的 SOMA Retargeter，不在这个 git 里。CSV 表头在帧号和 6 列根之后必须等于 `JOINT_NAMES`。

## 转 HDMI、过滤、抽子集

```bash
PYTHONPATH=src python tools/data/hdmi/convert_rpo_soma.py \
  --csv-dir /path/to/rpo_uniform_csv \
  --out-dir /path/to/hdmi/soma_uniform

PYTHONPATH=src python tools/data/hdmi/filter_hdmi.py \
  --src /path/to/hdmi/soma_uniform \
  --out /path/to/hdmi/soma_uniform_clean

PYTHONPATH=src python tools/data/hdmi/make_subset.py \
  --src /path/to/hdmi/soma_uniform_clean \
  --out /path/to/hdmi/soma_tiny --n 16
```

`filter_hdmi.py`：有限、形状 `(T,30)`、关节相邻差 ≤ 0.5 rad（本地 `soma_uniform_clean` 约 1.7 万条）。  
全量 `soma_uniform` 大约 14 万条；lazy FK 显存随帧数涨，显存不够就用 clean 或 tiny。

## 训练

```bash
# 冒烟 / 先编译（tiny）
HDMI=/path/to/hdmi/soma_tiny \
  TORCHINDUCTOR_COMPILE_THREADS=8 \
  bash scripts/train_rpo.sh logs/rpo_tiny --pipeline --num_envs 128 --warmup_steps 8 \
  --iterations 80 --ckpt_every 80 --log_every 10

# 续训：last.pt 带 world model / policy / critic / 三个 optimizer
HDMI=/path/to/hdmi/soma_tiny \
  TORCHINDUCTOR_COMPILE_THREADS=8 \
  bash scripts/train_rpo.sh logs/rpo_tiny --pipeline --num_envs 4096 --pi_batch 4096 --wm_batch 4096 \
  --warmup_steps 8 --resume logs/rpo_tiny/last.pt --iterations 800 --ckpt_every 200 --log_every 10
```

`scripts/train_rpo.sh` 已带 `--amp none --num_envs 256 --wrist_* 0`。

| 开关 | 作用 |
|---|---|
| `--pipeline` | 作者双卡：cuda:0 采集+世界模型，cuda:1 策略+critic，晚 1 个 iteration；卡间拷贝走 pinned host memory |
| `--eager` | 关掉 `torch.compile` 和 CUDA graph，只适合压力测试 |
| `--resume last.pt` | 续权重和优化器。`ckpt_*.pt` 往往只有策略，不能 `--init` 当完整 ckpt |
| `TORCHINDUCTOR_COMPILE_THREADS` | inductor 编译线程数，按机器内存自行设置 |

作者论文配方是单卡、默认环境数、不强制 `--pipeline`。`--pipeline` 用来叠采集和策略更新，不是为了两边显存均分。

`torch.compile` 的 CUDA graph **不能**写进 `last.pt`。AOTAutograd 缓存跨进程序列化会失败，**新进程几乎都要再编译**。正式长训不要加 `--eager`。

编译期不要并行开多个训练进程。

## 评估 / 部署 / 看视频

```bash
HDMI=/path/to/hdmi/soma_tiny bash scripts/eval_rpo.sh logs/rpo_tiny
```

内部顺序：`partymimic.evaluate`（写 `traj.npz`、`eval.json`）→ `tools/export_onnx.py` → `tools/play_onnx.py` → 有 ffmpeg 时 `tools/render.py`。  
渲染已去掉 RPO MJCF 自带地面和第二层 floor 的 z-fight，并关掉 haze。

## Git



`origin` = 本仓库；`upstream` = 作者仓库（只拉不推）。
