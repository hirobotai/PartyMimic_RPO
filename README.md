# PartyMimic_RPO

**关节跟踪 · HDMI tiny 16 clip · 800 iteration · 约 30 分钟 · 4096 env · `--pipeline`**

银色是策略输出的 RPO，蓝色是参考机器人。16 段各 4 秒拼成 64 秒；评估 15/16 跑完，归一化回报 0.80（失败的一条是 50 cm 下箱）。这是 `eval_rpo.sh` 的关节回放，不是把 qpos 当动作播放，也还不是下面的人体 26 点。

<p align="center">
  <a href="docs/static/videos/rpo_tiny_bal.mp4">
    <img src="docs/static/rpo_tiny_bal.png" width="720" alt="RPO tiny 800 iterations, 4096 envs">
  </a>
</p>

<video src="docs/static/videos/rpo_tiny_bal.mp4" controls width="720" poster="docs/static/rpo_tiny_bal.png">
  <a href="docs/static/videos/rpo_tiny_bal.mp4">rpo_tiny_bal.mp4</a>
</video>

[hirobotai/PartyMimic_RPO](https://github.com/hirobotai/PartyMimic_RPO) 在 [PartyMimic](https://github.com/Roboparty/PartyMimic) 上训 **RoboParty RPO（23 DoF）**。

训练读的是 **50 Hz HDMI qpos**，不是作者的 G1 / RP1 npz。策略侧沿用 SONIC 那套 **64 维 FSQ 运动码**：关节、遥操作、人体三条编码器，解码器和 critic 只看见量化后的码。人体这条走 **SMPL/SOMA 26 点**（髋相对、Z 朝上），用来接 Pico 一类 VR 人体，而不是把重定向后的机器人关节直接当命令播出去。

上面这条 tiny 视频是 16 条 HDMI 子集、`--pipeline`、4096 环境训到 **800 步**，墙钟大约 **30 分钟**（含本次 CUDA graph 录制）。全量约 14 万条会更久。机器人网格静帧：

<p align="center">
  <img src="docs/static/rpo_sim.png" width="360" alt="RoboParty RPO in MuJoCo">
</p>

本仓库不发布策略权重、训练日志、BONES-SEED 原始动作。G1 / RP1 代码还在，没有附带的 `checkpoints/*.pt`。

更细的步骤在 [`docs/rpo_pipeline.md`](docs/rpo_pipeline.md)。下载细节在 [`docs/hdmi.md`](docs/hdmi.md)。作者原 README 在 [`docs/upstream_README.md`](docs/upstream_README.md)。

## 人体 token 推理

银色实体是 **ONNX 策略输出的 RPO 关节**（`--drive policy`）。蓝色是 **SMPL 26 点人体命令**，沿 clip 的世界轨迹走，不是钉在机器人脚上的第二台机器人。这是推理，不是把 HDMI qpos 回放给关节。

<p align="center">
  <a href="docs/static/videos/rpo_pico.mp4">
    <img src="docs/static/rpo_human_token.png" width="720" alt="ONNX human-token inference: robot from policy, blue SMPL command">
  </a>
</p>

<video src="docs/static/videos/rpo_pico.mp4" controls width="720" poster="docs/static/rpo_human_token.png">
  <a href="docs/static/videos/rpo_pico.mp4">rpo_pico.mp4</a>
</video>

| | 输入 | 输出 |
|---|---|---|
| 人体编码器 | 26 点 + 根 6D；肘关节仍从 HDMI qpos 取 4 个 RPO 角 | 64-d token |
| ONNX actor | `obs_history` + `motion_token` | 23 个 RPO 关节动作 |
| 渲染 | `pico_traj.npz` 的策略位姿 + `ref_soma` | 实体机器人 + 蓝色人 |

没有接上头显时，用打包好的 HDMI clip 的 `.pm_soma.npy` 当人体。真机 Pico 走同一条 26 点，不走「先重定向成全身 qpos 再当命令」。

## 三种运动码

`--token` 默认打开。`env_id % N` 给每条环境固定一个编码器，训练时三种命令一起学：

| mode | 编码器 | 命令从哪来 |
|---|---|---|
| 0 joint | 机器人关节 | HDMI 重定向 qpos（跟踪全身） |
| 1 teleop | 遥操作 | 同样是重定向后的机器人状态，接口不同 |
| 2 human | 人体 | `.pm_soma.npy` 的 26 点；数据集里有 pack 时 `N=3` |

导出 ONNX 只含 decoder。tokenizer（含 human MLP）仍在 `ckpt_*.pt` 里，回放时 `tools/play_token_pico.py` 在 CPU/GPU 上跑编码器，再把 token 喂给 ONNX。

## 数据怎么走

同一条 BVH 两条线，帧都是 **50 Hz**：

```
BONES-SEED BVH (120 Hz)
        │
        ├─ SOMA 重定向（仓库外）→ CSV → HDMI qpos (T, 30)     关节 / 遥操作
        └─ tools/rpo/body/pack 正运动学 → .pm_soma.npy (N, 26, 3)  人体
                    │
                    ▼
          bash scripts/train_rpo.sh --pipeline --token
                    │
                    ├─ bash scripts/eval_rpo.sh          关节回放 / 通用 ONNX
                    └─ tools/play_token_pico.py          人体 26 点 → 机器人动作
                       tools/render.py --ghost human --drive policy
```

`qpos` 一行 30 维：根 xyz + 根四元数 **wxyz** + 23 关节。已经是 50 Hz 的 HDMI 不再重采样。人体 26 点不经过 SOMA，按和 qpos 同一套帧号插值。

全量大约 14 万条。显存不够时用 `filter_hdmi.py` 的 clean，或 `tools/rpo/qpos/make_subset.py` 抽小集做编译冒烟。

## 按功能

| 做什么 | 目录 |
|---|---|
| 下载人体 BVH | `tools/rpo/download/` |
| 机器人 23 关节（CSV → qpos） | `tools/rpo/qpos/` |
| 人体 26 点（BVH → 与 qpos 同帧的 mmap） | `tools/rpo/body/` |
| 分页 FK（Rust `pagekin`） | `tools/rpo/pagekin/` |
| 看骨盆 / 头 / 腕 / 踝 | `tools/rpo/view/` |
| 训练 | `scripts/train_rpo.sh`，网络在 `src/partymimic/` |
| 评估、通用 ONNX | `scripts/eval_rpo.sh`，`tools/export_onnx.py` |
| 人体 token 推理、视频 | `tools/play_token_pico.py`，`tools/render.py` |
| 机器人模型 | `assets/rpo/`（MJCF、URDF、STL，相对路径不要拆） |

重定向不在这个 git 里。

## 命令

`PYTHON` 指向已经装好本仓库依赖的解释器。不要用会另起一套 `.venv` 的 `uv run python`。

```bash
# 下载人体 BVH（自行接受 BONES-SEED 许可，不要把密钥写进仓库）
bash tools/rpo/download/download.sh --file soma_uniform.tar.gz --out-dir /path/to/seed --extract

# 机器人关节：SOMA CSV → HDMI qpos，再滤掉关节跳变
PYTHONPATH=src python tools/rpo/qpos/convert_rpo_soma.py \
  --csv-dir /path/to/rpo_uniform_csv --out-dir /path/to/hdmi/soma_uniform
PYTHONPATH=src python tools/rpo/qpos/filter_hdmi.py \
  --src /path/to/hdmi/soma_uniform --out /path/to/hdmi/soma_uniform_clean

# 人体 26 点：和上面的 qpos 用同一套帧号，写成 .pm_soma.npy
cargo build --release --manifest-path tools/rpo/body/pack/Cargo.toml \
  --target-dir tools/rpo/body/pack/target
tools/rpo/body/pack/target/release/soma_pack pack \
  --bvh-root /path/to/seed/soma_uniform/bvh \
  --qpos-root /path/to/hdmi/soma_uniform \
  --out /path/to/hdmi/soma_uniform --threads 32

# 训练。--pipeline：cuda:0 采集+世界模型，cuda:1 策略+critic，晚 1 个 iteration
# 第一次会编 CUDA graph；可先 --precompile，缓存默认 ~/.cache/partymimic/torchinductor
HDMI=/path/to/hdmi/soma_uniform_clean bash scripts/train_rpo.sh logs/rpo --pipeline

# 评估（关节轨迹 + 通用 ONNX）
HDMI=/path/to/hdmi/soma_uniform_clean bash scripts/eval_rpo.sh logs/rpo

# 人体 26 点推理（需要带 tok.human 的 ckpt，和同一棵 HDMI 树上的 clip）
PYTHONPATH=src python tools/export_onnx.py --robot rpo \
  --ckpt logs/rpo/ckpt_002000.pt --out logs/rpo/rpo_human.onnx
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python tools/play_token_pico.py \
  --onnx logs/rpo/rpo_human.onnx --ckpt logs/rpo/ckpt_002000.pt \
  --motion /path/to/hdmi/soma_uniform/some_clip.npz --out logs/pico_sim
MUJOCO_GL=egl PYTHONPATH=src python tools/render.py \
  logs/pico_sim/pico_traj.npz logs/pico_sim/pico.mp4 \
  --robot rpo --ghost human --drive policy
```

`--pipeline` 叠采集和策略更新，不是为了两边显存均分。无 P2P 时跨卡走 pinned host。`torch.compile` / CUDA graph 不要用 `--eager` 做长训；graph 写不进 `last.pt`。`--resume last.pt` 才能续优化器，`ckpt_*.pt` 往往只有策略。

## 相对上游

训练器、世界模型和 `--pipeline` 是作者的。这里多出来的是 RPO 模型、HDMI 的 qpos 读取、人体 26 点 pack、`pagekin`、上面这几组 `tools/rpo/`，以及关节 / 遥操作 / 人体共用的 64 维运动码。与上游没有共同 commit。
