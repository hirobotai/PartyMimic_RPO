# PartyMimic_RPO

[hirobotai/PartyMimic_RPO](https://github.com/hirobotai/PartyMimic_RPO) 在 [PartyMimic](https://github.com/Roboparty/PartyMimic) 上训 **RoboParty RPO（23 DoF）**。训练读的是 **50 Hz 的 HDMI qpos**，不是作者的 G1/RP1 npz。

本仓库不发布策略权重、训练日志、BONES-SEED 原始动作。G1 / RP1 代码还在，没有附带的 `checkpoints/*.pt`。

更细的步骤在 [`docs/rpo_pipeline.md`](docs/rpo_pipeline.md)。下载细节在 [`docs/hdmi.md`](docs/hdmi.md)。作者原 README 在 [`docs/upstream_README.md`](docs/upstream_README.md)。

## 按功能

| 做什么 | 目录 |
|---|---|
| 下载人体 BVH | `tools/rpo/download/` |
| 机器人 23 关节（CSV → qpos） | `tools/rpo/qpos/` |
| 人体 26 点（BVH → 与 qpos 同帧的 mmap） | `tools/rpo/body/` |
| 看骨盆 / 头 / 腕 / 踝 | `tools/rpo/view/` |
| 训练 | `scripts/train_rpo.sh`，网络在 `src/partymimic/` |
| 评估、ONNX、视频 | `scripts/eval_rpo.sh`，`tools/export_onnx.py` |
| 机器人模型 | `assets/rpo/`（MJCF、URDF、STL，相对路径不要拆） |

同一条 BVH 走两条线，帧都是 50 Hz：SOMA 重定向得到机器人 `qpos`；正运动学得到人体 26 点。重定向不在这个 git 里。

## 命令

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

# 训练 / 评估
HDMI=/path/to/hdmi/soma_uniform_clean bash scripts/train_rpo.sh logs/rpo --pipeline
HDMI=/path/to/hdmi/soma_uniform_clean bash scripts/eval_rpo.sh logs/rpo
```

全量大约 14 万条。显存不够时用过滤后的 clean，或 `tools/rpo/qpos/make_subset.py` 抽一个小集做编译冒烟。正式长训不要加 `--eager`。

## 相对上游

训练器、世界模型和 `--pipeline` 是作者的。这里多出来的是 RPO 模型、HDMI 的 qpos 读取、上面这四组 `tools/rpo/`，以及全身关节和 3 点共用的 64 维运动码。与上游没有共同 commit。
