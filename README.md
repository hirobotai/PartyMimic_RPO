# PartyMimic_RPO

**关节跟踪 · HDMI tiny 16 clip · 800 iteration · 约 30 分钟 · 4096 env · `--pipeline`**

银色是策略，蓝色是参考。16 段各 4 秒拼成 64 秒；评估 15/16 跑完，归一化回报 0.80。

<p align="center">
  <a href="docs/static/videos/rpo_tiny_bal.mp4">
    <img src="docs/static/rpo_tiny_bal.png" width="720" alt="RPO tiny 800 iterations, 4096 envs">
  </a>
</p>

<video src="docs/static/videos/rpo_tiny_bal.mp4" controls width="720" poster="docs/static/rpo_tiny_bal.png">
  <a href="docs/static/videos/rpo_tiny_bal.mp4">rpo_tiny_bal.mp4</a>
</video>

[hirobotai/PartyMimic_RPO](https://github.com/hirobotai/PartyMimic_RPO)：在 [PartyMimic](https://github.com/Roboparty/PartyMimic) 上接 **RoboParty RPO（23 DoF）**，训练数据是 **any4hdmi qpos（50 Hz）**，不是作者的 G1/RP1 npz。

**流程说明（下载 → 重定向 → HDMI → 训练 → MuJoCo/ONNX）：** [`docs/rpo_pipeline.md`](docs/rpo_pipeline.md)  
**数据源与下载命令：** [`docs/hdmi.md`](docs/hdmi.md)  
**作者原 README：** [`docs/upstream_README.md`](docs/upstream_README.md)

本仓库 **不发布** 策略权重（`.pt`）、训练日志、BONES-SEED 原始动作。G1 / RP1 **代码仍在**，只是没有附带的 `checkpoints/*.pt`。

## 机器人

`assets/rpo/`：`mjcf/rpo.xml`、`urdf/rpo.urdf`、`meshes/*.STL`。训练用 MJCF；URDF 给部署。不要拆相对路径。

## 最短路径

```bash
# 1) 人体 BVH（需自行接受 BONES-SEED 许可；不要把密钥写进仓库）
bash tools/download_hdmi.sh --file soma_uniform.tar.gz --out-dir /path/to/seed --extract

# 2) BVH → RPO CSV：SOMA Retargeter（本 git 外）

# 3) CSV → HDMI qpos
PYTHONPATH=src python tools/data/hdmi/convert_rpo_soma.py \
  --csv-dir /path/to/rpo_uniform_csv --out-dir /path/to/hdmi/soma_uniform
PYTHONPATH=src python tools/data/hdmi/filter_hdmi.py \
  --src /path/to/hdmi/soma_uniform --out /path/to/hdmi/soma_uniform_clean

# 4) 训练（双卡加 --pipeline；正式长训不要 --eager）
HDMI=/path/to/hdmi/soma_uniform_clean bash scripts/train_rpo.sh logs/rpo --pipeline

# 5) 评估 / ONNX / 可选 MP4
HDMI=/path/to/hdmi/soma_uniform_clean bash scripts/eval_rpo.sh logs/rpo
```

全量 HDMI 约 14 万条，显存不够时用 `filter_hdmi.py` 后的 clean，或 `make_subset.py` 抽 tiny 做编译冒烟。

## 相对上游

训练器、世界模型、`--pipeline` 都是作者的。这里多出来的是：`load_hdmi`、`--robot rpo`、`assets/rpo`、HDMI 转换/过滤、`--eager`。与上游没有共同 commit。
