# RPO HDMI 数据下载

端到端流程（训练 / 评估 / 机器路径）见 [`rpo_pipeline.md`](rpo_pipeline.md)。下文只写 **BONES-SEED 怎么下、怎么转成 qpos**。

PartyMimic trains RPO from **any4hdmi qpos** (`manifest.json` + `motions/**/*.npz`, `qpos` shape `(T, 30)` = root xyz + wxyz + 23 joints, 50 Hz). It does **not** redistribute BONES-SEED. Accept the [BONES-SEED license](https://bones.studio/info/seed-license) on the dataset page before downloading.

Do not put access tokens, cookies, or signed URLs in this repo or in command logs.

## What to download

Source dataset: [bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed) (also on [ModelScope](https://www.modelscope.cn/datasets/bones-studio/seed)).

| Archive | Contents | Used for |
|---|---|---|
| `soma_uniform.tar.gz` (~42 GB) | SOMA Uniform human BVH, 120 Hz | RPO HDMI after retarget + convert |
| `soma_proportional.tar.gz` (~42 GB) | SOMA proportional BVH | same pipeline, different body scale |
| `g1.tar.gz` (~22 GB) | Unitree G1 CSV | G1 PartyMimic library (`tools/data/build_library.sh`), not RPO HDMI |

RPO training in this tree uses **soma_uniform → RPO HDMI**, not the G1 CSV.

## Download

ModelScope is the default (no login in the script). Hugging Face is gated: accept terms in the browser, then `hf auth login` in your shell if you pass `--source hf`. The script never prints redirect URLs.

```bash
# ~42 GB BVH archive, 8-way Range download, resume-safe parts
bash tools/rpo/download/download.sh --file soma_uniform.tar.gz --out-dir /path/to/seed --extract

# Hugging Face instead of ModelScope
bash tools/rpo/download/download.sh --file soma_uniform.tar.gz --out-dir /path/to/seed --source hf --extract
```

After extract you should have `/path/to/seed/soma_uniform/bvh/**/*.bvh` (~142k clips). Keep the tar if you want to re-extract; it is not needed at train time.

If a download fails, set `https_proxy` in the shell only; do not commit proxy settings.

## BVH → RPO CSV (outside this repo)

HDMI qpos is RPO 23-DoF, not raw SOMA BVH. Retarget with the local SOMA Retargeter checkout: BVH in, RPO CSV out (cm + euler deg, 120 Hz, 23 joint columns). That step is GPU IK and is **not** copied into PartyMimic.

Expected CSV header after the frame index and 6 root columns: the names in `src/partymimic/rpo/rpo_constants.py` (`JOINT_NAMES`).

## CSV → HDMI npz (this repo)

```bash
PYTHONPATH=src python tools/rpo/qpos/convert_rpo_soma.py \
  --csv-dir /path/to/rpo_uniform_csv \
  --out-dir /path/to/hdmi/soma_uniform
```

Writes `out-dir/manifest.json` (`format_version` 2, `timestep` 0.02) and `out-dir/motions/**/*.npz` with `qpos`. Skip-if-exists, so you can run it while retarget is still writing CSVs.

Single BeyondMimic-style CSV (meters, root xyzw), e.g. getup at 30 Hz:

```bash
PYTHONPATH=src python tools/rpo/qpos/convert_rpo_csv.py \
  --source-csv /path/to/getup_supin2prone.csv \
  --out-dir /path/to/hdmi/getup
```

Optional remux to lean BeyondMimic npz (not used for RPO train): `tools/rpo/qpos/hdmi_qpos_to_lean.py`.

Human 26-point pack (same frames as `qpos`, no second retarget): `tools/rpo/body/pack`. See [`rpo_pipeline.md`](rpo_pipeline.md).

## Robot description (in this repo)

RPO files live under `assets/rpo/` (Roboparty product description):

- `mjcf/rpo.xml` — simulated model (PartyMimic / MuJoCo Warp)
- `urdf/rpo.urdf` — URDF, meshes via `../meshes/*.STL`
- `meshes/*.STL`
- `mjcf/rpo_terrain.xml`, `mjcf/rpo_stairs.xml`, `terrain_assets/`

No G1/RP1 policy weights (`.pt`) are shipped.

## Train

```bash
HDMI=/path/to/hdmi/soma_uniform bash scripts/train_rpo.sh logs/rpo_hdmi --pipeline
```

Full soma_uniform is large (tens of millions of frames). If MotionLib does not fit, use `filter_hdmi.py` or `make_subset.py`. `--pipeline` overlaps collection on cuda:0 with the policy update on cuda:1. `train_rpo.sh` defaults to `--amp none`; pass `--amp bf16` when the GPU supports it.

## Layout

```
seed/soma_uniform/bvh/     # downloaded, 120 Hz human
rpo_uniform/*.csv          # SOMA Retargeter output, 120 Hz RPO
hdmi/soma_uniform/
  manifest.json            # format_version 2, qpos_dim 30, timestep 0.02
  motions/**/*.npz         # qpos (T, 30) 50 Hz  →  PartyMimic --motion_dir
  .pm_soma.npy             # optional (N, 26, 3) body points, same row order
  .pm_soma_quat.npy        # optional (N, 4) hips quat wxyz
```
