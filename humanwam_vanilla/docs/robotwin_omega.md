# HumanWAM-Vanilla + VGGT-Omega 微调 RoboTwin Clean

从仓库的 `humanwam_vanilla/` 目录执行。使用 W0 mid10k 初始化、EEF16 和 32 步动作 chunk，当前帧输入三个相机，未来 8 帧只预测头部。

## 1. 环境与本地资源

已有兼容环境时，设置下面两个 Python 路径即可。新环境用官方脚本，系统依赖见 [Vanilla 环境说明](environment.md)。

~~~bash
bash scripts/setup_environment.sh train
# 需要在本机评测时再装仿真环境
bash scripts/setup_environment.sh sim

export TRAIN_PY="/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/HumanNet/.venv/train/bin/python"
export SIM_PY="/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/HumanNet/.venv/sim/bin"
export PYTHON_BIN="$TRAIN_PY"

# Omega 只装进训练环境。使用 WSA1.5 固定的版本。
uv pip install --python "$TRAIN_PY" --no-deps \
  'vggt-omega @ git+https://github.com/facebookresearch/vggt-omega.git@48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6'
uv pip install --python "$TRAIN_PY" 'opencv-python<4.12'
"$TRAIN_PY" -c 'from vggt_omega.models import VGGTOmega; print("Omega import OK")'
~~~

Vanilla 固定使用 NumPy 1.26，所以上面的 OpenCV 版本也需要兼容 NumPy 1.x。

~~~bash
ROOT=/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206
export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/magic_repo/MagicBot-VGA/checkpoints"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export ROBOTWIN_ROOT="$ROOT/WSA-p/third_party/RoboTwin"

INIT=/实际路径/HumanWAM-Vanilla-Base/midtrained/step_010000.pt
OMEGA="$ROOT/DATASET/model/vggt-omega/vggt_omega_1b_256_text.pt"
test -s "$INIT" && test -s "$OMEGA"
~~~

- **转换版 Wan**使用 `model.redirect_common_files=true`。缓存根下的 `DiffSynth-Studio/Wan-Series-Converted-Safetensors/` 应有 `Wan2.2_VAE.safetensors` 和 `models_t5_umt5-xxl-enc-bf16.safetensors`。
- **原版 Wan**使用 `model.redirect_common_files=false`。对应 `Wan-AI/Wan2.2-TI2V-5B/` 下的 `Wan2.2_VAE.pth` 与 `models_t5_umt5-xxl-enc-bf16.pth`。两种方式的 tokenizer 都在 `Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/`。
- `INIT` 使用 HumanWAM 的原生 `.pt`，包含 Video、Action MoT 和 proprio 权重。WSA-L 导出的 safetensors 不能直接作为这个入口的初始化文件。
- 已有仿真代码和资产时可以跳过 `prepare_resources.sh`。`ROBOTWIN_ROOT` 要包含 `envs/`、`assets/`、`description/`。评测容器内用 `vulkaninfo --summary` 检查 NVIDIA GPU。搬动资产后，在实际仿真根目录用仿真 Python 执行 `script/update_embodiment_config_path.py`。

## 2. 准备数据、归一化和文本缓存

### A. 已有 Vanilla 官方数据和合并缓存

复制 [paths.example.yaml](../configs/paths.example.yaml) 到 `configs/local/robotwin.paths.yaml`。填 50 个 Clean 子数据集、Vanilla 归一化统计量、文本缓存、合并视频缓存和训练配方中的指令 manifest。训练入口用 [robotwin_omega.yaml](../configs/robotwin_omega.yaml)，它继承原 `robotwin.yaml`。

合并 MP4 路径直接从已有 T-canvas 取末帧头部，不额外解码原始相机。只存 VAE latent 的缓存没有 RGB 目标，启用 3D 蒸馏时需要合并像素缓存或原视频。

### B. 使用已有 RoboTwin-LeRobot-v30-eef 原视频

`REPO_LIST` 每行一个 Clean LeRobotV3 子数据集目录。下面适配 WSA 使用的 `head_camera / left_camera / right_camera` 以及 `observation.state.endpose / observation.action.endpose`。假设源动作是**世界坐标下左右臂各 xyz+wxyz+夹爪**，Vanilla processor 沿用自己的世界到相机变换。

同一 T5、tokenizer、128 token 和 task prompt 的旧 WSA-L 文本缓存可以复用。以下用 WSA 的预计算脚本补缺失项。这里采用原任务文本，配置中关闭 Vanilla 归档配方的额外物体指令 manifest。

~~~bash
REPO_LIST=/实际路径/robotwin_clean_repo_ids.txt
TEXT_CACHE=/实际路径/robotwin_text_cache
WSA="$ROOT/WSA-p"
WSA_PY=/root/miniconda3/envs/mot/bin/python

PYTHONPATH="$WSA/src" "$WSA_PY" "$WSA/tools/precompute_text_embeds.py" \
  --repo-id-file "$REPO_LIST" --text-embedding-cache-dir "$TEXT_CACHE" \
  --model-cache-dir "$DIFFSYNTH_MODEL_BASE_PATH" \
  --tokenizer-model-id "$DIFFSYNTH_MODEL_BASE_PATH/Wan-AI/Wan2.1-T2V-1.3B" \
  --redirect-common-files true --context-len 128 \
  --dtype bfloat16 --device cuda --batch-size 4 --overwrite false
~~~

如果使用原版 `.pth`，将上面的 redirect 和训练命令中的 redirect 都设为 `false`。

生成配置：

~~~bash
mkdir -p configs/local
"$TRAIN_PY" - "$REPO_LIST" "$TEXT_CACHE" <<'PY'
import json
from pathlib import Path
import sys

from omegaconf import OmegaConf
from humanwam.config import load_config

roots = [Path(x.strip()).resolve() for x in Path(sys.argv[1]).read_text().splitlines()
         if x.strip() and not x.lstrip().startswith("#")]
if not roots or len(set(roots)) != len(roots):
    raise ValueError("需要至少一个数据集目录，且不能重复")
infos = [json.loads((root / "meta/info.json").read_text())["features"] for root in roots]
camera_keys = [f"observation.images.{name}"
               for name in ("head_camera", "left_camera", "right_camera")]
state_key, action_key = "observation.state.endpose", "observation.action.endpose"

def chw(shape):
    if len(shape) != 3:
        raise ValueError(f"Unexpected camera shape: {shape}")
    if shape[-1] == 3:
        return [3, shape[0], shape[1]]
    if shape[0] == 3:
        return list(shape)
    raise ValueError(f"Expected RGB: {shape}")

images = []
for key in camera_keys:
    shapes = [chw(info[key]["shape"]) for info in infos]
    if any(shape != shapes[0] for shape in shapes[1:]):
        raise ValueError(f"Camera dimensions vary across dataset roots: {key}")
    images.append(dict(key=key.rsplit(".", 1)[-1], lerobot_key=key,
                       raw_shape=shapes[0], shape=[3, 256, 352]))
for key in (state_key, action_key):
    if any(info[key]["shape"] != [16] for info in infos):
        raise ValueError(f"Expected native EEF16: {key}")

cfg = load_config("configs/robotwin_omega.yaml")
train = cfg.data.train
train.dataset_dirs = [str(root) for root in roots]
train.shape_meta.images = images
train.shape_meta.state[0].lerobot_key = state_key
train.shape_meta.action[0].lerobot_key = action_key
train.processor.shape_meta = OmegaConf.to_container(train.shape_meta, resolve=True)
train.pretrained_norm_stats = None
train.merged_video_cache_dir = None
train.concat_multi_camera = "robotwin_tshape_384x352"
train.object_conditioned_instruction_manifest = None
train.text_embedding_cache_dir = str(Path(sys.argv[2]).resolve())
train.text_embedding_fallback_cache_dirs = []
cfg.dataloader_require_merged_cache = False
cfg.dataloader_fail_on_cache_miss = False
OmegaConf.save(cfg, "configs/local/robotwin_omega_eef.yaml")
PY
~~~

`pretrained_norm_stats=null` 会在训练启动时按 Vanilla 的相机坐标动作变换计算统计量，保存为 `输出目录/dataset_stats.json`。同语义、同数据的 Vanilla 统计量可复用；WSA-L 的世界坐标统计量需要重新计算。原视频路径在运行时组装相同尺寸的 W0 T-canvas，没有档案配方的二次 MP4 编码，因此不是官方结果的 bit-exact 复现。

## 3. 启动微调

先用一张卡跑两步：

~~~bash
CONFIG=configs/local/robotwin_omega_eef.yaml

NPROC_PER_NODE=1 bash scripts/train.sh \
  --config "$CONFIG" --init-checkpoint "$INIT" \
  "model.future_3d.omega_checkpoint_path=$OMEGA" \
  model.redirect_common_files=true \
  model.mot_compile_blocks=false model.vae_compile_encoder=false \
  batch_size=1 num_workers=0 dataloader_timeout=0 \
  max_steps=2 save_every=2 log_every=1 \
  paths.output_dir=./runs/robotwin-omega-smoke
~~~

留意 `Loaded frozen VGGT-Omega teacher` 和 `loss_3d`。如果该 batch 的未来末帧全是 padding，`loss_3d` 是 0。正式训练示例：

~~~bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NPROC_PER_NODE=8 bash scripts/train.sh \
  --config "$CONFIG" --init-checkpoint "$INIT" \
  "model.future_3d.omega_checkpoint_path=$OMEGA" \
  model.redirect_common_files=true \
  batch_size=2 gradient_accumulation_steps=1 \
  paths.output_dir=./runs/robotwin-omega-clean
~~~

每卡 batch 2 是起跑设置，GPU 峰值尚未实测。官方缓存路径把 `--config "$CONFIG"` 换成 `--config configs/robotwin_omega.yaml --paths configs/local/robotwin.paths.yaml`。多机分别设置 `NNODES`、`NODE_RANK`、`MASTER_ADDR` 和 `MASTER_PORT`。

保持相同数据和初始化权重，用下列开关做对照：

| 模式 | 配置 |
|---|---|
| 原 Vanilla | `model.future_3d.enabled=false` |
| 仅 3D 蒸馏 | `model.future_3d.enabled=true model.future_3d.action_reads_3d=false` |
| 3D 蒸馏 + 动作读取 | 默认，两个开关均为 `true` |

关闭 3D 时沿用原模型、随机数路径和推理。只做蒸馏时，训练包含 3D loss，动作推理走原有视频缓存。启用动作读取时，推理先生成头部未来视频，再一次性构建逐层 Video + 3D KV cache，供动作去噪复用。VGGT-Omega 不参与评测。

首次启用 3D 用 `--init-checkpoint` 加载旧权重并新建优化器。中断同一实验后，用相同配置和拓扑及 `--resume runs/robotwin-omega-clean/checkpoints/state/step_XXXXXX` 恢复。

## 4. 评测保存的权重

~~~bash
RUN="$(realpath runs/robotwin-omega-clean)"
STEP=step_010000
BUNDLE="$RUN/eval_bundle_$STEP"
mkdir -p "$BUNDLE"
ln -s "$RUN/checkpoints/weights/$STEP.pt" "$BUNDLE/model.pt"
ln -s "$RUN/config.yaml" "$BUNDLE/config.yaml"
ln -s "$RUN/dataset_stats.json" "$BUNDLE/dataset_stats.json"

"$SIM_PY" scripts/eval_robotwin.py \
  --robotwin-root "$ROBOTWIN_ROOT" --policy-python "$TRAIN_PY" \
  --config "$BUNDLE/config.yaml" --checkpoint "$BUNDLE/model.pt" \
  --stats "$BUNDLE/dataset_stats.json" \
  --tasks adjust_bottle --phase clean --episodes 1 --seed 0 \
  --output "$RUN/eval_clean_smoke_$STEP"
~~~

单任务通过后，按官方入口跑全部 50 个任务。Random 把 `clean` 改成 `random`，使用新的输出目录。

~~~bash
POLICY_PYTHON="$TRAIN_PY" SIM_PYTHON="$SIM_PY" \
  bash scripts/eval_robotwin.sh "$BUNDLE" clean "$RUN/eval_clean_$STEP"
~~~
## 5. W0 IDM 实验开关

| 配置 | 默认 | 实验行为 |
|---|---|---|
| `model.teacher_forcing` | `true` | `false` 时，原条件视频分支的未来帧对每个训练样本都加噪。训练掩码、当前观测和各项损失仍用原实现。 |
| `model.parallel_denoising` | `false` | `true` 时，每轮用一次联合 MoT 前向推进视频和动作。启用的 3D query 每轮重新读取当前带噪视频，无独立去噪步骤。 |

训练时在原命令末尾追加 `model.teacher_forcing=false` 即可做全带噪条件消融。直接调用 `scripts/eval_robotwin.py` 时，加 `--parallel-denoising` 或 `--no-parallel-denoising` 可以在同一 checkpoint 上切换评测模式。省略参数时沿用保存的模型配置。两个开关都使用默认值时，仍实例化原 `FastWAMIDM`。

## 双 ARX5 目标统计量评测

从 `humanwam_vanilla/` 执行。ARX5 repo 列表每行写一个 LeRobotV3 子数据集目录，相对路径以列表文件所在目录为基准。统计基于独立的 ARX5 demonstrations，沿用 Aloha run 的 EEF 坐标变换、动作窗口和统计加权。两套数据的 EEF 语义和头部相机外参应一致。

~~~bash
RUN=/实际路径/Aloha训练输出
STEP=step_020000
ARX5_REPOS=/实际路径/arx5_repo_list.txt
ARX5_STATS_DIR="$PWD/runs/arx5-calibration"
POLICY_PYTHON=../.venv/train/bin/python

"$POLICY_PYTHON" scripts/compute_robotwin_norm_stats.py \
  --config "$RUN/config.yaml" \
  --repo-list "$ARX5_REPOS" \
  --output-dir "$ARX5_STATS_DIR"
~~~

如果数据列名不同，可给统计命令加 `--state-key` 和 `--action-key`。两列仍需是相同语义的 EEF16。输出目录需为新目录，统计过程使用 CPU，无需模型权重或文本缓存。

评测前激活 RoboTwin 仿真环境，设好 `ROBOTWIN_ROOT` 和原评测所需的 Wan 本地缓存变量。`--embodiment` 需要当前 RoboTwin 安装的本体表中存在 `ARX-X5`，并且可访问其资产。

~~~bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES=0 python scripts/eval_robotwin.py \
  --robotwin-root "$ROBOTWIN_ROOT" --policy-python "$POLICY_PYTHON" \
  --config "$RUN/config.yaml" --checkpoint "$RUN/checkpoints/weights/$STEP.pt" \
  --embodiment ARX-X5 ARX-X5 0.6 \
  --stats "$ARX5_STATS_DIR/dataset_stats.json" \
  --phase clean --tasks adjust_bottle --episodes 1 --seed 0 \
  --output "$ARX5_STATS_DIR/eval_adjust_bottle"
~~~

多卡评测时，每个分片传相同的 `--embodiment ARX-X5 ARX-X5 0.6` 和目标 stats，保留原来的分片种子与单独的输出目录。
