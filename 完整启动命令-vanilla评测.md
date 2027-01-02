apt-get install -y python3.10-dev

## 训练

bash -lc '
set -euo pipefail

ROOT=/inspire/hdd/global_user/zhangjianing-253108140206
REPO="$ROOT/Humanet-extension"
cd "$REPO/humanwam_vanilla"

export PYTHON_BIN="$REPO/.venv/train/bin/python"
export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning"
export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/dataset/model/checkpoints"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NPROC_PER_NODE=8

TEACHER_FORCING=false

CONFIG="$REPO/humanwam_vanilla/configs/local/robotwin_omega_eef.yaml"
INIT="$ROOT/dataset/model/human-wam/midtrained/step_010000.pt"
OMEGA="$ROOT/dataset/model/vggt_omega_1b_256_text.pt"
RUN_DIR="./runs/joint-from-midtrian-clean-$(date +%Y%m%d-%H%M%S)"

exec bash scripts/train.sh \
  --config "$CONFIG" \
  --init-checkpoint "$INIT" \
  "model.future_3d.omega_checkpoint_path=$OMEGA" \
  model.redirect_common_files=true \
  "model.teacher_forcing=$TEACHER_FORCING" \
  batch_size=32 \
  gradient_accumulation_steps=1 \
  num_epochs=10 \
  max_steps=null \
  "paths.output_dir=$RUN_DIR"
'

## 评测


bash -lc '
set -eo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
conda activate mot
set -u

ROOT=/inspire/hdd/global_user/zhangjianing-253108140206
REPO="$ROOT/Humanet-extension"
cd "$REPO/humanwam_vanilla"

SIM_PYTHON="$CONDA_PREFIX/bin/python"
POLICY_PYTHON="$REPO/.venv/train/bin/python"

export ROBOTWIN_ROOT="/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/WSA-p/third_party/RoboTwin"
export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/dataset/model/checkpoints"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CC=/usr/bin/gcc

RUN="/inspire/hdd/global_user/zhangjianing-253108140206/Humanet-extension/humanwam_vanilla/runs/joint-from-midtrain_v2-clean-20261227-060223"
STEP=step_021480
STEPS=10
SAVE_VIDEO=0
SETTING=clean
DENOISE=serial
DENOISE_ARG=--parallel-denoising
if [[ "$DENOISE" == serial ]]; then
  DENOISE_ARG=--no-parallel-denoising
fi

OUT="$RUN/eval_${SETTING}_${STEP}_${DENOISE}_8gpu_$(date +%Y%m%d-%H%M%S)"
CONFIG="$RUN/config.yaml"
CKPT="$RUN/checkpoints/weights/$STEP.pt"
STATS="$RUN/dataset_stats.json"

for file in "$CONFIG" "$CKPT" "$STATS"; do
  if [[ ! -s "$file" ]]; then
    printf "缺少文件 %s\n" "$file" >&2
    exit 1
  fi
done

"$POLICY_PYTHON" -c "from pathlib import Path; import humanwam; p = Path(humanwam.__file__); print(p); assert p.samefile(Path.cwd() / \"src/humanwam/__init__.py\"), p"

VIDEO_ARGS=()
if [[ "$SAVE_VIDEO" == 1 ]]; then
  if ! command -v ffmpeg >/dev/null; then
    printf "仿真环境缺少 ffmpeg。请安装 ffmpeg，或设 SAVE_VIDEO=0。\n" >&2
    exit 1
  fi
  VIDEO_ARGS=(--save-video --video-fps 30)
fi

COMPILE_CACHE="$(mktemp -d /tmp/humanwam-eval.XXXXXX)"
mkdir "$OUT"
printf "评测目录 %s\n编译缓存 %s\n" "$OUT" "$COMPILE_CACHE"

pids=()
for shard in {0..7}; do
  episodes=6
  if (( shard < 2 )); then episodes=7; fi

  CUDA_VISIBLE_DEVICES="$shard" \
  ROBOTWIN_RENDER_DEVICE=cuda:0 \
  TORCHINDUCTOR_CACHE_DIR="$COMPILE_CACHE/inductor-$shard" \
  TRITON_CACHE_DIR="$COMPILE_CACHE/triton-$shard" \
    "$SIM_PYTHON" -u scripts/eval_robotwin.py \
      --robotwin-root "$ROBOTWIN_ROOT" \
      --policy-python "$POLICY_PYTHON" \
      --config "$CONFIG" \
      --checkpoint "$CKPT" \
      --stats "$STATS" \
      --task-file evaluation/robotwin/tasks-50.txt \
      --phase "$SETTING" \
      --seed "$shard" \
      --episodes "$episodes" \
      --steps "$STEPS" \
      "$DENOISE_ARG" \
      "${VIDEO_ARGS[@]}" \
      --output "$OUT/shard-$shard" \
      > "$OUT/shard-$shard.log" 2>&1 &
  pids+=("$!")
done

failed=0
for shard in {0..7}; do
  if ! wait "${pids[$shard]}"; then
    printf "分片 %s 失败。查看 %s/shard-%s.log 和该分片的 policy.log\n" \
      "$shard" "$OUT" "$shard" >&2
    failed=1
  fi
done
'


## 打印成功率
OUT=/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/human-wam/robotwin_baseline/eval_random_arx5_step_021480_serial_8gpu_20261229-132104

python - "$OUT" <<'PY' | tee "$OUT/success_rates.md"
import json
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
counts = defaultdict(lambda: [0, 0])

for path in sorted(root.glob("shard-*/result.json")):
    report = json.loads(path.read_text(encoding="utf-8"))
    for task in report["tasks"]:
        for ep in task["episodes"]:
            if ep.get("truncated") or type(ep.get("success")) is not bool:
                continue
            counts[task["task"]][0] += int(ep["success"])
            counts[task["task"]][1] += 1

print("| 任务 | 成功回合 | 已完成回合 | 成功率 |")
print("| --- | ---: | ---: | ---: |")

for task, (success, done) in sorted(counts.items()):
    print(f"| {task} | {success} | {done} | {success / done:.2%} |")

total_success = sum(success for success, _ in counts.values())
total_done = sum(done for _, done in counts.values())
total_rate = f"{total_success / total_done:.2%}" if total_done else "—"
print(f"| **总计** | **{total_success}** | **{total_done}** | **{total_rate}** |")

print(f"\nClean 进度：{total_done}/2500 回合")
PY

## 跨本体评测
### 计算跨本体统计量
RUN=/inspire/hdd/global_user/zhangjianing-253108140206/Humanet-extension/humanwam_vanilla/runs/robotwin-omega-clean-20261222-102330
ARX5_STATS="$PWD/runs/arx5-stats"
POLICY_PYTHON=../.venv/train/bin/python

"$POLICY_PYTHON" scripts/compute_robotwin_norm_stats.py \
  --config "$RUN/config.yaml" \
  --repo-list /inspire/qb-ilm/project/embodied-basic-model/zhangjianing-253108140206/DATASET/RoboTwin-ARX5-EEF/repo_list.txt \
  --output-dir "$ARX5_STATS"

### 启动评测


bash -lc '
set -eo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
conda activate mot
set -u

ROOT=/inspire/hdd/global_user/zhangjianing-253108140206
REPO="$ROOT/Humanet-extension"
cd "$REPO/humanwam_vanilla"

SIM_PYTHON="$CONDA_PREFIX/bin/python"
POLICY_PYTHON="$REPO/.venv/train/bin/python"

export ROBOTWIN_ROOT="/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/WSA-p/third_party/RoboTwin"
export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/dataset/model/checkpoints"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CC=/usr/bin/gcc

RUN=/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/human-wam/robotwin_baseline
STEP=step_021480
STEPS=10
SAVE_VIDEO=1
SETTING=clean
DENOISE=serial
DENOISE_ARG=--parallel-denoising
if [[ "$DENOISE" == serial ]]; then
  DENOISE_ARG=--no-parallel-denoising
fi

OUT="$RUN/eval_${SETTING}_arx5_${STEP}_${DENOISE}_8gpu_$(date +%Y%m%d-%H%M%S)"
CONFIG="$RUN/config.yaml"
CKPT="/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/human-wam/robotwin_baseline/model.pt"
STATS=/inspire/hdd/global_user/zhangjianing-253108140206/Humanet-extension/humanwam_vanilla/runs/arx5-stats

for file in "$CONFIG" "$CKPT" "$STATS"; do
  if [[ ! -s "$file" ]]; then
    printf "缺少文件 %s\n" "$file" >&2
    exit 1
  fi
done

"$POLICY_PYTHON" -c "from pathlib import Path; import humanwam; p = Path(humanwam.__file__); print(p); assert p.samefile(Path.cwd() / \"src/humanwam/__init__.py\"), p"

VIDEO_ARGS=()
if [[ "$SAVE_VIDEO" == 1 ]]; then
  if ! command -v ffmpeg >/dev/null; then
    printf "仿真环境缺少 ffmpeg。请安装 ffmpeg，或设 SAVE_VIDEO=0。\n" >&2
    exit 1
  fi
  VIDEO_ARGS=(--save-video --video-fps 30)
fi

COMPILE_CACHE="$(mktemp -d /tmp/humanwam-eval.XXXXXX)"
mkdir "$OUT"
printf "评测目录 %s\n编译缓存 %s\n" "$OUT" "$COMPILE_CACHE"

pids=()
for shard in {0..7}; do
  episodes=6
  if (( shard < 2 )); then episodes=7; fi

  CUDA_VISIBLE_DEVICES="$shard" \
  ROBOTWIN_RENDER_DEVICE=cuda:0 \
  TORCHINDUCTOR_CACHE_DIR="$COMPILE_CACHE/inductor-$shard" \
  TRITON_CACHE_DIR="$COMPILE_CACHE/triton-$shard" \
    "$SIM_PYTHON" -u scripts/eval_robotwin.py \
      --robotwin-root "$ROBOTWIN_ROOT" \
      --policy-python "$POLICY_PYTHON" \
      --config "$CONFIG" \
      --checkpoint "$CKPT" \
      --embodiment ARX-X5 ARX-X5 0.6 \
      --stats "$STATS/dataset_stats.json" \
      --task-file evaluation/robotwin/tasks-50.txt \
      --phase "$SETTING" \
      --seed "$shard" \
      --episodes "$episodes" \
      --steps "$STEPS" \
      "$DENOISE_ARG" \
      "${VIDEO_ARGS[@]}" \
      --output "$OUT/shard-$shard" \
      > "$OUT/shard-$shard.log" 2>&1 &
  pids+=("$!")
done

failed=0
for shard in {0..7}; do
  if ! wait "${pids[$shard]}"; then
    printf "分片 %s 失败。查看 %s/shard-%s.log 和该分片的 policy.log\n" \
      "$shard" "$OUT" "$shard" >&2
    failed=1
  fi
done
'

## vanilla-goal评测
CACHE=/inspire/hdd/global_user/zhangjianing-253108140206/Humanet-extension/humanwam_vanilla/runs/goal_cathes
mkdir -p "$CACHE"
tar -xf "/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/human-wam/goal/train_goal_cache.tar" -C "$CACHE"
tar -xf "/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/human-wam/goal/goal_cache.tar" -C "$CACHE"

### 启动训练
bash -lc '
set -euo pipefail

ROOT=/inspire/hdd/global_user/zhangjianing-253108140206
REPO="$ROOT/Humanet-extension"
cd "$REPO/humanwam_vanilla"

export PYTHON_BIN="$REPO/.venv/train/bin/python"
export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning"
export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/dataset/model/checkpoints"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NPROC_PER_NODE=8

TEACHER_FORCING=true

CONFIG="$REPO/humanwam_vanilla/configs/local/robotwin_omega_eef.yaml"
INIT="/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/human-wam/midtrained/step_010000.pt"
OMEGA="$ROOT/dataset/model/vggt_omega_1b_256_text.pt"
RUN_DIR="./runs/goal-from-midtrianv0-$(date +%Y%m%d-%H%M%S)"
TRAIN_GOAL_CACHE=/inspire/hdd/global_user/zhangjianing-253108140206/Humanet-extension/humanwam_vanilla/runs/goal_cathes/train_cache_eef
exec bash scripts/train.sh \
  --config "$CONFIG" \
  --init-checkpoint "$INIT" \
  "model.future_3d.omega_checkpoint_path=$OMEGA" \
  model.redirect_common_files=true \
  model.goal_image_conditioning=true \
  data.train_goal_cache="$TRAIN_GOAL_CACHE" \
  data.train.object_conditioned_instruction_manifest=null \
  "model.teacher_forcing=$TEACHER_FORCING" \
  batch_size=32 \
  gradient_accumulation_steps=1 \
  num_epochs=20 \
  max_steps=null \
  "paths.output_dir=$RUN_DIR"
'

### 评测

bash -lc '
set -eo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
conda activate mot
set -u

ROOT=/inspire/hdd/global_user/zhangjianing-253108140206
REPO="$ROOT/Humanet-extension"
cd "$REPO/humanwam_vanilla"

SIM_PYTHON="$CONDA_PREFIX/bin/python"
POLICY_PYTHON="$REPO/.venv/train/bin/python"

export ROBOTWIN_ROOT="/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/WSA-p/third_party/RoboTwin"
export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/dataset/model/checkpoints"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CC=/usr/bin/gcc

RUN="/inspire/hdd/global_user/zhangjianing-253108140206/Humanet-extension/humanwam_vanilla/runs/goal-from-midtrianv0-20261231-093654"
STEP=step_042960
STEPS=10
SAVE_VIDEO=1
SETTING=random
DENOISE=serial
DENOISE_ARG=--parallel-denoising
if [[ "$DENOISE" == serial ]]; then
  DENOISE_ARG=--no-parallel-denoising
fi

OUT="$RUN/eval_${SETTING}_${STEP}_${DENOISE}_8gpu_$(date +%Y%m%d-%H%M%S)"
CONFIG="$RUN/config.yaml"
CKPT="$RUN/checkpoints/weights/$STEP.pt"
STATS="$RUN/dataset_stats.json"

for file in "$CONFIG" "$CKPT" "$STATS"; do
  if [[ ! -s "$file" ]]; then
    printf "缺少文件 %s\n" "$file" >&2
    exit 1
  fi
done

"$POLICY_PYTHON" -c "from pathlib import Path; import humanwam; p = Path(humanwam.__file__); print(p); assert p.samefile(Path.cwd() / \"src/humanwam/__init__.py\"), p"

VIDEO_ARGS=()
if [[ "$SAVE_VIDEO" == 1 ]]; then
  if ! command -v ffmpeg >/dev/null; then
    printf "仿真环境缺少 ffmpeg。请安装 ffmpeg，或设 SAVE_VIDEO=0。\n" >&2
    exit 1
  fi
  VIDEO_ARGS=(--save-video --video-fps 30)
fi

COMPILE_CACHE="$(mktemp -d /tmp/humanwam-eval.XXXXXX)"
mkdir "$OUT"
printf "评测目录 %s\n编译缓存 %s\n" "$OUT" "$COMPILE_CACHE"

pids=()
for shard in {0..7}; do
  episodes=6
  if (( shard < 2 )); then episodes=7; fi

  CUDA_VISIBLE_DEVICES="$shard" \
  ROBOTWIN_RENDER_DEVICE=cuda:0 \
  TORCHINDUCTOR_CACHE_DIR="$COMPILE_CACHE/inductor-$shard" \
  TRITON_CACHE_DIR="$COMPILE_CACHE/triton-$shard" \
    "$SIM_PYTHON" -u scripts/eval_robotwin.py \
      --robotwin-root "$ROBOTWIN_ROOT" \
      --policy-python "$POLICY_PYTHON" \
      --config "$CONFIG" \
      --checkpoint "$CKPT" \
      --stats "$STATS" \
      --task-file evaluation/robotwin/tasks-50.txt \
      --phase "$SETTING" \
      --seed "$shard" \
      --episodes "$episodes" \
      --goal-cache /inspire/hdd/global_user/zhangjianing-253108140206/Humanet-extension/humanwam_vanilla/runs/goal_cathes/goal_cache \
      --steps "$STEPS" \
      "$DENOISE_ARG" \
      "${VIDEO_ARGS[@]}" \
      --output "$OUT/shard-$shard" \
      > "$OUT/shard-$shard.log" 2>&1 &
  pids+=("$!")
done

failed=0
for shard in {0..7}; do
  if ! wait "${pids[$shard]}"; then
    printf "分片 %s 失败。查看 %s/shard-%s.log 和该分片的 policy.log\n" \
      "$shard" "$OUT" "$shard" >&2
    failed=1
  fi
done
'