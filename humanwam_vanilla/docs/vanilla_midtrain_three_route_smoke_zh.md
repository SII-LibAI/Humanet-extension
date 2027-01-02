# 用 Vanilla W0 中训练权重启动三路调试

这次从官方 **`HumanWAM-Vanilla-Base/midtrained/step_010000.pt`** 初始化，保留原来的 W0、视频主干和 ActionDiT 主干，重新训练 52D 的三套动作 I/O 和状态投影。用 `--init-checkpoint` 从本次第 0 步开始，trainer 会新建优化器和学习率调度。后面从本次调试断点续跑时才使用 `--resume`。 [官方中训练权重](https://huggingface.co/DAGroup-PKU/HumanWAM-Vanilla-Base#checkpoints)

## 1. 选三份小数据

首轮用 **EgoPro、InternData-A1 Split Aloha、HandsOn**，每路只挑一个能找到 `meta/info.json` 的数据根。这三路分别覆盖世界 EEF16、Joint14 的关节空槽、HandsOn 原生 52D。确认能训练后可以把 Split Aloha 换成或加上 `agibot-g2a`。本轮把 HumanNet、Bench2Dex 和其他来源留在原清单中，调试清单只取选中的三个条目。

在服务器的 `HumanNet/humanwam_vanilla` 根目录，用已有的训练 Python 环境执行。下面三个数据根用了已见到的目录命名，核对服务器上各自确实存在。`MID`、`WAN_CACHE`、`TEXT_CACHE` 填自己的本地路径。

```bash
export DATABASE=/inspire/qb-ilm/project/embodied-basic-model/zhangjianing-253108140206
export MID=/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/human-wam/midtrained/step_010000.pt
export WAN_CACHE=/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/checkpoints
export DIFFSYNTH_MODEL_BASE_PATH="$WAN_CACHE"
export RUN="/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/HumanNet/humanwam_vanilla/runs/pretrain-smoke"
export ROOT_EEF="$DATABASE/HUMANDATASET/egosuite_v3/egopro/shard-000083"
export ROOT_JOINT="$DATABASE/DATASET/InternData-A1-v30/articulation_tasks/split_aloha/rotate_the_left_hearth_right_arm_clockwise"
export ROOT_HANDSON="$DATABASE/HUMANDATASET/handson_v3/train"
export CC=/usr/bin/gcc
mkdir -p "$RUN"

python - <<'PY'
import os
from pathlib import Path
import yaml

base = yaml.safe_load(Path('configs/pretrain_data_sources.example.yaml').read_text())
entries = {entry['id']: entry for entry in base['sources']}
selected = []
for name, var in [('egopro', 'ROOT_EEF'), ('interndata-a1', 'ROOT_JOINT'), ('handson', 'ROOT_HANDSON')]:
    root = Path(os.environ[var]).resolve()
    if not (root / 'meta/info.json').is_file():
        raise SystemExit(f'{name}: 找不到 {root / "meta/info.json"}')
    selected.append({**entries[name], 'enabled': True, 'roots': str(root)})
manifest = Path(os.environ['RUN']) / 'sources.yaml'
manifest.write_text(yaml.safe_dump({'window': base['window'], 'sources': selected}, sort_keys=False), encoding='utf-8')
print(manifest)
PY

export MANIFEST="$RUN/sources.yaml"
export STATS="$RUN/norm"
python scripts/compute_pretrain_norm_stats.py "$MANIFEST" --show-mapping
python scripts/compute_pretrain_norm_stats.py "$MANIFEST" "$STATS" \
  --workers 3 --anchor-stride 16
```

调试先用 `--anchor-stride 16` 快速计算统计，正式跑使用 `1`，或直接指向已算好的兼容统计目录。保留同一份窗口、动作格式和 idle 配置。首次在不同数据规模上组合训练，HandsOn 全量根可能占较多采样。可查看统计输出的每组窗口数，并在启动后从三路日志确认覆盖。

## 2. 确认 UMT5 缓存

训练按任务文本读取 128-token UMT5 缓存，文件名为 `<prompt_sha256>.t5_len128.wan22ti2v5b.pt`。调试关闭子任务文本追加，但如果 G2A 或其他来源已有 sidecar，它的 `task_instruction` 仍可能作为主任务。下面从三份数据根收集主任务、episode 回退指令和 sidecar 主任务，用来检查覆盖率。

```bash
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

from humanwam.pretrain_data import episode_records, manifest_roots, task_table

root_out = Path(os.environ['RUN']) / 'text_input' / 'meta'
root_out.mkdir(parents=True, exist_ok=True)
cache = Path(os.environ['TEXT_CACHE'])
tasks = set()
for root, entry, _ in manifest_roots(os.environ['MANIFEST']):
    tasks.update(task_table(root).values())
    tasks.update(task for episode in episode_records(root) for task in (episode.get('tasks') or []) if task)
    sidecar = root / entry.get('fields', {}).get('sidecar', 'meta/sidecar.json')
    if sidecar.is_file():
        tasks.update(row['task_instruction'] for row in json.loads(sidecar.read_text(encoding='utf-8-sig'))
                     if row.get('task_instruction'))
tasks = sorted({str(task) for task in tasks if task})
if not tasks:
    raise SystemExit('没有找到可用于训练的任务文本')
task_file = root_out / 'tasks.jsonl'
task_file.write_text(''.join(json.dumps({'task': t}, ensure_ascii=False) + '\n' for t in tasks), encoding='utf-8')
missing = []
for task in tasks:
    prompt = "A video recorded from a robot's point of view executing the following instruction: " + task
    digest = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
    if not (cache / f'{digest}.t5_len128.wan22ti2v5b.pt').is_file():
        missing.append(task)
print(f'任务文本 {len(tasks)} 条，缺失缓存 {len(missing)} 条')
for task in missing[:5]:
    print(repr(task))
PY
```

缺缓存时，用你已有的 WSA 文本预计算工具读取刚生成的任务表，再重跑上面的校验。以下命令对应原版 Wan `.pth` 的 `redirect_common_files: false`。`WSA` 填装有对应工具和依赖的目录。

```bash
export WSA=/实际路径/WSA-p
PYTHONPATH="$WSA/src" python "$WSA/tools/precompute_text_embeds.py" \
  --dataset-dir "$RUN/text_input" \
  --text-embedding-cache-dir "$TEXT_CACHE" \
  --model-cache-dir "$WAN_CACHE" --redirect-common-files false \
  --context-len 128 --dtype bfloat16 --batch-size 4 --device cuda --overwrite false
```

## 3. 初始化并跑 40 步

下面的过滤项按绑定的 W0 中训练架构使用。旧 `action_encoder/head` 和可选旧来源投影跳过，三路权重保留新建的 52D 初始化。原来的 proprio 投影也跳过。设置 `skip_dit_load_from_pretrain: true` 直接用 `.pt` 初始化 MoT，运行仍需 Wan2.2 VAE 及相同的本地模型资源。

```bash
cat > "$RUN/train.yaml" <<EOF
_base_: "$PWD/configs/pretrain_data_three_route.example.yaml"
experiment:
  name: three_route_mid_smoke
batch_size: 24
num_workers: 0
dataloader_timeout: 0
max_steps: 40
save_every: 40
log_every: 1
learning_rate: 0.00002
resume_skip_proprio_encoder: true
resume_mot_skip_prefixes:
  - mixtures.action.action_encoder.
  - mixtures.action.head.
  - mixtures.action.ego_action_encoder.
  - mixtures.action.ego_head.
  - mixtures.action.source_action_encoders.
  - mixtures.action.source_heads.
model:
  skip_dit_load_from_pretrain: true
  mot_compile_blocks: true
  vae_compile_encoder: true
paths:
  pretrain_source_manifest: "$MANIFEST"
  corpus_norm_stats: "$STATS"
  output_dir: "$RUN"
EOF

python scripts/train.py --config "$RUN/train.yaml" --init-checkpoint "$MID" --print-config


set -o pipefail
cd /inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/HumanNet/humanwam_vanilla
REPO=/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/HumanNet
ROOT=/inspire/hdd/global_user/zhangjianing-253108140206
export PYTHON_BIN="$REPO/.venv/train/bin/python"
export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning"
export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/dataset/model/checkpoints"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export RUN="/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/HumanNet/humanwam_vanilla/runs/pretrain-smoke"
OMEGA="/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/vggt_omega_1b_256_text.pt"
RUN_DIR="./runs/pretrain-smoke-$(date +%Y%m%d-%H%M%S)"
STATS=/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/HumanNet/humanwam_vanilla/runs/norm_stats_32
export CC=/usr/bin/gcc
export NPROC_PER_NODE=2
bash scripts/train.sh \
  --config "$RUN/train.yaml" \
  --init-checkpoint "$MID" \
  "model.future_3d.omega_checkpoint_path=$OMEGA" \
  model.redirect_common_files=true \
  batch_size=16 \
  model.load_text_encoder=true \
  paths.text_embedding_cache_dir=null \
  "paths.corpus_norm_stats=$STATS" \
  gradient_accumulation_steps=1 \
  max_steps=40 \
  "paths.output_dir=$RUN_DIR"
```

本地训练代码用 checkpoint 的 `mot` 字典加载视频和动作专家。若你手上的文件命名或来源不确定，可在启动前只读取 checkpoint 元数据确认两个主干和旧接口的形状。若 checkpoint 只有 `dit`，加载器只能读取视频专家。定制 checkpoint 若有顶层 `source_proprio_encoders`，当前跳过主 proprio 的配置不会跳过该字典，需先确认其形状和路由名是否兼容。官方原始中训练配方未配置 `source_proprio_encoders`。

```bash
python - "$MID" <<'PY'
import sys
import torch

payload = torch.load(sys.argv[1], map_location='cpu', weights_only=True, mmap=True)
mot = payload.get('mot', {})
for prefix in ('mixtures.video.blocks.', 'mixtures.action.blocks.'):
    count = sum(k.startswith(prefix) for k in mot)
    print(prefix, count)
    if not count:
        raise SystemExit(f'Checkpoint 缺少 {prefix}，请核对是否为原 Vanilla W0 中训练权重')
for name in ('mixtures.action.action_encoder.weight', 'mixtures.action.head.weight'):
    if name in mot:
        print(name, tuple(mot[name].shape))
if payload.get('source_proprio_encoders'):
    print('发现自定义 source_proprio_encoders，请先核对 52D 和路由是否兼容')
PY
```

### 怎么判定这轮调试通过

- `--print-config` 中 `proprio_dim`、`action_dit_config.action_dim` 都是 `52`，三路名字为 `human_eef`、`robot_joint`、`handson`，`resume` 指向 W0 中训练文件。日志出现 `Loading weight checkpoint only`，新步数从 0 开始。
- 归一化、视频和文本缓存都能读到，`loss_video` 与 `loss_action` 为有限值，日志能看到 `loss_action_human_eef`、`loss_action_robot_joint` 和 `loss_action_handson`。某一路样本过少时，可在同一个命令末尾加 `data.train.dataset_id=handson max_steps=3 paths.output_dir="$RUN/handson_only"` 针对性验证对应头，再返回混合跑。
- 40 步写出新 checkpoint。以后续跑同一 52D 训练使用 `--resume` 指向该次保存的状态目录，继续训练配置中移除上面的旧权重跳过规则。

本地已用小型 16D checkpoint 验证 `--print-config` 和真实加载函数，视频与动作主干从 checkpoint 载入，52D 投影保留初始化。服务器上的官方中训练文件、模型缓存和完整 GPU 训练仍需按上述步骤实测。
