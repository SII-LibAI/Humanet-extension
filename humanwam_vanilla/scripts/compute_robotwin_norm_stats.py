#!/usr/bin/env python3
"""Compute RoboTwin normalization using a HumanWAM training recipe on CPU."""

import argparse
from pathlib import Path
import sys


def read_dataset_dirs(repo_list):
    dirs = []
    for line in repo_list.read_text(encoding="utf-8-sig").splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        root = (repo_list.parent / Path(entry).expanduser()).resolve()
        if not (root / "meta/info.json").is_file():
            raise ValueError(f"Expected a local LeRobot dataset at {root}")
        dirs.append(str(root))
    if not dirs or len(set(dirs)) != len(dirs):
        raise ValueError("The repo list must contain distinct LeRobot dataset paths")
    return dirs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Resolved HumanWAM run config.yaml")
    parser.add_argument("--repo-list", type=Path, required=True, help="One ARX5 LeRobot directory per line")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--state-key", help="Override the LeRobot source field for the EEF state")
    parser.add_argument("--action-key", help="Override the LeRobot source field for the EEF action")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from hydra.utils import instantiate

    from humanwam.config import load_config
    from humanwam.utils.misc import register_work_dir

    train = load_config(args.config).data.train
    train.dataset_dirs = read_dataset_dirs(args.repo_list)
    for category, key in (("state", args.state_key), ("action", args.action_key)):
        if key is not None:
            for shape_meta in (train.shape_meta, train.processor.shape_meta):
                entries = shape_meta[category]
                if len(entries) != 1 or entries[0].key != "default" or entries[0].shape != 16:
                    raise ValueError(f"--{category}-key requires the default EEF16 field")
                entries[0].lerobot_key = key
    # Keep the training coordinate transform, horizon, sampling and weighting.
    # Only the source-specific RGB/text caches are irrelevant to the stats pass.
    train.pretrained_norm_stats = None
    train.preload_video_cache = False
    train.merged_video_cache_dir = None
    train.video_latent_cache_dir = None
    train.content_cache_dir = None
    train.content_cache_manifest = None
    train.object_conditioned_instruction_manifest = None
    train.text_embedding_cache_dir = None
    train.text_embedding_fallback_cache_dirs = []
    train.text_embedding_pack_dir = None

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    register_work_dir(output)
    instantiate(train)
    stats_path = output / "dataset_stats.json"
    if not stats_path.is_file():
        raise RuntimeError(f"The dataset did not write normalization statistics: {stats_path}")
    print(f"Saved HumanWAM normalization statistics to {stats_path}", flush=True)


if __name__ == "__main__":
    main()
