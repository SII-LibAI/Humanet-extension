#!/usr/bin/env python3
"""Convert frame-level G2A subtask ids into inclusive WSA15 sidecar spans."""
"""
python scripts/convert_agibot_g2a_sidecar.py /inspire/qb-ilm/project/embodied-basic-model/zhangjianing-253108140206/DATASET/Agibot_2026_Lerobotv3/ImitationLearning
"""
import argparse
import sys
from itertools import groupby
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from humanwam.pretrain_data import (
    episode_records,
    parquet_range,
    read_json,
    task_table,
    write_json,
)


def convert(root, output, *, overwrite=False):
    info = read_json(root / "meta/info.json")
    if info["robot_type"].lower() != "g2a" or info["codebase_version"] != "v3.0":
        raise ValueError(f"Expected a G2A v3 root: {root}")
    lookup = pq.read_table(
        root / "meta/subtasks.parquet", columns=["subtask_index", "subtask"]
    ).to_pylist()
    texts = {row["subtask_index"]: (row["subtask"] or "").strip() for row in lookup}
    if len(texts) != len(lookup):
        raise ValueError(f"Duplicate subtask_index definitions: {root}")
    tasks = task_table(root)
    result = []
    for meta in sorted(episode_records(root), key=lambda row: row["episode_index"]):
        path = root / info["data_path"].format(
            chunk_index=meta["data/chunk_index"], file_index=meta["data/file_index"]
        )
        frames = parquet_range(
            path,
            meta["dataset_from_index"],
            meta["dataset_to_index"],
            ("episode_index", "frame_index", "subtask_index", "task_index"),
        )
        ep = meta["episode_index"]
        if len(frames) != meta["length"] or set(
            frames["episode_index"].to_pylist()
        ) != {ep}:
            raise ValueError(f"Episode {ep} frame range does not match {path}")
        frame_ids = frames["frame_index"].to_pylist()
        if frame_ids != list(range(len(frames))):
            raise ValueError(f"Episode {ep} has a gap or duplicate frame id in {path}")
        entry = {"episode_id": f"episode_{ep:06d}", "episode_index": ep, "subtasks": []}
        candidates = meta.get("tasks") or list(
            {
                tasks[index]
                for index in frames["task_index"].to_pylist()
                if index in tasks
            }
        )
        candidates = list(dict.fromkeys(task for task in candidates if task))
        if len(candidates) == 1:
            entry["task_instruction"] = candidates[0]
        for index, items in groupby(
            zip(frame_ids, frames["subtask_index"].to_pylist(), strict=True),
            key=lambda item: item[1],
        ):
            if index is None or index < 0:
                continue
            if index not in texts:
                raise ValueError(
                    f"Episode {ep}: subtask_index {index} missing from {root / 'meta/subtasks.parquet'}"
                )
            text = texts[index]
            if not text or text.casefold() == "<no_active_subtask>":
                continue
            segment = [frame for frame, _ in items]
            entry["subtasks"].append(
                {
                    "subtask_id": len(entry["subtasks"]),
                    "subtask_text": text,
                    "start_frame": segment[0],
                    "end_frame": segment[-1],
                    "source_subtask_index": index,
                }
            )
        result.append(entry)
    write_json(output, result, overwrite=overwrite)
    return len(result), sum(len(row["subtasks"]) for row in result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="A G2A dataset root or a parent containing G2A roots"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output path for one root; default <root>/meta/sidecar.json",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing sidecar"
    )
    args = parser.parse_args()
    if (args.root / "meta/info.json").is_file():
        roots = [args.root]
    else:
        roots = sorted(
            p.parent.parent
            for p in args.root.rglob("meta/info.json")
            if read_json(p).get("robot_type", "").lower() == "g2a"
        )
    if not roots or (args.output and len(roots) != 1):
        parser.error("Select at least one G2A root; --output requires exactly one")
    for root in roots:
        output = args.output or root / "meta/sidecar.json"
        episodes, spans = convert(root, output, overwrite=args.overwrite)
        print(f"{output}: {episodes} episodes, {spans} labeled spans")


if __name__ == "__main__":
    main()
