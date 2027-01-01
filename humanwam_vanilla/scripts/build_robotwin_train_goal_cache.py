#!/usr/bin/env python3
"""Build a HumanWAM training goal cache from local RoboTwin Clean LeRobot V3 data."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

import av
from PIL import Image, ImageOps
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from humanwam.robotwin_goal_cache import TRAIN_SCHEMA, TrainGoalCache

TAIL_OFFSETS = {
    "adjust_bottle": 15,
    "dump_bin_bigbin": 60,
    "handover_mic": 45,
    "put_bottles_dustbin": 60,
}
HEAD_NAMES = {"cam_high", "head_camera", "cam_head"}
SIZE = (288, 224)


def read_repos(repo_list):
    repos = []
    for line in repo_list.read_text(encoding="utf-8-sig").splitlines():
        entry = line.strip()
        if entry and not entry.startswith("#"):
            repos.append((repo_list.parent / Path(entry).expanduser()).resolve())
    if not repos or len({root.parent.name for root in repos}) != len(repos):
        raise ValueError("Expected one directory per RoboTwin task")
    for root in repos:
        if root.name.lower() != "aloha-agilex_clean_50" or not (root / "meta/info.json").is_file():
            raise ValueError(f"Expected a local <task>/aloha-agilex_clean_50 dataset: {root}")
    return repos


def load_tasks(root):
    legacy = root / "meta/tasks.jsonl"
    if legacy.is_file():
        rows = [json.loads(line) for line in legacy.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = pq.read_table(root / "meta/tasks.parquet").to_pylist()
    return {int(row["task_index"]): row.get("task") or row["__index_level_0__"] for row in rows}


def load_metadata(root):
    legacy = root / "meta/episodes.jsonl"
    if legacy.is_file():
        rows = [json.loads(line) for line in legacy.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = [row for path in sorted((root / "meta/episodes").rglob("*.parquet"))
                for row in pq.read_table(path).to_pylist()]
    episodes = {int(row["episode_index"]): row for row in rows}
    if not episodes or len(episodes) != len(rows):
        raise ValueError(f"Empty or duplicate episode metadata: {root}")
    return episodes


def head_key(info, requested):
    videos = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
    if requested is not None:
        if requested not in videos:
            raise ValueError(f"Head video key {requested!r} missing. Video keys: {videos}")
        return requested
    candidates = [key for key in videos if key.removeprefix("observation.images.") in HEAD_NAMES]
    if len(candidates) != 1:
        raise ValueError(f"Cannot identify one head camera in {videos}. Pass --camera-key.")
    return candidates[0]


def select_frame_rows(root, info, episodes, delta):
    by_file = defaultdict(set)
    targets = {}
    for eid, episode in episodes.items():
        last = int(episode["length"]) - 1
        if last < 0:
            raise ValueError(f"Empty episode {eid} in {root}")
        targets[eid] = max(0, last - delta)
        relative = info["data_path"].format(
            chunk_index=int(episode["data/chunk_index"]),
            file_index=int(episode["data/file_index"]),
        )
        by_file[root / relative].add(eid)

    timestamps, task_ids = {}, defaultdict(set)
    columns = ["episode_index", "frame_index", "timestamp", "task_index"]
    for file, wanted in by_file.items():
        for row in pq.read_table(file, columns=columns).to_pylist():
            eid = int(row["episode_index"])
            if eid not in wanted:
                continue
            task_ids[eid].add(int(row["task_index"]))
            if int(row["frame_index"]) == targets[eid]:
                if eid in timestamps:
                    raise ValueError(f"Duplicate target frame for episode {eid} in {file}")
                timestamps[eid] = float(row["timestamp"])

    for eid, target in targets.items():
        if eid not in timestamps:
            raise ValueError(f"Missing frame {target} for episode {eid} in {root}")
        if len(task_ids[eid]) != 1:
            raise ValueError(f"Episode {eid} in {root} has multiple task_index values: {sorted(task_ids[eid])}")
    return {eid: (timestamps[eid], next(iter(task_ids[eid]))) for eid in targets}


def decode_frame(container, stream, timestamp, fps):
    # Seek to a preceding keyframe, then select the nearest presentation timestamp.
    tolerance = 0.49 / fps
    seek_time = max(0, math.floor((timestamp - tolerance) / float(stream.time_base)))
    container.seek(seek_time, stream=stream, backward=True, any_frame=False)
    best, distance = None, math.inf
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        seconds = float(frame.pts * frame.time_base)
        error = abs(seconds - timestamp)
        if error < distance:
            best, distance = frame, error
        if seconds >= timestamp:
            break
    if best is None or distance > tolerance:
        raise ValueError(f"No video frame at {timestamp:.6f}s (nearest error {distance:.6f}s)")
    return best.to_image().convert("RGB")


def save_head_image(source, target):
    resized = ImageOps.contain(source, (SIZE[0], SIZE[1] - 8), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", SIZE)
    canvas.paste(resized, ((SIZE[0] - resized.width) // 2, (SIZE[1] - resized.height) // 2))
    canvas.save(target, format="PNG")
    return hashlib.sha256(target.read_bytes()).hexdigest()


def build_task(root, output, camera_key):
    task = root.parent.name
    delta = TAIL_OFFSETS.get(task, 0)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    camera = head_key(info, camera_key)
    fps = float(info["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid fps in {root}: {fps}")
    tasks, episodes = load_tasks(root), load_metadata(root)
    selected = select_frame_rows(root, info, episodes, delta)

    by_video = defaultdict(list)
    prefix = f"videos/{camera}"
    for eid, (timestamp, task_id) in selected.items():
        episode = episodes[eid]
        path = info["video_path"].format(
            video_key=camera,
            chunk_index=int(episode[f"{prefix}/chunk_index"]),
            file_index=int(episode[f"{prefix}/file_index"]),
        )
        timestamp += float(episode[f"{prefix}/from_timestamp"])
        by_video[root / path].append((timestamp, eid, tasks[task_id]))

    (output / task).mkdir()
    entries = []
    for path, queries in by_video.items():
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            for timestamp, eid, instruction in sorted(queries):
                try:
                    frame = decode_frame(container, stream, timestamp, fps)
                except (ValueError, av.FFmpegError) as exc:
                    raise RuntimeError(f"{task}/episode_{eid:06d} in {path}: {exc}") from exc
                relative = f"{task}/episode_{eid:06d}.png"
                sha = save_head_image(frame, output / relative)
                entries.append(dict(task=task, episode_index=eid, instruction=instruction,
                                    goal_image=relative, sha256=sha))
    clamped = sum(int(ep["length"]) <= delta for ep in episodes.values())
    print(f"{task}: {len(entries)} goals, delta={delta}, clamped to first frame={clamped}", flush=True)
    return entries


def build_cache(repos, output, camera_key=None, workers=1):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".robotwin-goals-", dir=output.parent) as temp:
        staging = Path(temp) / "cache"
        staging.mkdir()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(build_task, root, staging, camera_key) for root in repos]
            entries = [entry for job in jobs for entry in job.result()]
        entries.sort(key=lambda row: (row["task"], row["episode_index"]))
        manifest = dict(schema=TRAIN_SCHEMA, image_size=list(reversed(SIZE)),
                        tasks=sorted({row["task"] for row in entries}), episodes=entries)
        payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        (staging / "manifest.json").write_bytes(payload)
        marker = dict(schema=TRAIN_SCHEMA, complete=True, episodes=len(entries),
                      manifest_sha256=hashlib.sha256(payload).hexdigest())
        (staging / "COMPLETE.json").write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
        cache = TrainGoalCache(staging)
        for row in cache.entries.values():
            cache.read(row)
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        staging.rename(output)
    print(f"Wrote {len(entries)} goal images to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-list", required=True, type=Path, help="One local Clean dataset path per line")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--camera-key", help="Override auto-detected head camera key")
    parser.add_argument("--workers", type=int, default=4, help="Number of tasks processed concurrently")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    build_cache(read_repos(args.repo_list), args.output_dir, args.camera_key, args.workers)


if __name__ == "__main__":
    main()
