"""Read the published HumanWAM-Goal RoboTwin cache formats."""

from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

TRAIN_SCHEMA = "robotwin_train_goal_cache_v1"
EVAL_SCHEMA = "robotwin_official_goal_cache_v1"
EVAL_MANIFEST_SHA256 = "a80be2cec8fa6f42879ec9d27a113b6b3475e69ae0e9af25cd75f70dfe5cf6ad"
CAMERAS = ("head", "left", "right")


class _Cache:
    def __init__(self, root, schema, expected_manifest=None):
        self.root = Path(root).resolve()
        self.marker = json.loads((self.root / "COMPLETE.json").read_bytes())
        self.manifest_sha256 = self.marker.get("manifest_sha256")
        if (self.marker.get("schema") != schema or self.marker.get("complete") is not True
                or (expected_manifest and self.manifest_sha256 != expected_manifest)):
            raise ValueError(f"Unsupported or incomplete goal cache: {self.root}")
        self.manifest = json.loads(self._read("manifest.json", self.manifest_sha256))
        if self.manifest.get("schema") != schema:
            raise ValueError(f"Unexpected goal cache schema: {self.root}")

    def _read(self, relative, checksum):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Cache path escapes its root: {relative}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"Goal cache checksum mismatch: {path}")
        return raw

    def _png(self, relative, checksum, size=None):
        with Image.open(io.BytesIO(self._read(relative, checksum))) as image:
            if image.format != "PNG" or image.mode != "RGB" or (size and image.size != size):
                raise ValueError(f"Unexpected RGB PNG format: {relative}")
            return np.array(image)


class TrainGoalCache(_Cache):
    def __init__(self, root):
        super().__init__(root, TRAIN_SCHEMA)
        self.tasks = set(self.manifest["tasks"])
        rows = self.manifest["episodes"]
        self.entries = {(row["task"], row["episode_index"]): row for row in rows}
        if self.manifest["image_size"] != [224, 288] or not (
            len(self.entries) == len(rows) == self.marker["episodes"]
        ):
            raise ValueError("Training goal cache layout or episode count mismatch")

    def resolve_task(self, path, episode):
        annotation = episode.get("annotation")
        if annotation:
            task = (json.loads(annotation).get("source") or {}).get("task")
            if task in self.tasks:
                return task
        if path.parent.name not in self.tasks:
            raise ValueError(f"No official training goal task for {path}")
        return path.parent.name

    def entry(self, task, episode, instruction=None):
        key = (task, episode)
        row = self.entries.get(key)
        if row is None or (instruction is not None and row["instruction"] != instruction):
            raise ValueError(f"Missing training goal or instruction mismatch for {task}/episode_{episode:06d}")
        return row

    def read(self, row):
        image = self._png(row["goal_image"], row["sha256"], (288, 224))
        if image[:4].any() or image[-4:].any():
            raise ValueError(f"Training goal has invalid letterbox bars: {row['goal_image']}")
        return image


class EvalGoalCache(_Cache):
    def __init__(self, root):
        super().__init__(root, EVAL_SCHEMA, EVAL_MANIFEST_SHA256)
        self.groups = defaultdict(list)
        identities = set()
        for row in self.manifest["cases"]:
            phase, task, seed = key = (row["task_config"], row["task"], row["seed"])
            if key in identities:
                raise ValueError(f"Duplicate cache case: {key}")
            identities.add(key)
            self.groups[phase, task].append(row)
        if len(identities) != 10000 or len(self.groups) != 100:
            raise ValueError("Evaluation requires the full 10,000-case official cache")
        for key, group in self.groups.items():
            if len(group) != 100:
                raise ValueError(f"Expected 100 goal cases for {key}")
            group.sort(key=lambda row: row["seed"])

    def select(self, phase, task, shard, limit=None):
        rows = self.groups.get((phase, task))
        if not rows:
            raise ValueError(f"No official goal cases for {phase}/{task}")
        return rows[shard::8][:limit]

    def checked_goal(self, row, observation):
        try:
            self._check_initial(row, observation)
        except (AssertionError, KeyError, ValueError) as exc:
            raise ValueError(f"Official initial scene mismatch for {row['case_id']}: {exc}") from exc
        return self._png(row["goal_file"], row["goal_sha256"], (288, 224))

    def _check_initial(self, row, observation):
        # Convert only for cache validation. Policy inputs remain world-frame EEF16.
        from scipy.spatial.transform import Rotation

        cameras = observation["observation"]
        matrix = np.asarray(cameras["head_camera"]["cam2world_gl"], dtype=np.float64)
        with np.load(io.BytesIO(self._read(row["initial_state_file"], row["initial_state_sha256"])),
                     allow_pickle=False) as recorded:
            np.testing.assert_allclose(matrix, recorded["cam2world_gl"], rtol=0, atol=1e-6)
            nwu = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
            tool = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
            world_to_head = (matrix[:3, :3] @ nwu).T
            state = np.zeros(49, dtype=np.float32)
            joints, eef = observation["joint_action"], observation["endpose"]
            for side, j, grip, p in (("left", 0, 7, 26), ("right", 8, 15, 34)):
                state[j:j + 6] = joints[f"{side}_arm"]
                state[grip] = (1 - np.clip(joints[f"{side}_gripper"], 0, 1)) * 100
                state[p + 7] = (1 - np.clip(eef[f"{side}_gripper"], 0, 1)) * 100
                pose = np.asarray(eef[f"{side}_endpose"], dtype=np.float64)
                state[p:p + 3] = world_to_head @ (pose[:3] - matrix[:3, 3])
                orientation = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
                state[p + 3:p + 7] = Rotation.from_matrix(world_to_head @ orientation @ tool).as_quat()
            state[48] = 1
            np.testing.assert_allclose(state, recorded["state"], rtol=0, atol=1e-5)
        for camera in CAMERAS:
            reference = self._png(row["initial_rgb_files"][camera], row["initial_rgb_sha256"][camera])
            actual = cameras[f"{camera}_camera"]["rgb"]
            if actual.dtype != np.uint8 or not np.array_equal(actual, reference):
                raise ValueError(f"Step-zero {camera} RGB differs from the official scene")
