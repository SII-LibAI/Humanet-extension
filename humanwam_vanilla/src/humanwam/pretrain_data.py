"""Local LeRobot v3 pretraining windows shared by the reader and statistics CLI."""

import json
import os
from bisect import bisect_right
from functools import cached_property, lru_cache
from glob import escape
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from string import Formatter
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

INDEX = ("index", "episode_index", "frame_index", "timestamp")
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
W0_LAYOUT = "robotwin_packed_multiview"
# Ordered role aliases used only when the source manifest does not override a wrist.
# The main camera and all action/state columns are selected by preset() below.
WRIST_CAMERA_KEYS = {
    side: (
        f"observation.images.{side}_wrist",
        f"observation.images.cam_{side}_wrist",
        f"observation.images.wrist_{side}",
        f"images.rgb.hand_{side}",
        f"observation.images.hand_{side}",
        f"observation.images.cam_wrist_{side}",
    )
    for side in ("left", "right")
}
RETARGET_IDLE_FILTER = {
    "window": 32,
    "min_active_ratio": 0.7,
    "position_threshold": 0.04,
    "rotation_threshold_rad_s": 0.1,
}
RETARGET_EEF_PROFILES = {
    "egopro",
    "egopro-body",
    "egopro-pody",
    "egostand",
    "egostand-body",
    "egodex",
    "hunyuan-retarget",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value, *, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        return
    with NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def episode_records(root):
    files = sorted((root / "meta/episodes").glob("chunk-*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No meta/episodes Parquet under {root}")
    for path in files:
        parquet = pq.ParquetFile(path)
        columns = [
            key for key in parquet.schema_arrow.names if not key.startswith("stats/")
        ]
        yield from parquet.read(columns=columns).to_pylist()


def task_table(root):
    path = root / "meta/tasks.parquet"
    if not path.is_file():
        return {}
    table = pq.read_table(path)
    key = "task" if "task" in table.column_names else "__index_level_0__"
    return dict(
        zip(table["task_index"].to_pylist(), table[key].to_pylist(), strict=True)
    )


def matrix(column, width, dtype=np.float32):
    """Flatten numeric scalars/vectors; null vector components become invalid."""
    column = column.combine_chunks()
    if width == 1 and not hasattr(column, "values"):
        return np.asarray(column.to_pylist(), dtype=dtype).reshape(-1, 1)
    if hasattr(column, "values") and not column.null_count:
        flat = column.flatten()
        if len(flat) == len(column) * width and not flat.null_count:
            result = flat.to_numpy(zero_copy_only=False).astype(dtype, copy=False)
            return result.reshape(-1, width)
    fill = [False if dtype is bool else np.nan] * width
    return np.asarray(
        [fill if row is None else row for row in column.to_pylist()], dtype=dtype
    ).reshape(-1, width)


@lru_cache(maxsize=16)
def parquet_schema(path):
    return pq.read_schema(path)


@lru_cache(maxsize=16)
def parquet_intervals(path):
    file = pq.ParquetFile(path)
    col = file.schema.names.index("index")
    intervals = []
    for group in range(file.num_row_groups):
        record = file.metadata.row_group(group).column(col).statistics
        if record is not None and record.has_min_max:
            intervals.append((record.min, record.max))
        else:
            keys = file.read_row_group(group, columns=["index"])["index"].to_numpy()
            intervals.append((int(keys.min()), int(keys.max())))
    return intervals


@lru_cache(maxsize=8)
def parquet_group(path, group, columns):
    return pq.ParquetFile(path).read_row_group(group, columns=columns)


def parquet_range(path, start, stop, columns):
    import pyarrow.compute as pc

    columns = tuple(dict.fromkeys(("index", *columns)))
    intervals = parquet_intervals(path)
    groups = [n for n, (lo, hi) in enumerate(intervals) if lo < stop and hi >= start]
    if not groups:
        schema = parquet_schema(path)
        return pa.Table.from_batches(
            [], schema=pa.schema([schema.field(c) for c in columns])
        )
    table = pa.concat_tables([parquet_group(path, group, columns) for group in groups])
    return table.filter(
        pc.and_(pc.greater_equal(table["index"], start), pc.less(table["index"], stop))
    ).sort_by("index")


def episode_rows_match(table, start, stop, episode):
    if table is None or len(table) != stop - start:
        return False
    frames = np.arange(stop - start)
    return (
        np.array_equal(table["index"].to_numpy(), start + frames)
        and np.array_equal(table["frame_index"].to_numpy(), frames)
        and np.all(table["episode_index"].to_numpy() == episode)
    )


def idle_crop(values, valid, fps, settings):
    """WSA15 wrist activity classifier on full, episode-local annotation arrays."""
    width = settings["window"]
    length = len(values[0])
    windows = np.lib.stride_tricks.sliding_window_view
    active = np.zeros(max(0, length - width + 1), dtype=bool)
    visible = np.zeros_like(active)
    assessed = False
    for pose, annotated in zip(values, valid, strict=True):
        good = annotated & np.isfinite(pose).all(axis=1)
        angular = pose.shape[1] == 4
        if angular:
            norm = np.linalg.norm(pose, axis=1)
            good &= norm > 0
            pose = pose / np.where(good, norm, 1)[:, None]
        assessed |= bool(good.any())
        if length < width:
            continue
        pose = np.where(good[:, None], pose, 0)
        usable = windows(good, width).all(axis=1)
        if angular:
            a, b = pose[:-1], pose[1:]
            b = np.where((a * b).sum(axis=1, keepdims=True) < 0, -b, b)
            angles = 4 * np.arctan2(
                np.linalg.norm(a - b, axis=1), np.linalg.norm(a + b, axis=1)
            )
            score = windows(angles, width - 1).mean(axis=1)
            threshold = settings["rotation_threshold_rad_s"] / fps
        else:
            score = np.linalg.norm(
                np.ptp(windows(pose, width, axis=0), axis=-1), axis=1
            )
            threshold = settings["position_threshold"]
        visible |= usable
        active |= usable & (score > threshold)
    if not assessed:
        return 0, length
    moving = np.flatnonzero(active)
    if len(moving):
        first, last = int(moving[0]), int(moving[-1])
        if (
            len(moving) / visible[first : last + 1].sum()
            >= settings["min_active_ratio"]
        ):
            return first, last + width
    return None


def retarget_activity_bounds(path, episodes, fps, settings):
    """Read wrist-only columns once. Missing or sparse episodes keep their windows."""
    keys = [
        f"human_eef.{side}.{field}"
        for side in ("left", "right")
        for field in ("pos", "rot", "valid")
    ]
    columns = ["index", "episode_index", "frame_index", *keys]
    expected = {row["episode_index"]: row for row in episodes}
    file = pq.ParquetFile(path)
    fields = set(file.schema_arrow.names)
    missing = set(columns) - fields
    if missing:
        raise ValueError(f"{path}: missing retarget activity columns {sorted(missing)}")
    crops = {}

    def assess(ep, batches):
        meta = expected[ep]
        table = pa.Table.from_batches(batches)
        frames = table["frame_index"].to_numpy()
        if len(table) != meta["length"]:
            return
        if not np.array_equal(frames, np.arange(len(table))) or not np.array_equal(
            table["index"].to_numpy(), meta["dataset_from_index"] + frames
        ):
            raise ValueError(
                f"{path}: retarget activity rows do not align with episode {ep}"
            )
        poses, valid = [], []
        for side in ("left", "right"):
            prefix = f"human_eef.{side}."
            annotated = matrix(table[prefix + "valid"], 1, bool)[:, 0]
            for label, width in (("pos", 3), ("rot", 4)):
                poses.append(matrix(table[prefix + label], width, np.float64))
                valid.append(annotated)
        crops[ep] = idle_crop(poses, valid, fps, settings)

    previous, chunks = None, []
    for batch in file.iter_batches(columns=columns):
        if not len(batch):
            continue
        ids = batch.column(1).to_numpy(zero_copy_only=False)
        bounds = np.r_[0, np.flatnonzero(np.diff(ids) != 0) + 1, len(ids)]
        for start, stop in pairwise(bounds):
            ep = int(ids[start])
            if ep != previous:
                if chunks:
                    assess(previous, chunks)
                chunks = []
                if previous is not None and ep < previous:
                    raise ValueError(
                        f"{path}: retarget rows must be ordered by episode_index"
                    )
                previous = ep
            if ep in expected:
                chunks.append(batch.slice(int(start), int(stop - start)))
    if chunks:
        assess(previous, chunks)
    return crops


def camera_transform(values, order="wxyz"):
    from scipy.spatial.transform import Rotation

    values = np.asarray(values, dtype=np.float64)
    if values.shape[-1] == 16:
        return values.reshape(*values.shape[:-1], 4, 4)
    output = np.broadcast_to(np.eye(4), (*values.shape[:-1], 4, 4)).copy()
    output[..., :3, 3] = values[..., :3]
    valid = np.isfinite(values).all(axis=-1) & (
        np.linalg.norm(values[..., 3:], axis=-1) > 1e-8
    )
    q = values[..., 3:][..., [order.index(c) for c in "xyzw"]]
    q = np.where(valid[..., None], q, [0.0, 0.0, 0.0, 1.0])
    output[..., :3, :3] = (
        Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)
    )
    return np.where(valid[..., None, None], output, np.nan)


def encode_eef(values, mask, order, sides, transform=None):
    from scipy.spatial.transform import Rotation

    x = np.asarray(values).reshape(*values.shape[:-1], 2, 8).copy()
    ok = np.asarray(mask).reshape(x.shape).copy()
    if sides == "rl":
        x = x[..., ::-1, :].copy()
        ok = ok[..., ::-1, :].copy()
    if sides not in {"lr", "rl"} or sorted(order) != sorted("wxyz"):
        raise ValueError("Invalid EEF side or quaternion order")
    q = x[..., 3:7][..., [order.index(c) for c in "xyzw"]]
    q_ok = ok[..., 3:7].all(axis=-1) & (np.linalg.norm(q, axis=-1) > 1e-8)
    q = np.where(q_ok[..., None], q, [0.0, 0.0, 0.0, 1.0])
    if transform is not None:
        r = transform[..., :3, :3]
        tr_ok = np.isfinite(transform).all(axis=(-1, -2))
        r = np.where(tr_ok[..., None, None], r, np.eye(3))
        rt = r.swapaxes(-1, -2)
        translation = np.where(tr_ok[..., None], transform[..., :3, 3], 0.0)
        x[..., :3] = np.einsum(
            "...ij,...aj->...ai", rt, x[..., :3] - translation[..., None, :]
        )
        p_ok = ok[..., :3].all(axis=-1) & tr_ok[..., None]
        ok[..., :3] = p_ok[..., None]
        q_ok &= tr_ok[..., None]
        re = (
            Rotation.from_quat(q.reshape(-1, 4))
            .as_matrix()
            .reshape(*q.shape[:-1], 3, 3)
        )
        q = (
            Rotation.from_matrix((rt[..., None, :, :] @ re).reshape(-1, 3, 3))
            .as_quat()
            .reshape(q.shape)
        )
    else:
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
    q = q[..., [3, 0, 1, 2]]
    first = np.take_along_axis(q, np.argmax(q != 0, axis=-1)[..., None], axis=-1)
    x[..., 3:7] = np.where(first < 0, -q, q)
    ok[..., 3:7] = q_ok[..., None]
    x = np.where(ok, x, 0)
    return x.reshape(values.shape).astype(np.float32), ok.reshape(values.shape)


def part(key, width, indices=None):
    return {"key": key, "width": width, "indices": indices}


def arms(joints, grippers, width=7, packed=None):
    if packed:
        return [
            part(packed, 2 * width, list(range(width))),
            part(grippers, 2, [0]),
            part(packed, 2 * width, list(range(width, 2 * width))),
            part(grippers, 2, [1]),
        ]
    return [
        part(joints.format(side="left"), width),
        part(grippers.format(side="left"), 1),
        part(joints.format(side="right"), width),
        part(grippers.format(side="right"), 1),
    ]


def interndata_preset(source, features, robot_type):
    key = "".join(char for char in robot_type.lower() if char.isalnum())
    single_arm = {"franka", "frankarobotiq", "frankapanda"}
    dual_arm_7 = {"genie1", "a2d"}
    dual_arm_6 = {
        "agilexsplitaloha",
        "splitaloha",
        "arxlift2",
        "lift2",
        "arxacone",
        "acone",
        "piper",
    }
    if key not in single_arm | dual_arm_7 | dual_arm_6:
        raise ValueError(f"Unknown InternData-A1 embodiment {robot_type!r}")
    cameras = (
        "images.rgb.head",
        "observation.images.head",
        "observation.images.image0",
    )
    camera = next((name for name in cameras if name in features), None)
    if source == "interndata-a1-eef":
        if key in single_arm:
            raise ValueError(
                f"{robot_type}: use the InternData-A1 Joint preset for a single-arm robot"
            )
        return {
            "kind": "eef16",
            "camera": camera,
            "order": "wxyz",
            "state": arms(
                "states.{side}_tcp_to_robot_pose", "states.{side}_gripper.position", 7
            ),
            "action": arms(
                "actions.{side}_tcp_to_robot_pose", "actions.{side}_gripper.position", 7
            ),
            "camera_pose": {
                "columns": ["head_camera_to_robot_extrinsics"],
                "order": "wxyz",
            },
        }
    if key in single_arm:
        state = [part("states.joint.position", 7), part("states.gripper.position", 1)]
        action = [
            part("actions.joint.position", 7),
            part("actions.gripper.position", 1),
        ]
    elif (
        key == "a2d"
        and "observation.states.joint.position" in features
        and "states.left_joint.position" not in features
    ):
        state = arms(
            None,
            "observation.states.effector.position",
            packed="observation.states.joint.position",
        )
        action = arms(
            None, "actions.effector.position", packed="actions.joint.position"
        )
    else:
        width = 7 if key in dual_arm_7 else 6
        state = arms(
            "states.{side}_joint.position", "states.{side}_gripper.position", width
        )
        action = arms(
            "actions.{side}_joint.position", "actions.{side}_gripper.position", width
        )
    return {
        "kind": "joint",
        "camera": camera,
        "state": state,
        "action": action,
        "order": "wxyz",
    }


def preset(source, features, robot_type):
    """Map a source ID to original camera, state/action and coordinate fields."""
    native = {
        "kind": "joint",
        "state": [part("observation.state", None)],
        "action": [part("action", None)],
    }
    if source in RETARGET_EEF_PROFILES:
        main = {
            "egodex": "observation.image",
            "hunyuan-retarget": "observation.images.cam_high",
        }
        result = {
            "kind": "eef16",
            "annotation": "meta/annotations/action.parquet",
            "camera": main.get(source, "observation.images.head_left"),
            "order": "xyzw",
            "sides": "lr",
            "frame": "world",
            "idle_filter": RETARGET_IDLE_FILTER,
        }
        if source == "egopro" and "observation.motion" in features:
            result["motion"] = "observation.motion"
        return result
    if source == "g2a":

        def components(key, field):
            feature = features[key]
            width = feature["shape"][0]
            desc = feature["field_descriptions"]
            prefix = field.split("/")[0]
            left_key = f"{prefix}/left_effector/position"
            right_key = f"{prefix}/right_effector/position"
            joints = desc[field]["indices"]
            left = desc[left_key]["indices"]
            right = desc[right_key]["indices"]
            if len(joints) != 14:
                raise ValueError(f"Expected 14 G2A joints in {field}")
            if len(left) != 1 or len(right) != 1:
                raise ValueError(
                    f"Expected one G2A effector position per side in {key}"
                )
            indices = [*joints[:7], *left, *joints[7:], *right]
            if any(type(i) is not int or not 0 <= i < width for i in indices) or len(
                set(indices)
            ) != len(indices):
                raise ValueError(
                    f"Invalid G2A Joint16 indices for {key} (width {width}): {indices}"
                )
            return [
                {
                    **part(key, width, indices),
                    "g2a_layout": [
                        f"{field}[0:7]",
                        left_key,
                        f"{field}[7:14]",
                        right_key,
                    ],
                }
            ]

        return {
            **native,
            "camera": "observation.images.top_head",
            "state": components("observation.state", "state/joint/position"),
            "action": components("action", "action/joint/position"),
        }
    if source == "a2d":
        return {
            **native,
            "camera": "observation.images.head",
            "state": arms(
                None,
                "observation.states.effector.position",
                packed="observation.states.joint.position",
            ),
            "action": arms(
                None, "actions.effector.position", packed="actions.joint.position"
            ),
        }
    if source in {"interndata-a1", "interndata-a1-eef"}:
        return interndata_preset(source, features, robot_type)
    if source in {"hunyuan", "humanwam"}:
        return {
            **native,
            "kind": "eef16",
            "order": "xyzw" if source == "hunyuan" else None,
            "camera": "observation.images.cam_high" if source == "hunyuan" else None,
        }
    if source in {"robochallenge", "bench2dex", "robotwin", "native"}:
        candidates = (
            "observation.images.head",
            "observation.images.head_camera",
            "observation.images.cam_high",
            "observation.images.cam_overhead",
            "observation.image",
            "observation.images.head_left",
        )
        if source == "bench2dex":
            native["kind"] = "dexterous"
            for category, key in (("state", "observation.state"), ("action", "action")):
                feature = features[key]
                native[category] = [
                    {
                        **part(key, int(np.prod(feature["shape"]))),
                        "names": feature.get("names"),
                    }
                ]
        return {
            **native,
            "camera": next((key for key in candidates if key in features), None),
        }
    raise ValueError(f"Unknown pretraining preset {source!r} for {robot_type}")


def resolve_source_mapping(info, entry):
    """Resolve presets + fields overrides from meta/info.json, with no frame/video I/O."""
    features = info["features"]
    profile = entry.get("preset", entry["id"])
    robot_type = entry.get("robot_type", info["robot_type"])
    overrides = dict(entry.get("fields", {}))
    wrists = overrides.pop("wrist_cameras", {})
    if wrists is None:
        wrists = {side: None for side in WRIST_CAMERA_KEYS}
    if not isinstance(wrists, dict) or set(wrists) - set(WRIST_CAMERA_KEYS):
        raise ValueError(
            "fields.wrist_cameras must map left/right to video keys or null"
        )
    # Wrist keys are only used by the video loader.
    spec = {**preset(profile, features, robot_type), **overrides}
    if profile in RETARGET_EEF_PROFILES:
        if spec.pop("camera_pose", None) is not None or spec["frame"] not in {
            "world",
            "source_native",
        }:
            raise ValueError(
                f"{profile}: retarget EEF stays in world coordinates; remove the camera transform override"
            )
        spec["frame"] = "world"
    cameras = {"main": spec["camera"]}
    for side, aliases in WRIST_CAMERA_KEYS.items():
        if profile in {"interndata-a1", "interndata-a1-eef"} and side == "left":
            aliases += ("images.rgb.hand", "observation.images.hand")
        if profile == "robotwin":
            aliases += (f"observation.images.{side}_camera",)
        default = next(
            (key for key in aliases if features.get(key, {}).get("dtype") == "video"),
            None,
        )
        key = wrists.get(side, default)
        if key is not None and features.get(key, {}).get("dtype") != "video":
            raise ValueError(
                f"fields.wrist_cameras.{side} must name a video feature: {key!r}"
            )
        cameras[side] = key
    used = [key for key in cameras.values() if key is not None]
    if len(set(used)) != len(used):
        raise ValueError(
            "Main, left wrist and right wrist must designate distinct cameras"
        )
    return {
        "preset": profile,
        "robot_type": robot_type,
        "route": spec.get("route", f"{spec['kind']}/{robot_type}"),
        "cameras": cameras,
        "fields": spec,
    }


def normalization_contract(contract):
    """Compare only options that change state/action values or sampled windows."""
    fields = {
        key: value
        for key, value in contract["fields"].items()
        if key not in {"camera", "motion", "sidecar"}
    }
    for category in ("state", "action"):
        if category in fields:
            parts = []
            for component in fields[category]:
                component = dict(component)
                indices = component.get("indices")
                if "g2a_layout" in component:
                    # Each root maps these controller fields from its own packed offsets.
                    component.pop("width", None)
                    component.pop("indices", None)
                elif indices and min(indices) >= 0:
                    # Absolute indices determine the output regardless of the source width.
                    component.pop("width", None)
                parts.append(component)
            fields[category] = parts
    return {**contract, "fields": fields}


def resolve_control_contract(root, info, mapping, window, split="train"):
    """Resolve normalization metadata before reading episode/action Parquet."""
    if info["codebase_version"] != "v3.0":
        raise ValueError(f"Expected LeRobot v3: {root}")
    spec = mapping["fields"]
    camera = mapping["cameras"]["main"]
    if info["features"].get(camera, {}).get("dtype") != "video":
        raise ValueError(f"{root}: set fields.camera to an existing video key")
    if split not in info["splits"]:
        raise ValueError(f"{root}: no named split {split!r}")
    kind = spec["kind"]
    camera_pose = spec.get("camera_pose")
    if kind == "dexterous" and spec.get("sides", "lr") not in {"lr", "rl"}:
        raise ValueError(f"{root}: fields.sides must be 'lr' or 'rl'")
    if kind == "eef16":
        if not spec.get("order") or not (camera_pose or spec.get("frame")):
            raise ValueError(
                f"{root}: EEF requires fields.order and camera_pose or explicit frame"
            )
        if camera_pose and spec.get("frame") == "camera":
            raise ValueError(
                f"{root}: camera poses would transform camera-frame targets twice"
            )
    fps = float(info["fps"])
    num_frames = int(window.get("num_frames", 33))
    video_stride = int(window.get("video_stride", 4))
    frame_stride = int(spec.get("frame_stride", 1))
    first_action = int(
        spec.get("action_offset", frame_stride if spec.get("annotation") else 0)
    )
    if min(num_frames - 1, video_stride, frame_stride) < 1 or first_action < 0:
        raise ValueError(f"{root}: invalid window strides or action offset")
    idle = spec.get("idle_filter")
    if idle is not None:
        if not spec.get("annotation"):
            raise ValueError(
                f"{root}: idle_filter requires a retarget annotation table"
            )
        idle = {**RETARGET_IDLE_FILTER, **idle}
        scalars = (fps, idle["position_threshold"], idle["rotation_threshold_rad_s"])
        if (
            type(idle["window"]) is not int
            or idle["window"] < 2
            or not 0 < idle["min_active_ratio"] <= 1
            or not all(np.isfinite(value) and value > 0 for value in scalars)
        ):
            raise ValueError(f"{root}: invalid retarget idle_filter settings")
        spec = {**spec, "idle_filter": idle}
    return normalization_contract(
        {
            "control": kind,
            "route": mapping["route"],
            "fps": fps,
            "num_frames": num_frames,
            "action_offsets": [
                first_action + n * frame_stride for n in range(num_frames - 1)
            ],
            "video_offsets": [
                n * frame_stride for n in range(0, num_frames, video_stride)
            ],
            "fields": spec,
        }
    )


def discover_data_roots(path):
    def onerror(error):
        # An auxiliary directory may be removed concurrently with discovery.
        if not isinstance(error, FileNotFoundError):
            raise error

    # Prune before traversal. In particular, don't visit EgoDex's hidden
    # backfill trees or the internal files of a LeRobot dataset root.
    for directory, children, _ in os.walk(path, onerror=onerror):
        root = Path(directory)
        if (root / "meta/info.json").is_file():
            children.clear()
            yield root
        else:
            children[:] = [
                name
                for name in children
                if not name.startswith(".")
                and name not in {"meta", "videos", "provenance"}
            ]


def manifest_roots(manifest, dataset_ids=None):
    manifest = Path(manifest).resolve()
    config = yaml.safe_load(manifest.read_text(encoding="utf-8-sig"))
    seen = set()
    for entry in config["sources"]:
        if not entry.get("enabled", True) or (
            dataset_ids is not None and entry["id"] not in dataset_ids
        ):
            continue
        configured = entry.get("roots")
        if not configured:
            raise ValueError(f"Set roots for enabled source {entry['id']!r}")
        paths = [configured] if isinstance(configured, str) else configured
        for value in paths:
            path = (manifest.parent / value).resolve()
            roots = sorted(discover_data_roots(path))
            if not roots:
                raise FileNotFoundError(f"No LeRobot v3 datasets under {path}")
            for root in roots:
                if root in seen:
                    raise ValueError(f"Dataset root is listed twice: {root}")
                seen.add(root)
                yield root, entry, config.get("window", {})


class Source:
    def __init__(self, root, entry, window, split="train"):
        self.root = root
        info = read_json(root / "meta/info.json")
        self.features = info["features"]
        self.dataset_id = entry["id"]
        mapping = resolve_source_mapping(info, entry)
        self._contract = resolve_control_contract(root, info, mapping, window, split)
        self.robot_type = mapping["robot_type"]
        self.cameras, self.spec = mapping["cameras"], mapping["fields"]
        self.control_kind = self.contract["control"]
        self.camera = self.cameras["main"]
        self.fps = self.contract["fps"]
        self.num_frames = self.contract["num_frames"]
        self.video_stride = int(window.get("video_stride", 4))
        self.frame_stride = int(self.spec.get("frame_stride", 1))
        self.video_offsets = np.asarray(self.contract["video_offsets"])
        self.action_offsets = np.asarray(self.contract["action_offsets"])
        self.last_offset = max(
            int(self.video_offsets[-1]), int(self.action_offsets[-1])
        )
        self.data_path = info["data_path"]
        self.video_path = info["video_path"]
        self.annotation = self.spec.get("annotation")
        self.motion = self.spec.get("motion") if mapping["preset"] == "egopro" else None
        self.camera_pose = self.spec.get("camera_pose")
        self.order = self.spec.get("order")
        self.sides = self.spec.get("sides", "lr")
        self.route = self.contract["route"]
        lo, hi = map(int, info["splits"][split].split(":"))
        episodes = [
            row for row in episode_records(root) if lo <= row["episode_index"] < hi
        ]
        idle = self.contract["fields"].get("idle_filter")
        crops = {}
        if idle is not None:
            self.spec["idle_filter"] = idle
            crops = retarget_activity_bounds(
                root / self.annotation, episodes, self.fps, idle
            )
        self.episodes = []
        self.anchor_ranges = []
        for row in sorted(episodes, key=lambda row: row["episode_index"]):
            crop = crops.get(row["episode_index"], (0, row["length"]))
            if crop is not None and crop[1] - crop[0] > self.last_offset:
                self.episodes.append(row)
                self.anchor_ranges.append((crop[0], crop[1] - self.last_offset))
        self.ends = np.cumsum(
            [stop - start for start, stop in self.anchor_ranges]
        ).tolist()
        self.tasks = task_table(root)
        self.sidecar_path = root / self.spec.get("sidecar", "meta/sidecar.json")

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        n = bisect_right(self.ends, index)
        return n, self.anchor_ranges[n][0] + index - (self.ends[n - 1] if n else 0)

    def _vector(self, table, parts):
        arrays = []
        for spec in parts:
            key = spec["key"]
            width = spec.get("width") or int(np.prod(self.features[key]["shape"]))
            values = matrix(table[key], width)
            indices = spec.get("indices")
            arrays.append(values if indices is None else values[:, indices])
        return np.concatenate(arrays, axis=-1)

    @cached_property
    def _data_shard_ranges(self):
        pattern = "".join(
            escape(literal) + ("*" if field is not None else "")
            for literal, field, _, _ in Formatter().parse(self.data_path)
        )
        ranges = []
        for path in sorted(self.root.glob(pattern)):
            intervals = parquet_intervals(path)
            if intervals:
                ranges.append(
                    (
                        min(lo for lo, _ in intervals),
                        max(hi for _, hi in intervals),
                        path,
                    )
                )
        return ranges

    def _episode_frames(self, row, columns):
        start, stop = row["dataset_from_index"], row["dataset_to_index"]
        episode = row["episode_index"]
        path = self.root / self.data_path.format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
        )
        if stop - start != row["length"] or stop <= start:
            raise ValueError(
                f"{self.root}: episode={episode} metadata length={row['length']} disagrees with index range [{start}, {stop})"
            )

        def read(shard):
            names = set(parquet_schema(shard).names)
            masks = [
                key
                for key in ("frame_valid", "state_valid_mask", "action_valid_mask")
                if key in names
            ]
            return parquet_range(shard, start, stop, [*columns, *masks])

        try:
            table = read(path)
        except FileNotFoundError:
            table = None
        if episode_rows_match(table, start, stop, episode):
            return table

        # Some converted datasets carry a stale file pointer or an episode
        # whose index range crosses shards. Recover by global index, then
        # verify the episode and local frame IDs before using any rows.
        candidates = [
            shard
            for lo, hi, shard in self._data_shard_ranges
            if lo < stop and hi >= start
        ]
        if candidates:
            tables = [
                table if shard == path and table is not None else read(shard)
                for shard in candidates
            ]
            table = pa.concat_tables(tables).sort_by("index")
            if episode_rows_match(table, start, stop, episode):
                return table

        indices = (
            np.array([], dtype=np.int64) if table is None else table["index"].to_numpy()
        )
        missing = np.setdiff1d(np.arange(start, stop), indices)
        duplicates = len(indices) - len(np.unique(indices))
        mismatched = []
        if table is not None:
            episodes = table["episode_index"].to_numpy()
            frames = table["frame_index"].to_numpy()
            wrong = np.flatnonzero((episodes != episode) | (frames != indices - start))
            mismatched = list(
                zip(
                    indices[wrong[:8]].tolist(),
                    episodes[wrong[:8]].tolist(),
                    frames[wrong[:8]].tolist(),
                )
            )
        raise ValueError(
            f"Missing/incorrect frame rows: {path} episode={episode}; "
            f"expected indexes [{start}, {stop}) and frame_index [0, {row['length']}), "
            f"found {len(indices)} rows in {len(candidates)} candidate shards; "
            f"first missing indexes: {missing[:8].tolist()}; duplicate indexes: {duplicates}; "
            f"mismatched (index, episode_index, frame_index): {mismatched}. "
            "Check for incomplete data shards or stale meta/episodes offsets."
        )

    @lru_cache(maxsize=8)  # noqa: B019 - Bound the episode array cache across all roots per worker.
    def episode_data(self, episode):
        row = self.episodes[episode]
        start, stop = row["dataset_from_index"], row["dataset_to_index"]
        columns = list(INDEX) + ["task_index"]
        if not self.annotation:
            columns.extend(
                x["key"] for cat in ("state", "action") for x in self.spec[cat]
            )
        if self.camera_pose:
            columns.extend(self.camera_pose.get("columns", []))
        table = self._episode_frames(row, columns)
        if self.annotation:
            state, state_ok = self._human_annotations(table, start, stop)
            action, action_ok = state, state_ok.copy()
        else:
            state = self._vector(table, self.spec["state"])
            action = self._vector(table, self.spec["action"])
            state_ok, action_ok = np.isfinite(state), np.isfinite(action)
            for key, valid in (
                ("state_valid_mask", state_ok),
                ("action_valid_mask", action_ok),
            ):
                if key in table.column_names:
                    valid &= matrix(table[key], valid.shape[-1], bool)
        if "frame_valid" in table.column_names:
            good = matrix(table["frame_valid"], 1, bool)
            state_ok &= good
            action_ok &= good
        transforms = None
        if self.camera_pose:
            if "matrix" in self.camera_pose:
                fixed = np.asarray(
                    self.camera_pose["matrix"], dtype=np.float64
                ).reshape(4, 4)
                transforms = np.broadcast_to(fixed, (len(table), 4, 4)).copy()
            else:
                keys = self.camera_pose["columns"]
                vectors = [
                    matrix(table[key], int(np.prod(self.features[key]["shape"])))
                    for key in keys
                ]
                transforms = camera_transform(
                    np.concatenate(vectors, axis=-1),
                    self.camera_pose.get("order", "wxyz"),
                )
            rotation = transforms[:, :3, :3]
            finite = np.isfinite(transforms).all(axis=(1, 2))
            proper = finite.copy()
            r = rotation[finite]
            proper[finite] = (
                np.isclose(np.linalg.det(r), 1.0, atol=1e-3)
                & np.isclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-3).all(
                    axis=(1, 2)
                )
                & np.isclose(transforms[finite, 3], [0, 0, 0, 1], atol=1e-6).all(axis=1)
            )
            transforms[~proper] = np.nan
            if self.camera_pose.get("direction") == "camera_from_source":
                good = np.isfinite(transforms).all(axis=(-1, -2))
                transforms[good] = np.linalg.inv(transforms[good])
            elif (
                self.camera_pose.get("direction", "source_from_camera")
                != "source_from_camera"
            ):
                raise ValueError(f"{self.root}: invalid camera transform direction")
            axes = self.camera_pose.get("axes", "native")
            if axes == "opencv":
                transforms = transforms @ np.diag([1, -1, -1, 1])
            elif axes not in {"opengl", "native"}:
                raise ValueError(f"{self.root}: invalid camera axes {axes!r}")
        return (
            state,
            state_ok,
            action,
            action_ok,
            transforms,
            table["timestamp"].to_numpy(),
            table["task_index"].to_numpy(),
        )

    def _human_annotations(self, frames, start, stop):
        path = self.root / self.annotation
        keys = [
            f"human_eef.{side}.{key}"
            for side in ("left", "right")
            for key in ("pos", "rot", "grasp", "valid")
        ]
        rows = parquet_range(path, start, stop, (*INDEX, *keys))
        indices = rows["index"].to_numpy() - start
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"Duplicate action annotations: {path}")
        if any(
            not np.array_equal(rows[key].to_numpy(), frames[key].to_numpy()[indices])
            for key in ("episode_index", "frame_index")
        ) or not np.allclose(
            rows["timestamp"].to_numpy(),
            frames["timestamp"].to_numpy()[indices],
            atol=1e-4,
            rtol=0,
        ):
            raise ValueError(f"Misaligned action annotations: {path}")
        values = np.zeros((stop - start, 16), np.float32)
        valid = np.zeros_like(values, dtype=bool)
        for i, side in enumerate(("left", "right")):
            prefix = f"human_eef.{side}."
            arm = slice(i * 8, (i + 1) * 8)
            vec = np.concatenate(
                [
                    matrix(rows[prefix + key], width)
                    for key, width in (("pos", 3), ("rot", 4), ("grasp", 1))
                ],
                axis=-1,
            )
            values[indices, arm] = vec
            valid[indices, arm] = np.isfinite(vec) & matrix(
                rows[prefix + "valid"], 1, bool
            )
        return values, valid

    def controls(self, episode, anchors):
        state, sm, action, am, extrinsic, _, _ = self.episode_data(episode)
        targets = anchors[:, None] + self.action_offsets
        state, sm, action, am = (
            state[anchors],
            sm[anchors],
            action[targets],
            am[targets],
        )
        if self.control_kind == "eef16":
            transform = extrinsic[anchors] if extrinsic is not None else None
            state, sm = encode_eef(state, sm, self.order, self.sides, transform)
            action, am = encode_eef(
                action,
                am,
                self.order,
                self.sides,
                transform[:, None] if transform is not None else None,
            )
            if self.spec.get("mask_gripper", False):
                sm[:, [7, 15]] = False
                am[..., [7, 15]] = False
        elif self.control_kind == "dexterous" and self.sides == "rl":
            state, sm, action, am = (
                values.reshape(*values.shape[:-1], 2, values.shape[-1] // 2)[
                    ..., ::-1, :
                ].reshape(values.shape)
                for values in (state, sm, action, am)
            )
        return np.where(sm, state, 0), sm, np.where(am, action, 0), am

    def control_batches(self, anchors_per_batch=128, stride=1):
        for episode, (first, stop) in enumerate(self.anchor_ranges):
            anchors = np.arange(first, stop, stride)
            for start in range(0, len(anchors), anchors_per_batch):
                yield self.controls(episode, anchors[start : start + anchors_per_batch])

    @property
    def contract(self):
        """Comparable, root-independent definition of the controller values."""
        return self._contract

    @lru_cache(maxsize=16)  # noqa: B019 - Bound per-worker sidecars globally, including multi-root datasets.
    def annotations(self):
        rows = read_json(self.sidecar_path) if self.sidecar_path.is_file() else []
        return {int(row["episode_index"]): row for row in rows}

    def text(self, episode, anchor, task_id):
        row = self.episodes[episode]
        ann = self.annotations().get(row["episode_index"], {})
        task = (
            ann.get("task_instruction")
            or self.tasks.get(int(task_id))
            or next(iter(row.get("tasks") or []), "")
        )
        active = [
            x
            for x in (ann.get("subtasks") or [])
            if x.get("start_frame") is not None
            and x.get("end_frame") is not None
            and int(x["start_frame"]) <= anchor <= int(x["end_frame"])
            and x.get("subtask_text")
        ]
        subtask = active[0]["subtask_text"] if len(active) == 1 else ""
        return str(task), str(subtask)

    def video_query(self, episode, key, timestamps):
        if key is None:
            return None
        episode = self.episodes[episode]
        prefix = f"videos/{key}/"
        chunk, file = (
            episode.get(prefix + name) for name in ("chunk_index", "file_index")
        )
        offset = episode.get(prefix + "from_timestamp")
        if (
            chunk is None
            or file is None
            or offset is None
            or not np.isfinite(offset)
            or min(chunk, file) < 0
        ):
            return None
        path = self.root / self.video_path.format(
            video_key=key, chunk_index=chunk, file_index=file
        )
        return path, timestamps + float(offset)

    def video_fps(self, key):
        return float(self.features[key].get("info", {}).get("video.fps") or self.fps)


def sources_for(manifest, dataset_id=None, robot_type=None, split="train"):
    for root, entry, window in manifest_roots(
        manifest, {dataset_id} if dataset_id is not None else None
    ):
        if (
            robot_type is not None
            and (
                entry.get("robot_type")
                or read_json(root / "meta/info.json")["robot_type"]
            )
            != robot_type
        ):
            continue
        yield Source(root, entry, window, split)


def decode_video(query, fps, size):
    import av
    import torch

    path, timestamps = query
    images = []
    with av.open(str(path)) as file:
        stream = file.streams.video[0]
        stream.codec_context.thread_count = 1
        if timestamps[0] > 0:
            file.seek(
                int(timestamps[0] / float(stream.time_base)),
                stream=stream,
                backward=True,
            )
        for frame in file.decode(stream):
            if frame.time is None:
                continue
            # CFR LeRobot video timestamps identify discrete frames. Float32
            # storage permits a small rounding error, not a missing frame.
            delta = frame.time - timestamps[len(images)]
            if delta < -0.45 / fps:
                continue
            if delta > 0.45 / fps:
                break
            images.append(
                frame.reformat(
                    width=size[1], height=size[0], format="rgb24"
                ).to_ndarray()
            )
            if len(images) == len(timestamps):
                break
    if len(images) != len(timestamps):
        raise ValueError(
            f"Video frame/time mismatch in {path}, matched {len(images)}/{len(timestamps)}"
        )
    return (
        torch.tensor(np.stack(images))
        .permute(3, 0, 1, 2)
        .contiguous()
        .float()
        .div_(127.5)
        .sub_(1)
    )


def stats_group(source):
    return source.dataset_id, source.robot_type


def stats_path(directory, group):
    from urllib.parse import quote

    def name(value):
        # Keep path components safe for both Linux and Windows. The prefix
        # also avoids reserved Windows device names and dot-directory names.
        return "id-" + quote(value, safe="-_")

    directory = Path(directory)
    return directory / name(group[0]) / (name(group[1]) + ".json")


class PretrainDataset:
    """Vanilla Hydra dataset target; select a homogeneous group for stock IDM."""

    def __init__(
        self,
        manifest,
        dataset_id=None,
        robot_type=None,
        split="train",
        video_size=(256, 352),
        video_layout="pixel",
        wrist_size=(128, 176),
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        include_sidecar_context=False,
        load_motion=False,
        motion_size=(192, 160),
        future_3d_supervision=False,
        dataset_dirs=None,
        val_set_proportion=None,
        is_training_set=None,
        num_frames=None,
        action_video_freq_ratio=None,
        processor=None,
    ):
        # The last six keys can be inherited from configs/_base_/pretrain_idm.yaml.
        # The manifest is the source of truth for paths, subsets and windows.
        self.sources = list(sources_for(manifest, dataset_id, robot_type, split))
        if not self.sources or not sum(map(len, self.sources)):
            raise ValueError(
                "No full pretraining windows for the selected source/split"
            )
        self.ends = np.cumsum([len(source) for source in self.sources]).tolist()
        self.norm = {}
        groups = {stats_group(source) for source in self.sources}
        if text_embedding_cache_dir and len(groups) != 1:
            raise ValueError(
                "Stock Vanilla training needs one dataset/robot group per loader; set dataset_id and robot_type"
            )
        if not pretrained_norm_stats and text_embedding_cache_dir:
            raise ValueError(
                "Vanilla training requires pretrained_norm_stats; compute it from the same manifest"
            )
        if pretrained_norm_stats:
            path = Path(pretrained_norm_stats)
            if path.is_file() and len(groups) != 1:
                raise ValueError(
                    "Use a stats directory when selecting multiple dataset/robot groups"
                )
            for source in self.sources:
                group = stats_group(source)
                if group not in self.norm:
                    self.norm[group] = read_json(
                        path if path.is_file() else stats_path(path, group)
                    )
                doc = self.norm[group]
                meta = doc["pretrain_data"]
                if (
                    tuple(meta["group"]) != group
                    or normalization_contract(meta["contract"]) != source.contract
                ):
                    raise ValueError(
                        f"Normalization contract differs for {source.root}"
                    )
        self.video_size, self.motion_size = tuple(video_size), tuple(motion_size)
        self.video_layout, self.wrist_size = video_layout, tuple(wrist_size)
        if video_layout not in {"pixel", W0_LAYOUT}:
            raise ValueError(f"Unsupported pretraining video_layout: {video_layout}")
        if video_layout == W0_LAYOUT and (
            min(*self.video_size, *self.wrist_size) < 1
            or self.video_size[1] != 2 * self.wrist_size[1]
        ):
            raise ValueError(
                "W0 needs positive video_size/wrist_size and head width equal to two wrist widths"
            )
        self.cache_dir = (
            Path(text_embedding_cache_dir) if text_embedding_cache_dir else None
        )
        self.context_len = context_len
        self.include_sidecar_context = include_sidecar_context
        self.load_motion, self.future_3d_supervision = (
            load_motion,
            future_3d_supervision,
        )

    def __len__(self):
        return self.ends[-1]

    @lru_cache(maxsize=32)  # noqa: B019 - Bound cached text tensors per worker.
    def _text_embedding(self, prompt):
        import torch

        digest = sha256(prompt.encode("utf-8")).hexdigest()
        payload = torch.load(
            self.cache_dir / f"{digest}.t5_len{self.context_len}.wan22ti2v5b.pt",
            weights_only=True,
            map_location="cpu",
        )
        mask = payload["mask"].bool()
        return payload["context"].masked_fill(~mask[..., None], 0), torch.ones_like(
            mask
        )

    def _pack_w0(self, source, episode, head, anchor_time):
        """Match Vanilla's premerged W0 T-canvas. Decode only the anchor wrists."""
        import torch

        height, width = self.video_size
        wrist_height, wrist_width = self.wrist_size
        canvas = head.new_zeros((3, head.shape[1], height + wrist_height, width))
        canvas[:, :, :height] = head
        present = [True]
        for i, side in enumerate(WRIST_CAMERA_KEYS):
            key = source.cameras[side]
            query = source.video_query(episode, key, anchor_time)
            available = query is not None and query[0].is_file()
            present.append(available)
            if available:
                wrist = decode_video(query, source.video_fps(key), self.wrist_size)
                canvas[:, :1, height:, i * wrist_width : (i + 1) * wrist_width] = wrist
        return canvas, torch.tensor(present, dtype=torch.bool)

    def __getitem__(self, index):
        import torch

        if not 0 <= index < len(self):
            raise IndexError(index)
        n = bisect_right(self.ends, index)
        source = self.sources[n]
        episode, anchor = source.locate(index - (self.ends[n - 1] if n else 0))
        values = source.controls(episode, np.array([anchor]))
        state, sm, action, am = (value[0] for value in values)
        doc = self.norm.get(stats_group(source))
        if doc:
            state, sm = normalize(state, sm, doc["state"]["default"])
            action, am = normalize(action, am, doc["action"]["default"])
        _, _, _, _, _, time, task_ids = source.episode_data(episode)
        positions = anchor + source.video_offsets
        timestamps = time[positions]
        query = source.video_query(episode, source.camera, timestamps)
        if query is None:
            raise ValueError(
                f"Missing RGB video reference: {source.root} episode row {episode}"
            )
        head = decode_video(query, source.video_fps(source.camera), self.video_size)
        if self.video_layout == W0_LAYOUT:
            video, views = self._pack_w0(source, episode, head, timestamps[:1])
        else:
            video = head
        task, subtask = source.text(episode, anchor, task_ids[anchor])
        text = (
            f"{task}\nSubtask: {subtask}"
            if subtask and self.include_sidecar_context
            else task
        )
        prompt = PROMPT.format(task=text)
        row = source.episodes[episode]
        sample = {
            "video": video,
            "proprio": torch.from_numpy(state[None]),
            "action": torch.from_numpy(action),
            "proprio_dim_is_pad": torch.from_numpy(~sm),
            "action_dim_valid": torch.from_numpy(am),
            "action_is_pad": torch.zeros(len(action), dtype=torch.bool),
            "proprio_is_pad": torch.zeros(1, dtype=torch.bool),
            "image_is_pad": torch.zeros(len(positions), dtype=torch.bool),
            "prompt": prompt,
            "task": task,
            "subtask": subtask,
            "sidecar_valid": bool(subtask),
            "dataset_id": source.dataset_id,
            "robot_type": source.robot_type,
            "route_id": source.route,
            "episode_index": row["episode_index"],
            "frame_index": int(anchor),
            "timestamps": torch.tensor(timestamps),
            "dataset_root": str(source.root),
        }
        if self.cache_dir:
            sample["context"], sample["context_mask"] = self._text_embedding(prompt)
        if self.video_layout == W0_LAYOUT:
            sample["video_layout"] = W0_LAYOUT
            sample["video_view_present"] = views
            sample["video_view_loss_mask"] = torch.tensor((True, False, False))
        if self.future_3d_supervision:
            sample["future_3d_rgb"] = head[:, -1].add(1).mul(0.5).contiguous()
            sample["future_3d_valid"] = torch.tensor(True)
        if self.load_motion:
            motion = source.video_query(episode, source.motion, timestamps)
            available = motion is not None and motion[0].is_file()
            sample["motion_valid"] = torch.full(
                (len(positions),), available, dtype=torch.bool
            )
            sample["motion_encoding"] = (
                source.features.get(source.motion, {})
                .get("info", {})
                .get("motion.encoding", "")
            )
            sample["motion"] = (
                decode_video(motion, source.video_fps(source.motion), self.motion_size)
                if available
                else torch.zeros(
                    (3, len(positions), *self.motion_size), dtype=torch.float32
                )
            )
        return sample


def normalize(values, valid, stats):
    valid = valid & (np.asarray(stats["global_count"]) > 0)
    mean, std = (
        np.asarray(stats[key], dtype=np.float32)
        for key in ("global_mean", "global_std")
    )
    scale = np.where(std > 0, std, 1.0)
    return np.where(valid, (values - mean) / scale, 0.0).astype(np.float32), valid
