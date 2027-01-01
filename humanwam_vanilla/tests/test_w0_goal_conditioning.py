import hashlib
import json

import numpy as np
from PIL import Image
import pytest
import torch

from humanwam.robotwin_goal_cache import CAMERAS, EvalGoalCache, TRAIN_SCHEMA, TrainGoalCache
from humanwam.w0_goal_conditioning import GoalParallelW0IDM, GoalW0IDM
from test_vanilla_future_3d import install_tiny_future_3d, make_idm, sample


@pytest.mark.parametrize("model_class", [GoalW0IDM, GoalParallelW0IDM])
@pytest.mark.parametrize("noisy_only", [False, True])
def test_goal_conditioning_retains_weights_and_original_attention(sample, monkeypatch, model_class, noisy_only):
    original = make_idm()
    model = make_idm(model_class=model_class)
    install_tiny_future_3d(original, monkeypatch, lambda_3d=0)
    install_tiny_future_3d(model, monkeypatch, lambda_3d=0)
    model.load_state_dict(original.state_dict(), strict=True)
    model.video_cond_noise_prob = 1.0 if noisy_only else 0.5
    sample["goal_image"] = torch.zeros(1, 3, 64, 64)
    build_mask = model._build_packed_mot_attention_mask
    examined = []

    def compare_mask(video_pre, action_seq_len, device, **kwargs):
        conditioned = build_mask(video_pre, action_seq_len, device, **kwargs)
        baseline = original._build_packed_mot_attention_mask(video_pre, action_seq_len, device, **kwargs)
        meta = video_pre["meta"]
        start = meta["head_seq_len"] + meta["wrist_seq_len"]
        end = start + meta["goal_seq_len"]
        indices = list(range(start)) + list(range(end, len(conditioned)))
        assert torch.equal(conditioned[indices][:, indices], baseline)
        assert conditioned[:, start:end].all()
        assert not conditioned[start:end, indices].any()
        examined.append(conditioned)
        return conditioned

    monkeypatch.setattr(model, "_build_packed_mot_attention_mask", compare_mask)
    loss, metrics = model.training_loss(sample)
    loss.backward()
    assert torch.isfinite(loss)
    if noisy_only:
        assert metrics["idm_cond_noised_fraction"] == 1
    assert len(examined) == 2

    args = dict(
        prompt=None, input_image=sample["video"][:, :, 0], action_horizon=4, num_video_frames=5,
        context=sample["context"], context_mask=sample["context_mask"], num_inference_steps=2, seed=19,
    )
    act_a = model.infer_action(goal_image=sample["goal_image"], **args)["action"]
    act_b = model.infer_action(goal_image=torch.ones_like(sample["goal_image"]), **args)["action"]
    assert act_a.shape == act_b.shape == (4, 16)
    assert torch.isfinite(act_a).all() and torch.isfinite(act_b).all()
    assert not torch.equal(act_a, act_b)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_train_goal_cache_checks_episode_prompt_and_file(tmp_path):
    p = tmp_path / "goal.png"
    rgb = np.zeros((224, 288, 3), dtype=np.uint8)
    rgb[4:-4] = (12, 33, 55)
    Image.fromarray(rgb).save(p)
    row = dict(task="adjust_bottle", episode_index=42, instruction="Move the bottle",
               goal_image=p.name, sha256=_sha(p))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(schema=TRAIN_SCHEMA, image_size=[224, 288],
                                       tasks=[row["task"]], episodes=[row])))
    (tmp_path / "COMPLETE.json").write_text(json.dumps(
        dict(schema=TRAIN_SCHEMA, complete=True, manifest_sha256=_sha(manifest), episodes=1)
    ))
    cache = TrainGoalCache(tmp_path)
    np.testing.assert_array_equal(cache.read(cache.entry("adjust_bottle", 42, "Move the bottle")), rgb)
    assert cache.entry("adjust_bottle", 42)["instruction"] == "Move the bottle"
    with pytest.raises(ValueError, match="Missing training goal"):
        cache.entry("adjust_bottle", 43)
    with pytest.raises(ValueError, match="instruction mismatch"):
        cache.entry("adjust_bottle", 42, "Different instruction")
    p.write_bytes(p.read_bytes() + b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        cache.read(row)


def test_eval_goal_rejects_modified_initial_rgb(tmp_path):
    cache = EvalGoalCache.__new__(EvalGoalCache)
    cache.root = tmp_path
    rgb = np.zeros((3, 4, 3), dtype=np.uint8)
    files = {}
    for camera in CAMERAS:
        path = tmp_path / f"{camera}.png"
        Image.fromarray(rgb).save(path)
        files[camera] = path
    goal = tmp_path / "goal.png"
    Image.fromarray(np.zeros((224, 288, 3), dtype=np.uint8)).save(goal)

    from scipy.spatial.transform import Rotation

    head = np.eye(4)
    world_to_head = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).T
    tool = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    quat = Rotation.from_matrix(world_to_head @ tool).as_quat()
    state = np.zeros(49, dtype=np.float32)
    state[29:33] = state[37:41] = quat
    state[7] = state[15] = state[33] = state[41] = 50
    state[48] = 1
    state_file = tmp_path / "initial.npz"
    np.savez(state_file, state=state, cam2world_gl=head)
    row = dict(case_id="demo_clean/adjust_bottle/100000", goal_file=goal.name, goal_sha256=_sha(goal),
               initial_state_file=state_file.name, initial_state_sha256=_sha(state_file),
               initial_rgb_files={key: path.name for key, path in files.items()},
               initial_rgb_sha256={key: _sha(path) for key, path in files.items()})
    observation = dict(
        observation={f"{key}_camera": dict(rgb=rgb.copy(), cam2world_gl=head) for key in CAMERAS},
        joint_action={f"{side}_{key}": value for side in ("left", "right")
                      for key, value in (("arm", np.zeros(6)), ("gripper", 0.5))},
        endpose={f"{side}_{key}": value for side in ("left", "right")
                 for key, value in (("endpose", [0, 0, 0, 1, 0, 0, 0]), ("gripper", 0.5))},
    )
    assert cache.checked_goal(row, observation).shape == (224, 288, 3)
    observation["observation"]["right_camera"]["rgb"][0, 0, 0] = 1
    with pytest.raises(ValueError, match="right RGB"):
        cache.checked_goal(row, observation)
