import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from humanwam.pretrain_data import Source, pack_control, three_route_slots


def test_camera_actions_use_the_target_frames_extrinsic():
    source = object.__new__(Source)
    source.control_kind = "eef16"
    source.spec = {"frame": "camera", "output_frame": "world"}
    source.order, source.sides = "wxyz", "lr"
    source.action_offsets = np.array([1, 2])
    poses = np.tile([1.0, 0, 0, 1, 0, 0, 0, 0.5] * 2, (3, 1))
    valid = np.ones_like(poses, dtype=bool)
    extrinsics = np.tile(np.eye(4), (3, 1, 1))
    extrinsics[:, 0, 3] = [10, 20, 30]
    extrinsics[1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    extrinsics[2] = np.nan
    source.episode_data = lambda _: (poses, valid, poses, valid, extrinsics, None, None)
    state, sm, action, am = source.controls(0, np.array([0]))
    assert state[0, 0] == 11 and sm.all()
    np.testing.assert_allclose(action[0, 0, :3], [20, 1, 0])
    np.testing.assert_allclose(action[0, 0, 3:7], [2**-0.5, 0, 0, 2**-0.5])
    assert not am[0, 1, :7].any() and am[0, 1, 7]


@pytest.mark.parametrize(
    "width, holes",
    [(7, [6, *range(8, 16)]), (8, list(range(8, 16))), (14, [6, 14]), (16, [])],
)
def test_joint_alignment_keeps_grippers_in_fixed_slots(width, holes):
    source = SimpleNamespace(
        control_kind="joint",
        route="test",
        root="test",
        features={"state": {"shape": [width]}, "action": {"shape": [width]}},
        spec={kind: [{"key": kind}] for kind in ("state", "action")},
    )
    route, slots = three_route_slots(source)
    values = np.arange(width, dtype=np.float32)
    packed, valid = pack_control(values, np.ones(width, dtype=bool), slots["action"])
    assert route == "robot_joint" and packed.shape == (52,)
    assert np.flatnonzero(~valid[:16]).tolist() == holes
    assert packed[7] == (6 if width in {7, 14} else 7)
    assert not valid[16:].any() and np.all(packed[~valid] == 0)
    np.testing.assert_array_equal(packed[valid], values)


def _check_projection_gradients(action, routes, valid=None):
    from humanwam.action_layout import masked_action_mean
    from humanwam.models.wan22.action_dit import ActionDiT

    model = ActionDiT(
        hidden_dim=16,
        action_dim=52,
        ffn_dim=32,
        text_dim=8,
        freq_dim=8,
        eps=1e-6,
        num_heads=2,
        attn_head_dim=8,
        num_layers=1,
        action_tokenizer_sources=["human_eef", "robot_joint", "handson"],
        default_action_tokenizer_source="human_eef",
    )
    batch = action.shape[0]
    prediction = model(
        action_tokens=action,
        timestep=torch.ones(batch),
        context=torch.zeros(batch, 3, 8),
        context_mask=torch.ones(batch, 3, dtype=torch.bool),
        action_tokenizer_source=routes,
    )
    assert prediction.shape == action.shape
    if valid is None:
        valid = torch.ones_like(action, dtype=torch.bool)
    masked_action_mean(prediction.square(), valid).mean().backward()
    for route in set(routes):
        encoder, decoder = model._action_tokenizer_modules(route)
        assert encoder.weight.grad is not None and decoder.weight.grad is not None
        route_rows = [index for index, label in enumerate(routes) if label == route]
        unused = ~valid[route_rows].any(dim=(0, 1))
        assert not decoder.weight.grad[unused].any()
    assert any(parameter.grad is not None for parameter in model.blocks.parameters())
    heads = [
        model._action_tokenizer_modules(route)[1].weight
        for route in model.action_tokenizer_sources
    ]
    assert len({head.data_ptr() for head in heads}) == 3


def test_three_independent_action_projections():
    _check_projection_gradients(
        torch.randn(3, 4, 52), ["human_eef", "robot_joint", "handson"]
    )


def test_user_demos_through_robot_video_dataset():
    manifest = os.environ.get("HUMANWAM_THREE_ROUTE_DEMO")
    if not manifest:
        pytest.skip("Set HUMANWAM_THREE_ROUTE_DEMO to the local demo manifest")
    from humanwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset

    dataset = RobotVideoDataset(
        manifest=manifest,
        three_route=True,
        video_backend="pyav",
        video_layout="robotwin_packed_multiview",
        video_size=(32, 48),
        wrist_size=(16, 24),
        pretrained_norm_stats=os.environ.get("HUMANWAM_THREE_ROUTE_DEMO_STATS"),
    )
    # One sample per dataset root. The manifest includes G2A and InternData-A1 Joint.
    indices = [0, *dataset._pretrain_sources.ends[:-1]]
    samples = [dataset[int(index)] for index in indices]
    batch = torch.utils.data.default_collate(samples)
    routes = batch["action_tokenizer_source"]
    assert set(routes) == {"human_eef", "robot_joint", "handson"}
    assert batch["action"].shape[-1] == batch["proprio"].shape[-1] == 52
    assert torch.all(batch["action"][~batch["action_dim_valid"]] == 0)
    assert any(
        sample["robot_type"] == "AgileX Split Aloha"
        and not sample["action_dim_valid"][:, [6, 14]].any()
        and sample["action_dim_valid"][:, [7, 15]].any()
        for sample in samples
    )
    _check_projection_gradients(batch["action"], routes, batch["action_dim_valid"])
