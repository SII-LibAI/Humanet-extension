from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from humanwam.models.wan22.action_dit import ActionDiT
from humanwam.models.wan22.fastwam_idm import FastWAMIDM
from humanwam.models.wan22.future_3d import (
    NUM_QUERIES, TEACHER_LAYERS, Future3DExpert, extend_idm_attention_mask,
)
from humanwam.models.wan22.mot import MoT
from humanwam.models.wan22.wan_video_dit import WanVideoDiT


class TinyVAE(nn.Module):
    temporal_downsample_factor = 4
    upsampling_factor = 16
    model = SimpleNamespace(z_dim=4)

    def encode(self, video, **kwargs):
        assert video.ndim == 5
        sampled = F.avg_pool3d(video[:, :, ::4], (1, 16, 16))
        return torch.cat((sampled, sampled[:, :1]), dim=1)


def make_idm(model_class=FastWAMIDM, mot_class=MoT):
    shared = dict(hidden_dim=24, ffn_dim=48, text_dim=12, freq_dim=16,
                  eps=1e-6, num_heads=2, attn_head_dim=12, num_layers=6)
    video = WanVideoDiT(in_dim=4, out_dim=4, patch_size=(1, 2, 2), has_image_input=False,
                       seperated_timestep=True, video_attention_mask_mode="first_frame_causal", **shared)
    action = ActionDiT(action_dim=16, **shared)
    mot = mot_class({"video": video, "action": action}, mot_checkpoint_mixed_attn=False)
    return model_class(
        video, action, mot, TinyVAE(), text_dim=12, device="cpu", torch_dtype=torch.float32,
        video_vae_layout="robotwin_packed_multiview", latent_tshape_premerged_input=True,
        robotwin_packed_head_size=(64, 64), robotwin_packed_wrist_size=(32, 32),
        packed_head_reads_wrist0=True, packed_wrist_encode_separately=True,
    )


@pytest.fixture
def sample():
    rng = torch.Generator().manual_seed(88)
    return dict(
        video=torch.randn(1, 3, 5, 96, 64, generator=rng),
        action=torch.randn(1, 4, 16, generator=rng),
        context=torch.randn(1, 2, 12, generator=rng),
        context_mask=torch.ones(1, 2, dtype=torch.bool),
        image_is_pad=torch.zeros(1, 5, dtype=torch.bool),
        action_is_pad=torch.zeros(1, 4, dtype=torch.bool),
    )


def test_idm_mask_preserves_video_and_action_edges():
    mask = torch.eye(7, dtype=torch.bool)
    mask[5:, 2:5] = True
    expanded = extend_idm_attention_mask(mask, 5, action_reads_3d=True)
    goal_end = 5 + NUM_QUERIES
    assert torch.equal(expanded[:5, :5], mask[:5, :5])
    assert not expanded[:5, 5:].any()
    assert not expanded[5:goal_end, :2].any()
    assert expanded[5:goal_end, 2:goal_end].all()
    assert not expanded[5:goal_end, goal_end:].any()
    assert torch.equal(expanded[goal_end:, :5], mask[5:, :5])
    assert torch.equal(expanded[goal_end:, goal_end:], mask[5:, 5:])
    assert expanded[goal_end:, 5:goal_end].all()
    assert not extend_idm_attention_mask(mask, 5, False)[goal_end:, 5:goal_end].any()


def install_tiny_future_3d(model, monkeypatch, **kwargs):
    import humanwam.models.wan22.fastwam_idm as idm
    def tiny_expert(**expert_kwargs):
        return Future3DExpert(hidden_dim=24, ffn_dim=48, **expert_kwargs)
    monkeypatch.setattr(idm, "Future3DExpert", tiny_expert)
    model.configure_future_3d(**kwargs)


def test_3d_training_and_prefill_match_joint_execution(sample, monkeypatch):
    torch.manual_seed(19)
    model = make_idm()
    install_tiny_future_3d(model, monkeypatch)
    expert = model.mot.mixtures["future_3d"]

    class Teacher:
        seen = 0
        def features(self, images):
            self.seen += len(images)
            return {layer: torch.ones(len(images), NUM_QUERIES, 2048) for layer in TEACHER_LAYERS}

    teacher = model.omega_teacher = Teacher()
    sample.update(future_3d_rgb=torch.ones(1, 3, 8, 8), future_3d_valid=torch.tensor([True]))
    loss, metrics = model.training_loss(sample)
    loss.backward()
    assert teacher.seen == 1 and metrics["loss_3d"] > 0
    assert expert.queries.grad.norm() > 0
    assert all(head[1].weight.grad.norm() > 0 for head in expert.feature_heads)
    model.zero_grad(set_to_none=True)
    sample["future_3d_valid"].fill_(False)
    loss, metrics = model.training_loss(sample)
    loss.backward()
    assert teacher.seen == 1 and metrics["loss_3d"] == 0
    assert all(head[1].weight.grad is not None for head in expert.feature_heads)

    model.eval()
    with torch.no_grad():
        inputs = model.build_inputs(sample)
        t = torch.zeros(1)
        context, text_mask = inputs["context"], inputs["context_mask"]
        video = model._video_pre_dit(
            x=inputs["input_latents"], timestep=t, context=context, context_mask=text_mask, action=None,
            fuse_vae_embedding_in_latents=True, packed_wrist_latents=inputs["packed_wrist_latents"],
        )
        goal = expert.prepare(1)
        action = model.action_expert.pre_dit(action_tokens=sample["action"], timestep=t,
                                             context=context, context_mask=text_mask)
        branches = {"video": video, "future_3d": goal, "action": action}
        mixed_mask = extend_idm_attention_mask(model._build_inference_attention_mask(video, 4),
                                               video["tokens"].shape[1], True)
        payloads = {name: {"context": pre["context"], "mask": pre["context_mask"]}
                    for name, pre in branches.items() if name != "future_3d"}
        result = model.mot(
            {name: pre["tokens"] for name, pre in branches.items()}, mixed_mask,
            {name: pre["freqs"] for name, pre in branches.items()}, payloads,
            {name: pre["t_mod"] for name, pre in branches.items()},
        )
        n_video = video["tokens"].shape[1]
        n_prefix = n_video + NUM_QUERIES
        cache = model.mot.prefill_video_cache(video["tokens"], video["freqs"], video["t_mod"],
                                              payloads["video"], mixed_mask[:n_video, :n_video])
        cache = model.mot.prefill_future_3d_cache(cache, goal, mixed_mask[n_video:n_prefix, :n_prefix])
        action_tokens = model.mot.forward_action_with_video_cache(
            action["tokens"], action["freqs"], action["t_mod"], payloads["action"],
            cache, mixed_mask, n_prefix,
        )
        torch.testing.assert_close(action_tokens, result["action"], atol=2e-5, rtol=2e-5)
        inference = model.infer_joint(None, sample["video"][:, :, 0], num_video_frames=5, action_horizon=4,
                                      context=sample["context"], context_mask=sample["context_mask"],
                                      num_inference_steps=2, seed=20, decode_video=False)
        assert inference["action"].shape == (4, 16) and torch.isfinite(inference["action"]).all()
        assert teacher.seen == 1


def test_old_and_new_checkpoint_loading(tmp_path, monkeypatch):
    baseline = make_idm()
    legacy = tmp_path / "vanilla.pt"
    baseline.save_checkpoint(legacy)
    model = make_idm()
    install_tiny_future_3d(model, monkeypatch)
    model.load_checkpoint(legacy)
    for key, tensor in baseline.mot.state_dict().items():
        assert torch.equal(tensor, model.mot.state_dict()[key])
    new = tmp_path / "omega.pt"
    model.save_checkpoint(new)
    with torch.no_grad():
        model.mot.mixtures["future_3d"].queries.zero_()
    model.load_checkpoint(new)
    assert model.mot.mixtures["future_3d"].queries.norm() > 0
    payload = torch.load(new, weights_only=True)
    del payload["mot"]["mixtures.future_3d.queries"]
    torch.save(payload, new)
    with pytest.raises(ValueError, match="Incompatible W0 Omega checkpoint"):
        model.load_checkpoint(new)
