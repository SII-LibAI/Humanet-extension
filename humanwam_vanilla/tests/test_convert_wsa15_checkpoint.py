from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from humanwam.models.wan22.action_dit import ActionDiT
from humanwam.models.wan22.fastwam_idm import FastWAMIDM
from humanwam.models.wan22.mot import MoT
from humanwam.models.wan22.wan_video_dit import WanVideoDiT


CONVERTER = runpy.run_path(str(Path(__file__).parents[1] / "scripts/convert_wsa15_checkpoint.py"))
CONVERT = CONVERTER["convert"]
ACTION_IO = CONVERTER["ACTION_IO"]


@pytest.fixture
def checkpoint(tmp_path):
    shared = dict(hidden_dim=24, ffn_dim=48, text_dim=12, freq_dim=16,
                  eps=1e-6, num_heads=2, attn_head_dim=12, num_layers=2)
    video_cfg = dict(shared, in_dim=4, out_dim=4, has_image_input=False, patch_size=(1, 2, 2))
    action_cfg = dict(shared, action_dim=16, separate_ego_action_tokenizer=True)
    model = dict(
        model_class="humanwam.models.wan22.fastwam_idm.FastWAMIDM",
        video_vae_layout="robotwin_packed_multiview", proprio_dim=16,
        video_dit_config=video_cfg, action_dit_config=action_cfg,
    )
    video = WanVideoDiT(**video_cfg)
    action = ActionDiT(**dict(action_cfg, action_dim=79, separate_ego_action_tokenizer=False))
    weights = {f"flow.rgb.{k}": v.clone() for k, v in video.state_dict().items()}
    weights.update({f"action_expert.{k}": v.clone() for k, v in action.state_dict().items()})
    weights["proprio_encoder.weight"] = torch.ones(12, 79)
    config = dict(type="WSA_1_5", num_layers=2, num_heads=2, head_dim=12, latent_channels=4,
                  rgb_hidden_dim=24, rgb_ffn_dim=48, action_hidden_dim=24, action_ffn_dim=48,
                  text_dim=12, freq_dim=16, enable_action=True, rgb_finetune_mode="full")
    source = tmp_path / "model.safetensors"
    save_file(weights, str(source))
    return source, config, model, weights


def test_video_and_action_boundaries(checkpoint, tmp_path):
    source, config, model, weights = checkpoint
    fresh = CONVERT(source, config, model, mode="video", seed=17, dtype=torch.float32)
    both = CONVERT(source, config, model, mode="video-action", seed=17, dtype=torch.float32)

    for key, tensor in both["mot"].items():
        if key.startswith("mixtures.video."):
            assert torch.equal(tensor, weights["flow.rgb." + key.removeprefix("mixtures.video.")])
            assert torch.equal(tensor, fresh["mot"][key])
        else:
            name = key.removeprefix("mixtures.action.")
            if name.startswith(ACTION_IO):
                assert torch.equal(tensor, fresh["mot"][key])
            else:
                assert torch.equal(tensor, weights["action_expert." + name])
    assert not torch.equal(fresh["mot"]["mixtures.action.blocks.0.self_attn.q.weight"],
                           both["mot"]["mixtures.action.blocks.0.self_attn.q.weight"])
    assert torch.equal(fresh["proprio_encoder"]["weight"], both["proprio_encoder"]["weight"])
    path = tmp_path / "init.pt"
    torch.save(both, path)
    restored = torch.load(path, weights_only=True)
    assert restored["step"] is None and "optimizer" not in restored
    assert restored["proprio_encoder"]["weight"].shape == (12, 16)
    action = ActionDiT(**model["action_dit_config"])
    video = WanVideoDiT(**model["video_dit_config"])
    mot = MoT({"video": video, "action": action})
    vae = torch.nn.Module()
    vae.model = SimpleNamespace(z_dim=4)
    vae.upsampling_factor = 16
    policy = FastWAMIDM(
        video, action, mot, vae, text_dim=12, proprio_dim=16,
        device="cpu", torch_dtype=torch.float32,
        video_vae_layout="robotwin_packed_multiview", latent_tshape_premerged_input=True,
        robotwin_packed_head_size=(64, 64), robotwin_packed_wrist_size=(32, 32),
    )
    policy.load_checkpoint(path)
    for key, tensor in policy.mot.state_dict().items():
        assert torch.equal(tensor, restored["mot"][key])
    assert torch.equal(policy.proprio_encoder.weight, restored["proprio_encoder"]["weight"])


def test_merge_rgb_lora_and_fail_on_missing_action(checkpoint):
    source, config, model, weights = checkpoint
    key = "flow.rgb.blocks.0.self_attn.q"
    for layer in range(2):
        prefix = f"flow.rgb.blocks.{layer}.self_attn.q"
        weights[f"{prefix}.lora_a"] = torch.ones(2, 24)
        weights[f"{prefix}.lora_b"] = torch.ones(24, 2)
    config.update(rgb_finetune_mode="lora", rgb_lora_rank=2, rgb_lora_alpha=4,
                  rgb_lora_target_modules=["self_attn.q"])
    save_file(weights, str(source))
    result = CONVERT(source, config, model, mode="video-action", seed=17, dtype=torch.float32)
    torch.testing.assert_close(result["mot"]["mixtures.video.blocks.0.self_attn.q.weight"],
                               weights[f"{key}.weight"] + 4)
    del weights["action_expert.blocks.0.self_attn.q.weight"]
    source = source.with_name("missing_action.safetensors")
    save_file(weights, str(source))
    with pytest.raises(ValueError, match="blocks.0.self_attn.q.weight"):
        CONVERT(source, config, model, mode="video-action", seed=17, dtype=torch.float32)
    CONVERT(source, config, model, mode="video", seed=17, dtype=torch.float32)
