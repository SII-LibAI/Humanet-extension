#!/usr/bin/env python3
"""Initialize a HumanWAM W0 weights-only checkpoint from WSA1.5."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from torch import nn

from humanwam.models.wan22.action_dit import ActionDiT
from humanwam.models.wan22.future_3d import Future3DExpert
from humanwam.models.wan22.wan_video_dit import WanVideoDiT


ACTION_IO = (
    "action_encoder.", "head.", "ego_action_encoder.", "ego_head.",
    "source_action_encoders.", "source_heads.",
)
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32, "fp32": torch.float32}


def validate_contract(source_config, model, mode):
    if source_config.get("type") != "WSA_1_5":
        raise ValueError("Source config.json must identify a WSA_1_5 checkpoint")
    if model["model_class"].rsplit(".", 1)[-1] != "FastWAMIDM" or (
        model["video_vae_layout"] != "robotwin_packed_multiview" or model.get("goal_enabled", False)
    ):
        raise ValueError("Target must use HumanWAM's packed W0 FastWAMIDM")
    video, action = model["video_dit_config"], model["action_dit_config"]
    for key in ("num_layers", "num_heads", "attn_head_dim", "text_dim"):
        if video[key] != action[key]:
            raise ValueError(f"Target MoT Video/Action {key} must match")
    common = {key: video[key] for key in ("num_layers", "num_heads", "text_dim", "freq_dim")}
    widths = dict(
        common, head_dim=video["attn_head_dim"], latent_channels=video["in_dim"],
        rgb_hidden_dim=video["hidden_dim"], rgb_ffn_dim=video["ffn_dim"],
    )
    if video["out_dim"] != video["in_dim"] or tuple(video["patch_size"]) != (1, 2, 2):
        raise ValueError("Target video channel or patch layout differs from WSA1.5 RGB")
    if mode == "video-action":
        if source_config.get("enable_action") is not True:
            raise ValueError("video-action requires a WSA1.5 mid/post-training checkpoint with Action weights")
        widths.update(action_hidden_dim=action["hidden_dim"], action_ffn_dim=action["ffn_dim"])
        if video["freq_dim"] != action["freq_dim"]:
            raise ValueError("Target Action frequency embedding differs from WSA1.5")
    for key, expected in widths.items():
        if source_config.get(key) != expected:
            raise ValueError(f"Incompatible source {key}: {source_config.get(key)!r} != {expected!r}")


def read_branch(source, prefix, expected, dtype, lora=None, ignore=()):
    found = {key.removeprefix(prefix) for key in source.keys() if key.startswith(prefix)}
    found = {key for key in found if not key.startswith(ignore)}
    adapter_layers = set()
    if lora is not None:
        rank, alpha, targets = lora
        if type(rank) is not int or rank <= 0 or type(alpha) is not int or alpha <= 0 or not targets:
            raise ValueError("Invalid WSA1.5 RGB LoRA configuration")
        for target in targets:
            matches = {
                key.removesuffix(".weight") for key, tensor in expected.items()
                if key.startswith("blocks.") and key.endswith(f".{target}.weight") and tensor.ndim == 2
            }
            if not matches or adapter_layers & matches:
                raise ValueError(f"Unknown or overlapping WSA1.5 RGB LoRA target: {target}")
            adapter_layers.update(matches)
    adapter_keys = {f"{key}.{suffix}" for key in adapter_layers for suffix in ("lora_a", "lora_b")}
    expected_keys = set(expected) | adapter_keys
    if found != expected_keys:
        missing = sorted(expected_keys - found)
        unexpected = sorted(found - expected_keys)
        raise ValueError(
            f"{prefix} checkpoint keys differ: missing ({len(missing)}) {missing[:8]}, "
            f"unexpected ({len(unexpected)}) {unexpected[:8]}"
        )

    transferred = {}
    for key, reference in expected.items():
        tensor = source.get_tensor(prefix + key)
        if tensor.shape != reference.shape or not tensor.is_floating_point():
            raise ValueError(f"{prefix}{key} has {tensor.dtype} {tuple(tensor.shape)}, expected float {tuple(reference.shape)}")
        layer = key.removesuffix(".weight")
        if layer in adapter_layers:
            a = source.get_tensor(f"{prefix}{layer}.lora_a")
            b = source.get_tensor(f"{prefix}{layer}.lora_b")
            if a.shape != (rank, tensor.shape[1]) or b.shape != (tensor.shape[0], rank):
                raise ValueError(f"{prefix}{layer} has incompatible LoRA shapes")
            tensor = torch.addmm(tensor.float(), b.float(), a.float(), alpha=alpha / rank)
        transferred[key] = tensor.to(dtype=dtype)
    return transferred


@torch.no_grad()
def convert(source_path, source_config, model, *, mode, seed, dtype):
    validate_contract(source_config, model, mode)
    video_cfg, action_cfg = model["video_dit_config"], model["action_dit_config"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        with torch.device("meta"):
            video_template = WanVideoDiT(**video_cfg).state_dict()
        action = ActionDiT(**action_cfg).to(dtype=dtype).state_dict()
        proprio = (
            nn.Linear(model["proprio_dim"], video_cfg["text_dim"]).to(dtype=dtype).state_dict()
            if model.get("proprio_dim") is not None else None
        )
        future_3d = None
        if (model.get("future_3d") or {}).get("enabled", False):
            future_3d = Future3DExpert(
                layers=video_cfg["num_layers"], num_heads=video_cfg["num_heads"],
                head_dim=video_cfg["attn_head_dim"],
                num_train_timesteps=model.get("video_scheduler", {}).get("num_train_timesteps", 1000),
            ).to(dtype=dtype).state_dict()

    lora = None
    if source_config.get("enable_action") and source_config.get("rgb_finetune_mode") == "lora":
        lora = tuple(source_config.get(f"rgb_lora_{field}") for field in ("rank", "alpha", "target_modules"))
    with safe_open(str(source_path), framework="pt", device="cpu") as source:
        video = read_branch(source, "flow.rgb.", video_template, dtype, lora=lora)
        action_count = 0
        if mode == "video-action":
            backbone = {key: tensor for key, tensor in action.items() if not key.startswith(ACTION_IO)}
            transferred = read_branch(source, "action_expert.", backbone, dtype, ignore=ACTION_IO)
            action.update(transferred)
            action_count = len(transferred)

    mot = {f"mixtures.video.{key}": tensor for key, tensor in video.items()}
    mot.update({f"mixtures.action.{key}": tensor for key, tensor in action.items()})
    if future_3d is not None:
        mot.update({f"mixtures.future_3d.{key}": tensor for key, tensor in future_3d.items()})
    payload = {"mot": mot, "step": None, "torch_dtype": str(dtype)}
    if proprio is not None:
        payload["proprio_encoder"] = proprio
    if model.get("action_component_indices") is not None:
        payload["action_component_indices"] = model["action_component_indices"]
    print(
        f"Transferred Video tensors: {len(video)}; Action tensors: {action_count}. "
        f"Fresh Action tensors: {len(action) - action_count}; Fresh 3D tensors: {len(future_3d or {})}; "
        f"Fresh proprio tensors: {len(proprio or {})}."
    )
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="WSA1.5 pretrained_model directory or model.safetensors")
    parser.add_argument("--target-config", type=Path, required=True, help="HumanWAM training YAML used for this experiment")
    parser.add_argument("--mode", choices=("video", "video-action"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Fresh initialization seed (default: target YAML seed)")
    args = parser.parse_args()

    from humanwam.config import load_config
    from omegaconf import OmegaConf

    source = args.source / "model.safetensors" if args.source.is_dir() else args.source
    if source.suffix != ".safetensors" or not source.is_file():
        parser.error(f"Expected a WSA1.5 model.safetensors file: {source}")
    if args.output.suffix != ".pt" or args.output.exists():
        parser.error("--output must be a new .pt file")
    source_config = json.loads(source.with_name("config.json").read_text(encoding="utf-8"))
    cfg = load_config(args.target_config)
    model = OmegaConf.to_container(cfg.model, resolve=True)
    precision = str(cfg.mixed_precision).lower()
    if precision not in DTYPES:
        parser.error(f"Unknown target mixed_precision: {precision}")
    seed = args.seed if args.seed is not None else int(cfg.seed)
    payload = convert(source, source_config, model, mode=args.mode, seed=seed, dtype=DTYPES[precision])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        temp = Path(directory) / args.output.name
        torch.save(payload, temp)
        os.link(temp, args.output)
    print(f"Saved {args.output} (mode={args.mode}, seed={seed}, dtype={DTYPES[precision]})")


if __name__ == "__main__":
    main()
