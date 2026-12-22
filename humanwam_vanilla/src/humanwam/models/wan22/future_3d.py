"""Main-camera VGGT-Omega distillation for the packed IDM policy."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from humanwam.utils.logging_config import get_logger

from .wan_video_dit import GateModule, SelfAttention, precompute_freqs_cis, sinusoidal_embedding_1d

logger = get_logger(__name__)
TEACHER_LAYERS = (4, 11, 17, 23)
NUM_QUERIES = 273
TEACHER_WIDTH = 2048


class Future3DBlock(nn.Module):
    def __init__(self, hidden_dim, ffn_dim, num_heads, head_dim):
        super().__init__()
        self.num_heads = num_heads
        self.self_attn = SelfAttention(hidden_dim, head_dim, num_heads)
        self.norm1 = nn.LayerNorm(hidden_dim, eps=1e-6, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=1e-6, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, ffn_dim), nn.GELU(approximate="tanh"),
                                 nn.Linear(ffn_dim, hidden_dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, hidden_dim) / hidden_dim**0.5)
        self.gate = GateModule()


class Future3DExpert(nn.Module):
    def __init__(self, *, layers, num_heads, head_dim, num_train_timesteps,
                 hidden_dim=768, ffn_dim=3072, use_gradient_checkpointing=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads, self.attn_head_dim = num_heads, head_dim
        self.num_train_timesteps = num_train_timesteps
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.student_layers = tuple(round(layer / 23 * (layers - 1)) for layer in TEACHER_LAYERS)
        if len(set(self.student_layers)) != len(TEACHER_LAYERS):
            raise ValueError("Future3D requires four distinct student layers")
        self.queries = nn.Parameter(torch.randn(1, NUM_QUERIES, hidden_dim) * 0.02)
        slots = sinusoidal_embedding_1d(hidden_dim, torch.arange(NUM_QUERIES, dtype=torch.float32))
        self.register_buffer("slot_positions", slots.unsqueeze(0), persistent=False)
        # Keep complex RoPE off the parameter dtype conversion path.
        self.freqs = precompute_freqs_cis(head_dim, NUM_QUERIES).unsqueeze(1)
        self.time_embedding = nn.Sequential(nn.Linear(256, hidden_dim), nn.SiLU(),
                                            nn.Linear(hidden_dim, hidden_dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim))
        self.blocks = nn.ModuleList(
            Future3DBlock(hidden_dim, ffn_dim, num_heads, head_dim) for _ in range(layers)
        )
        self.feature_heads = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, TEACHER_WIDTH))
            for _ in TEACHER_LAYERS
        )

    def prepare(self, batch_size):
        tokens = (self.queries + 0.5 * self.slot_positions).expand(batch_size, -1, -1)
        timestep = tokens.new_full((batch_size,), self.num_train_timesteps * 0.5)
        t = self.time_embedding(sinusoidal_embedding_1d(256, timestep))
        return {"tokens": tokens, "freqs": self.freqs.to(tokens.device),
                "t_mod": self.time_projection(t).unflatten(1, (6, self.hidden_dim))}

    def distillation_loss(self, captured, teacher, images, valid):
        """Mask before the projection and run the frozen teacher on valid images only."""
        reference = captured[self.student_layers[0]]
        if valid.dtype != torch.bool or valid.shape != (reference.shape[0],):
            raise ValueError("future_3d_valid must be boolean [B]")
        if images.ndim != 4 or images.shape[:2] != (reference.shape[0], 3):
            raise ValueError("future_3d_rgb must be [B,3,H,W]")
        valid = valid.to(reference.device)
        targets = teacher.features(images.to(reference.device)[valid]) if valid.any() else None
        losses = []
        for head, student_layer, teacher_layer in zip(
            self.feature_heads, self.student_layers, TEACHER_LAYERS, strict=True
        ):
            pred = head(captured[student_layer][valid]).float()
            if targets is None:
                # Keep the projection parameters in the graph on ranks with no valid targets.
                losses.append(pred.sum())
                continue
            target = targets[teacher_layer].float()
            if pred.shape != target.shape:
                raise ValueError(f"Student/teacher feature shape mismatch at Omega layer {teacher_layer}")
            cosine = (1 - F.cosine_similarity(pred, target, dim=-1, eps=1e-6)).mean()
            mse = F.mse_loss(F.layer_norm(pred, (TEACHER_WIDTH,)), F.layer_norm(target, (TEACHER_WIDTH,)))
            losses.append(mse + cosine)
        return torch.stack(losses).mean()


class OmegaTeacher:
    """External frozen teacher, created on the first valid 3D training batch."""

    def __init__(self, checkpoint_path, dtype):
        self.checkpoint_path = checkpoint_path
        self.dtype = dtype
        self.model = None

    def _load(self, device):
        if self.model is not None:
            return
        if not self.checkpoint_path or not Path(self.checkpoint_path).is_file():
            raise FileNotFoundError("Set model.future_3d.omega_checkpoint_path to vggt_omega_1b_256_text.pt")
        try:
            from vggt_omega.models import VGGTOmega
        except ImportError as exc:
            raise ImportError("Install the pinned vggt-omega dependency described in docs/robotwin_omega.md") from exc
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            model = VGGTOmega(enable_alignment=True, use_checkpoint=False, autocast=False)
        state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        wrappers = [key for key in ("state_dict", "model_state", "model") if key in state]
        if len(wrappers) > 1:
            raise ValueError(f"Ambiguous Omega checkpoint containers: {wrappers}")
        model.load_state_dict(state[wrappers[0]] if wrappers else state, strict=True)
        if model.aggregator.patch_token_start != 17 or not set(TEACHER_LAYERS).issubset(
            model.aggregator.cached_layer_indices
        ):
            raise ValueError("Unexpected Omega token order or unavailable intermediate layers")
        self.model = model.to(device=device, dtype=self.dtype).eval().requires_grad_(False)
        logger.info("Loaded frozen VGGT-Omega teacher from %s", self.checkpoint_path)

    @torch.no_grad()
    def features(self, images):
        if not torch.isfinite(images).all() or (images.min() < 0 or images.max() > 1):
            raise ValueError("Omega requires finite RGB pixels in [0,1]")
        self._load(images.device)
        pixels = F.interpolate(images.float(), size=(256, 256), mode="bilinear", align_corners=False)
        with torch.autocast(device_type=images.device.type, dtype=self.dtype,
                            enabled=images.device.type == "cuda" and self.dtype != torch.float32):
            hidden, start = self.model.aggregator(pixels[:, None].to(dtype=self.dtype))
        if start != 17:
            raise ValueError("Expected one camera and sixteen register tokens before Omega patch tokens")
        features = {}
        for layer in TEACHER_LAYERS:
            target = hidden[layer]
            if target is None or target.shape != (images.shape[0], 1, NUM_QUERIES, TEACHER_WIDTH):
                raise ValueError(f"Unexpected Omega feature shape at layer {layer}")
            features[layer] = target[:, 0]
        return features


def extend_idm_attention_mask(mask, video_tokens, action_reads_3d):
    """Insert G between video and action. G inherits the action-to-video visibility."""
    actions = mask.shape[0] - video_tokens
    if actions <= 0:
        raise ValueError("3D conditioning requires the IDM action visibility template")
    goal_end = video_tokens + NUM_QUERIES
    expanded = mask.new_zeros((goal_end + actions, goal_end + actions))
    expanded[:video_tokens, :video_tokens] = mask[:video_tokens, :video_tokens]
    expanded[video_tokens:goal_end, :video_tokens] = mask[video_tokens, :video_tokens]
    expanded[video_tokens:goal_end, video_tokens:goal_end] = True
    expanded[goal_end:, :video_tokens] = mask[video_tokens:, :video_tokens]
    expanded[goal_end:, video_tokens:goal_end] = action_reads_3d
    expanded[goal_end:, goal_end:] = mask[video_tokens:, video_tokens:]
    return expanded
