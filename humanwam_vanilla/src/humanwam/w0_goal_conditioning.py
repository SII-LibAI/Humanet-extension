"""Opt-in head goal conditioning for the packed W0 IDM. No extra parameters."""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch
from torch.nn import functional as F

from .models.wan22.fastwam_idm import FastWAMIDM
from .w0_idm_experiments import ParallelW0IDM

_goal_latents = ContextVar("w0_goal_latents")


def resize_goal_image(image, size):
    """Return a normalized CHW tensor at the packed head view size."""
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Goal RGB must be HWC uint8")
        image = torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(127.5).sub_(1)
    if tuple(image.shape[-2:]) == tuple(size):
        return image
    return F.interpolate(image[None].float(), size=tuple(size), mode="bilinear",
                         align_corners=False, antialias=True)[0]


class _GoalConditioning:
    goal_image_conditioning = True

    @contextmanager
    def _goal_scope(self, image, tiled):
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.ndim != 4 or tuple(image.shape[1:]) != (3, *self.robotwin_packed_head_size):
            raise ValueError("goal_image must be [B, 3, head_height, head_width]")
        video = image.to(device=self.device, dtype=self.torch_dtype).unsqueeze(2)
        token = _goal_latents.set(self._encode_video_latents(video, tiled=tiled))
        try:
            yield
        finally:
            _goal_latents.reset(token)

    def training_loss(self, sample, tiled=False):
        with self._goal_scope(sample["goal_image"], tiled):
            return super().training_loss(sample, tiled=tiled)

    def infer_action(self, *args, goal_image, **kwargs):
        with self._goal_scope(goal_image, kwargs.get("tiled", False)):
            return super().infer_action(*args, **kwargs)

    def infer_joint(self, *args, goal_image=None, **kwargs):
        if goal_image is None:
            _goal_latents.get()
            return super().infer_joint(*args, **kwargs)
        with self._goal_scope(goal_image, kwargs.get("tiled", False)):
            return super().infer_joint(*args, **kwargs)

    def infer(self, *, num_frames, action_cfg_scale=1.0, **kwargs):
        return self.infer_joint(num_video_frames=num_frames, **kwargs)

    def _packed_video_pre_dit(self, **kwargs):
        pre = super()._packed_video_pre_dit(**kwargs)
        goal = self.video_expert.patchify(_goal_latents.get()).flatten(2).transpose(1, 2)
        head_frames, _, _ = pre["meta"]["head_grid_size"]
        count = pre["meta"]["head_tokens_per_frame"]
        if goal.shape[:2] != (pre["tokens"].shape[0], count):
            raise ValueError("Goal tokens must match one head frame per batch item")

        # Reuse the clean timestep and spatial RoPE. Put the goal after the rollout in time.
        clean_freqs = pre["freqs"][:count]
        time_freq = self.video_expert.freqs[0][head_frames].to(clean_freqs.device)
        goal_freqs = torch.cat((time_freq.expand(count, 1, -1),
                                clean_freqs[..., time_freq.numel():]), dim=-1)
        pre["freqs"] = torch.cat((pre["freqs"], goal_freqs), dim=0)
        pre["tokens"] = torch.cat((pre["tokens"], goal), dim=1)
        for key in ("t", "t_mod", "context_mask"):
            pre[key] = torch.cat((pre[key], pre[key][:, :count]), dim=1)
        pre["meta"]["goal_seq_len"] = count
        return pre

    def _build_packed_mot_attention_mask(self, video_pre, action_seq_len, device, **kwargs):
        base = super()._build_packed_mot_attention_mask(video_pre, action_seq_len, device, **kwargs)
        meta = video_pre["meta"]
        video_end = meta["head_seq_len"] + meta["wrist_seq_len"]
        count = meta["goal_seq_len"]
        end = video_end + count
        mask = base.new_zeros((base.shape[0] + count, base.shape[1] + count))
        mask[:video_end, :video_end] = base[:video_end, :video_end]
        mask[:video_end, end:] = base[:video_end, video_end:]
        mask[end:, :video_end] = base[video_end:, :video_end]
        mask[end:, end:] = base[video_end:, video_end:]
        # Old queries can read the goal. Goal queries can only read goal tokens.
        mask[:, video_end:end] = True
        return mask


class GoalW0IDM(_GoalConditioning, FastWAMIDM):
    pass


class GoalParallelW0IDM(_GoalConditioning, ParallelW0IDM):
    pass
