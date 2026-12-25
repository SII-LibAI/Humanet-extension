"""Optional joint denoising for the packed W0 IDM policy."""
from typing import Any, Optional

import torch

from .models.wan22.fastwam_idm import FastWAMIDM, logger
from .models.wan22.future_3d import extend_idm_attention_mask


class ParallelW0IDM(FastWAMIDM):
    """Keep the IDM experts and replace only the inference loop."""

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = True,
        decode_video: bool = True,
    ) -> dict[str, Any]:
        del negative_prompt, text_cfg_scale, test_action_with_infer_action
        self.eval()

        if action is not None:
            logger.warning(
                "`FastWAMIDM.infer_joint` ignores `action` input; "
                "video and action are denoised jointly."
            )

        input_image, latent_h, latent_w = self._prepare_inference_input_image(input_image)

        if proprio is not None:
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t, temporal_index = self._build_inference_video_layout(num_video_frames)

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents, packed_wrist_latents = self._encode_robotwin_packed_multiview(
            input_image.unsqueeze(2 if self.latent_tshape_premerged_input else 3), tiled=tiled)
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )

        for t_video, delta_video, t_action, delta_action in zip(
            infer_timesteps_video, infer_deltas_video, infer_timesteps_action, infer_deltas_action, strict=True,
        ):
            video = self._video_pre_dit(
                x=latents_video,
                timestep=t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device),
                context=context, context_mask=context_mask, action=None,
                fuse_vae_embedding_in_latents=fuse_flag, temporal_index=temporal_index,
                packed_wrist_latents=packed_wrist_latents,
            )
            action = self.action_expert.pre_dit(
                action_tokens=latents_action,
                timestep=t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device),
                context=context, context_mask=context_mask,
            )
            branches = {"video": video, "action": action}
            attention_mask = self._build_inference_attention_mask(video, action["tokens"].shape[1])
            if self.future_3d_enabled:
                branches["future_3d"] = self.mot.mixtures["future_3d"].prepare(latents_video.shape[0])
                attention_mask = extend_idm_attention_mask(
                    attention_mask, video["tokens"].shape[1], self.action_reads_3d,
                )
            tokens = self.mot(
                embeds_all={name: pre["tokens"] for name, pre in branches.items()},
                attention_mask=attention_mask,
                freqs_all={name: pre["freqs"] for name, pre in branches.items()},
                context_all={
                    name: {"context": pre["context"], "mask": pre["context_mask"]}
                    for name, pre in (("video", video), ("action", action))
                },
                t_mod_all={name: pre["t_mod"] for name, pre in branches.items()},
            )
            pred_video = self._packed_video_post_dit(tokens["video"], video)
            pred_action = self.action_expert.post_dit(tokens["action"], action)
            latents_video = self.infer_video_scheduler.step(pred_video, delta_video, latents_video)
            latents_video[:, :, 0:1] = first_frame_latents.clone()
            latents_action = self.infer_action_scheduler.step(pred_action, delta_action, latents_action)

        result = {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
        }
        if decode_video:
            result["video"] = self._decode_latents(latents_video, tiled=tiled)
        return result
