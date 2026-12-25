import pytest
import torch

from humanwam.models.wan22.future_3d import NUM_QUERIES
from humanwam.w0_idm_experiments import ParallelW0IDM
from test_vanilla_future_3d import install_tiny_future_3d, make_idm, sample


def test_noisy_condition_reuses_training_mask(sample, monkeypatch):
    model = make_idm()
    install_tiny_future_3d(model, monkeypatch, lambda_3d=0)
    masks, inputs = [], []
    pre_dit = model._video_pre_dit

    def inspect_video(**kwargs):
        inputs.append((kwargs["x"].clone(), kwargs["timestep"].clone()))
        return pre_dit(**kwargs)

    monkeypatch.setattr(model, "_video_pre_dit", inspect_video)
    model.mot.register_forward_pre_hook(
        lambda _, args, kwargs: masks.append(kwargs["attention_mask"].clone()), with_kwargs=True,
    )
    torch.manual_seed(22)
    model.training_loss(sample)

    inputs.clear()
    clean = model.build_inputs(sample)["input_latents"]
    model.video_cond_noise_prob = 1.0
    torch.manual_seed(22)
    _, metrics = model.training_loss(sample)

    video_cond, time_cond = inputs[1]
    assert metrics["idm_cond_noised_fraction"] == 1.0 and (time_cond > 0).all()
    assert torch.equal(video_cond[:, :, :1], clean[:, :, :1])
    assert not torch.equal(video_cond[:, :, 1:], clean[:, :, 1:])
    assert torch.equal(*masks)


@pytest.mark.parametrize("reads_3d", [None, True, False])
def test_parallel_uses_joint_steps_and_preserves_video_route(sample, monkeypatch, reads_3d):
    serial = make_idm()
    parallel = make_idm(model_class=ParallelW0IDM)
    if reads_3d is not None:
        install_tiny_future_3d(serial, monkeypatch, action_reads_3d=reads_3d)
        install_tiny_future_3d(parallel, monkeypatch, action_reads_3d=reads_3d)
    parallel.load_state_dict(serial.state_dict(), strict=True)
    args = dict(
        prompt=None, input_image=sample["video"][:, :, 0], action_horizon=4, num_video_frames=5,
        context=sample["context"], context_mask=sample["context_mask"], num_inference_steps=2, seed=19,
    )

    serial_video, parallel_video, steps = [], [], []
    for model, results in ((serial, serial_video), (parallel, parallel_video)):
        original = model.infer_video_scheduler.step

        def video_step(*args, original=original, results=results):
            if results is parallel_video:
                steps.append("video")
            value = original(*args)
            results.append(value.clone())
            return value

        monkeypatch.setattr(model.infer_video_scheduler, "step", video_step)
    action_step = parallel.infer_action_scheduler.step

    def inspect_action(*args):
        steps.append("action")
        return action_step(*args)

    monkeypatch.setattr(parallel.infer_action_scheduler, "step", inspect_action)

    def inspect_mot(_, args, kwargs):
        steps.append("mot")
        tokens = kwargs["embeds_all"]
        mask = kwargs["attention_mask"]
        end_video = tokens["video"].shape[1]
        assert not mask[:end_video, end_video:].any()
        if reads_3d is not None:
            end_3d = end_video + NUM_QUERIES
            assert tokens["future_3d"].shape[1] == NUM_QUERIES
            assert mask[end_video:end_3d, :end_video].all()
            assert not mask[end_video:end_3d, end_3d:].any()
            assert bool(mask[end_3d:, end_video:end_3d].all()) is reads_3d

    parallel.mot.register_forward_pre_hook(inspect_mot, with_kwargs=True)
    serial.infer_action(**args)
    result = parallel.infer_action(**args)
    assert steps == ["mot", "video", "action"] * 2
    for baseline, experiment in zip(serial_video, parallel_video, strict=True):
        torch.testing.assert_close(baseline, experiment, atol=2e-5, rtol=2e-5)
    assert result["action"].shape == (4, 16) and torch.isfinite(result["action"]).all()
