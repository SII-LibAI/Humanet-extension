"""The RoboTwin Clean goal sampling recipe for the W0 IDM dataset."""

import logging
from pathlib import Path

import torch

from .datasets.lerobot.robot_video_dataset import RobotVideoDataset
from .robotwin_goal_cache import TrainGoalCache
from .w0_goal_conditioning import resize_goal_image

logger = logging.getLogger(__name__)
PREGENERATED_GOAL_PROB = 0.8


class GoalRobotVideoDataset(RobotVideoDataset):
    def __init__(self, dataset_dirs, *, goal_head_size, train_goal_cache=None, **kwargs):
        if kwargs.get("goal_supervision"):
            raise ValueError("External goal conditioning and goal_supervision are mutually exclusive")
        super().__init__(dataset_dirs=dataset_dirs, **kwargs)
        self.goal_head_size = tuple(goal_head_size)
        self.goal_cache = None
        self.goal_entries = {}
        if train_goal_cache is not None:
            self.goal_cache = TrainGoalCache(train_goal_cache)
            children = self.lerobot_dataset.multi_dataset._datasets
            for index, (root, child) in enumerate(zip(dataset_dirs, children, strict=True)):
                path = Path(root)
                if path.name.lower() != "aloha-agilex_clean_50":
                    raise ValueError(f"The published training goals require Aloha Clean: {path}")
                for episode_id in child.episodes or range(child.num_episodes):
                    episode = child.meta.episodes[int(episode_id)]
                    task = self.goal_cache.resolve_task(path, episode)
                    # Converted EEF datasets may store instructions only in frame task_index.
                    # _get checks the actual sample prompt before using any cached goal.
                    tasks = episode.get("tasks")
                    row = self.goal_cache.entry(task, int(episode_id), tasks[0] if tasks else None)
                    self.goal_entries[index, int(episode_id)] = row
            logger.info("Training goals: %d matched episodes, generated=80%% terminal=20%%, cache=%s",
                        len(self.goal_entries), self.goal_cache.root)
        else:
            logger.info("Head goal images: terminal frame only")

    def _get(self, idx):
        sample = super()._get(idx)
        native_index = sample["_fastwam_sample_index"]
        if self.goal_cache is not None:
            key = self.lerobot_dataset._runtime_episode_key(native_index)
            row = self.goal_entries[key]
            instruction = row["instruction"]
            prompt = (instruction if self.text_prompt_template is None else
                      self.text_prompt_template.format(task=instruction))
            if prompt != sample["prompt"]:
                raise ValueError(
                    f"Sample prompt does not match the cached goal for {row['task']}/"
                    f"episode_{row['episode_index']:06d} (dataset index {key[0]}): "
                    f"cached={prompt!r}; sample={sample['prompt']!r}"
                )
            if torch.rand(()).item() < PREGENERATED_GOAL_PROB:
                goal = self.goal_cache.read(row)
                sample["goal_image"] = resize_goal_image(goal, self.goal_head_size)
                return sample

        terminal = self._episode_terminal_goal_image(native_index)
        # Separate-view datasets emit [V,C,H,W]. Premerged W0 puts head at the top.
        height, width = self.goal_head_size
        if terminal.ndim == 4:
            head = terminal[0]
        elif self._merged_cache is not None and not getattr(self._merged_cache, "PREMERGED_T", False):
            head = terminal[:, :terminal.shape[-2] // 3]
        else:
            head = terminal[:, :height, :width]
        sample["goal_image"] = resize_goal_image(head, self.goal_head_size)
        return sample
