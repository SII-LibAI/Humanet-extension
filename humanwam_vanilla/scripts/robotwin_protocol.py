"""Task and seed handling for the RoboTwin evaluator."""
import math


def embodiment_overrides(root, embodiment_types, selection):
    import yaml

    if len(selection) == 1:
        left = right = selection[0]
        overrides = dict(dual_arm_embodied=True, embodiment_name=left)
        embodiment = [left]
    elif len(selection) == 3:
        left, right, interval = selection
        distance = float(interval)
        if not math.isfinite(distance) or distance <= 0:
            raise ValueError("Embodiment distance must be finite and positive")
        overrides = dict(dual_arm_embodied=False, embodiment_dis=distance,
                         embodiment_name=f"{left}+{right}")
        embodiment = [left, right, distance]
    else:
        raise ValueError("Expected one dual-arm embodiment or LEFT RIGHT DISTANCE")

    overrides["embodiment"] = embodiment
    for side, name in (("left", left), ("right", right)):
        if name not in embodiment_types:
            raise ValueError(f"Unknown RoboTwin embodiment {name!r}")
        folder = (root / embodiment_types[name]["file_path"]).resolve()
        overrides[f"{side}_robot_file"] = str(folder)
        overrides[f"{side}_embodiment_config"] = yaml.safe_load((folder / "config.yml").read_text())
    return overrides


class SeedRetries:
    def __init__(self, episodes, unstable_error):
        self.unstable_error = unstable_error
        self.overlay_count = 0
        self.setup_count = 0
        self.overlay_limit = max(64, episodes * 16)
        self.setup_limit = max(32, episodes * 8)

    def retry(self, error, stage):
        """Return whether a seed can be skipped; unexpected errors remain fatal.

        The historical overlay shares its budget across expert play and both
        setup calls. Policy setup and the specific move assertion share a
        second budget. Ordinary expert failures do not consume either budget.
        """
        import numpy as np

        if stage not in ('expert', 'policy_setup'):
            raise ValueError(f'Unknown retry stage: {stage}')
        converted = isinstance(error, (TypeError, IndexError, np.linalg.LinAlgError))
        if converted:
            self.overlay_count += 1
            if self.overlay_count > self.overlay_limit:
                raise RuntimeError('Expert overlay retry budget exhausted') from error
        unstable = converted or isinstance(error, self.unstable_error)
        move_assertion = (stage == 'expert' and isinstance(error, AssertionError)
                          and str(error) == 'target_pose cannot be None for move action.')
        if (stage == 'policy_setup' and unstable) or move_assertion:
            self.setup_count += 1
            if self.setup_count > self.setup_limit:
                raise RuntimeError('Policy setup / move assertion retry budget exhausted') from error
        return unstable or move_assertion
