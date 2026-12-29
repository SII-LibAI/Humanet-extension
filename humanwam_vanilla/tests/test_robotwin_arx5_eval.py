from pathlib import Path
import runpy

import pytest


SCRIPTS = Path(__file__).parents[1] / "scripts"
embodiment_overrides = runpy.run_path(str(SCRIPTS / "robotwin_protocol.py"))["embodiment_overrides"]
read_dataset_dirs = runpy.run_path(str(SCRIPTS / "compute_robotwin_norm_stats.py"))["read_dataset_dirs"]


def test_arx5_pair_and_aloha_default(tmp_path):
    assets = {}
    for name in ("aloha-agilex", "ARX-X5"):
        folder = tmp_path / "assets" / name
        folder.mkdir(parents=True)
        (folder / "config.yml").write_text(f"name: {name}\n")
        assets[name] = {"file_path": str(folder.relative_to(tmp_path))}

    aloha = embodiment_overrides(tmp_path, assets, ["aloha-agilex"])
    assert aloha["dual_arm_embodied"] and "embodiment_dis" not in aloha
    assert aloha["left_robot_file"] == aloha["right_robot_file"]

    arx5 = embodiment_overrides(tmp_path, assets, ["ARX-X5", "ARX-X5", "0.6"])
    assert not arx5["dual_arm_embodied"]
    assert arx5["embodiment_dis"] == 0.6 and arx5["embodiment"] == ["ARX-X5", "ARX-X5", 0.6]
    assert arx5["left_embodiment_config"]["name"] == "ARX-X5"
    assert arx5["right_embodiment_config"]["name"] == "ARX-X5"
    with pytest.raises(ValueError, match="finite and positive"):
        embodiment_overrides(tmp_path, assets, ["ARX-X5", "ARX-X5", "nan"])


def test_stats_repo_list_requires_distinct_local_datasets(tmp_path):
    root = tmp_path / "arx5" / "adjust_bottle"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text("{}")
    repo_list = tmp_path / "repos.txt"
    repo_list.write_text("# calibration demos\n\narx5/adjust_bottle\n")
    assert read_dataset_dirs(repo_list) == [str(root.resolve())]
    repo_list.write_text("arx5/adjust_bottle\narx5/adjust_bottle\n")
    with pytest.raises(ValueError, match="distinct"):
        read_dataset_dirs(repo_list)
