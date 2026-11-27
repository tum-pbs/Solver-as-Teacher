"""What the README promises: packaging, configuration, CLI, downloads and the KF3D evaluation."""

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import solver_teacher
from solver_teacher.cli import download_hf_data, download_weights
from solver_teacher.model_registry import load_model_registry
from solver_teacher.models.small_cnn import SmallCNN
from solver_teacher.task_registry import load_task_registry
from solver_teacher.trainer import SaTConfig

PACKAGE = Path(solver_teacher.__file__).parent
EVALUATE = Path(__file__).parents[1] / "examples/kolmogorov/evaluate.py"


# Packaging and configuration


def test_packaged_registries_do_not_depend_on_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "p3d_s" in load_model_registry()
    assert "kf3d" in load_task_registry()
    config = SaTConfig.from_composition(
        str(PACKAGE / "configs/methods/sat0_3d.yaml"),
        model_profile="p3d_s",
        task="kf3d",
        set_overrides=[
            "allow_from_scratch=true",
            "warmup_phase=null",
            "model_checkpoint=null",
            "peft_config.r=4",
        ],
    )
    assert config.phase == "sat"
    assert config.peft_config["r"] == 4
    assert "lora_alpha" in config.peft_config


def test_config_rejects_unknown_phases_and_fields():
    with pytest.raises((ValueError, AssertionError)):
        SaTConfig(phase="unknown", allow_from_scratch=True)
    with pytest.raises(ValueError, match="Unknown"):
        SaTConfig.from_dict({"allow_from_scratch": True, "learnign_rate": 0.1})
    # The reference anchor (alpha > 0) is not part of this release.
    with pytest.raises(ValueError, match="anchor_loss_weight"):
        SaTConfig.from_dict({"allow_from_scratch": True, "anchor_loss_weight": 0.5})


def test_names_follow_the_paper():
    recipes = sorted((PACKAGE / "configs/methods").glob("*.yaml"))
    assert [p.stem for p in recipes] == ["sat0_3d"]
    config = SaTConfig(phase="sat", allow_from_scratch=True, run_id="r")
    assert config.method_label == "SaT-0"
    assert "SaT-0" in Path(config.output_dir).parts
    assert SaTConfig(phase="sft", allow_from_scratch=True).method_label == "SFT"
    # Older solver backend names map to the paper's.
    for value, expected in [
        ("state_vectorization", "state_vectorization"),
        ("solver_vectorization", "solver_vectorization"),
        ("depth_first", "state_vectorization"),
        ("full_solvers", "solver_vectorization"),
    ]:
        config = SaTConfig(allow_from_scratch=True, solver_backend=value)
        assert config.solver_backend == expected


def test_saved_config_nested_override_keeps_other_fields(tmp_path):
    config = SaTConfig(
        allow_from_scratch=True,
        model_config={"in_channels": 1, "out_channels": 1, "sample_size": 16},
    )
    path = tmp_path / "config.yaml"
    config.save_yaml(str(path))
    restored = SaTConfig.from_yaml(
        str(path), set_overrides=["model_config.sample_size=32"]
    )
    assert restored.model_config == {
        "in_channels": 1,
        "out_channels": 1,
        "sample_size": 32,
    }


@pytest.mark.parametrize(
    "command",
    ["train", "evaluate", "download_weights", "download_hf_data", "generate_apebench"],
)
def test_cli_help_is_self_contained(command, tmp_path):
    environment = dict(os.environ, PYTHONPATH=str(PACKAGE.parent))
    result = subprocess.run(
        [sys.executable, "-m", "solver_teacher.cli." + command, "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_p3d_backbone_constructs_from_the_packaged_dynamic_target():
    # Importing the factory alone does not exercise P3D's config-string import.
    pytest.importorskip("diffusers")
    pytest.importorskip("timm")
    pytest.importorskip("einops")
    from solver_teacher.models.p3d_wrapper import P3DWrapper

    model = P3DWrapper.from_pretrained(
        "", model_type="P3D-S", model_config={"in_channels": 2, "out_channels": 2}
    )
    assert model.num_channels == 2
    assert model.spatial_dims == 3
    assert type(model.backbone.model_impl).__module__.startswith(
        "solver_teacher._vendor."
    )


# Downloads, with an offline stand-in for the Hugging Face Hub


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Record the requests and write each requested file."""
    requests = []

    def hf_hub_download(repo_id, filename, repo_type=None, local_dir=None, **_):
        requests.append((repo_id, repo_type, filename))
        path = Path(local_dir or tmp_path / "hub") / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(filename)
        return str(path)

    module = types.ModuleType("huggingface_hub")
    module.hf_hub_download = hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return requests


def test_data_is_saved_under_the_example_names(hub, tmp_path):
    download_hf_data.download_subset("kf3d", tmp_path / "all")
    prefix = "3d_phy_kolm_flow_3d__kolm3d_64_re100"
    assert {p.name for p in (tmp_path / "all").iterdir()} == {
        f"{prefix}_train.npy",
        f"{prefix}_val.npy",
        f"{prefix}_test.npy",
        f"{prefix}.json",
    }
    # A single split still brings the solver settings the teacher needs.
    hub.clear()
    download_hf_data.download_subset("kf3d", tmp_path / "test", splits=["test"])
    assert hub == [
        ("thuerey-group/Solver-as-Teacher", "dataset", "KF3D/data/test.npy"),
        ("thuerey-group/Solver-as-Teacher", "dataset", "KF3D/data/metadata.json"),
    ]


def test_released_weights_are_downloaded_once(hub, tmp_path, monkeypatch):
    monkeypatch.setattr(download_weights, "PROJECT_ROOT", tmp_path)
    path = download_weights.download_released("kf3d-sat0")
    assert path == tmp_path / "Weights/released/p3d_s_kf3d_sat0.pt"
    assert path.exists()
    download_weights.download_released("kf3d-sat0")
    assert len(hub) == 1


# The KF3D example


def test_example_scores_a_checkpoint_without_pretrained_weights(tmp_path):
    model = SmallCNN(channels=1, hidden=8)
    torch.save(model.state_dict(), tmp_path / "weights.pt")
    data = np.random.default_rng(0).normal(size=(2, 5, 1, 16, 16)).astype(np.float32)
    np.save(tmp_path / "tiny_test.npy", data)
    (tmp_path / "run.yaml").write_text(
        yaml.safe_dump(
            {
                "model_name": "small_cnn",
                "model_type": "SmallCNN",
                "model_config": {"in_channels": 1, "out_channels": 1},
                # Neither of these exists: only the released checkpoint was downloaded.
                "model_checkpoint": "Weights/pretrained/missing",
                "warmup_phase": {"model_checkpoint": "Weights/pretrained/missing"},
                "phase": "sat",
                "peft_strategy": "full",
                "train_data_path": str(tmp_path / "tiny_train.npy"),
                "eval_data_path": str(tmp_path / "tiny_val.npy"),
                "pad_channels": 0,
            }
        )
    )
    command = [sys.executable, str(EVALUATE), "run.yaml", "--checkpoint", "weights.pt"]
    command += ["--trajectories", "2", "--steps", "4", "--device", "cpu"]
    command += ["--output", "report.json", "--set", "warmup_phase.num_epochs=1"]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)

    report = json.loads((tmp_path / "report.json").read_text())
    with torch.no_grad():
        state, errors = torch.from_numpy(data[:, 0]), []
        for step in range(1, 5):
            state = model(state)
            errors.append((state - torch.from_numpy(data[:, step])) ** 2)
    expected = torch.stack(errors).mean().sqrt().item()
    assert np.isclose(report["horizon_rmse"]["4"], expected, rtol=1e-6)
