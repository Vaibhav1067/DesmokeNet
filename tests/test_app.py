"""Demo app logic, without a browser or trained checkpoints."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("gradio")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import app  # noqa: E402


def make_run(folder, name):
    (folder / name).mkdir(parents=True)
    (folder / name / "best.pt").touch()


def test_final_models_come_first_with_readable_names(tmp_path, monkeypatch):
    final, runs = tmp_path / "final", tmp_path / "runs"
    make_run(final, "gated_v2_e40_s0")
    make_run(runs, "abl_single_s0")
    monkeypatch.setattr(app, "CKPT_DIRS", (final, runs))
    choices = app.model_choices()
    assert [name for name, _ in choices] == ["RefDesmoke", "DCP (classical baseline)"]
    assert app.default_model(choices) == choices[0][1]
    assert "abl_single_s0" in dict(app.model_choices(all_runs=True))


def test_models_fall_back_to_training_runs_then_dcp(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "CKPT_DIRS", (tmp_path,))
    assert app.default_model(app.model_choices()) == "dcp"
    make_run(tmp_path, "abl_gated_s0")
    make_run(tmp_path, "pilot_gated_v2_s0")
    assert "pilot_gated_v2_s0" in app.default_model(app.model_choices())
