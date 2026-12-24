"""Demo app logic, without a browser or trained checkpoints."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

pytest.importorskip("gradio")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import app  # noqa: E402


class FakeMethod:
    """Stands in for a gated model: rejects the left half, unsure about the top half."""
    name, needs_ref = "fake", True

    def __call__(self, smoky, ref=None):
        h, w = smoky.shape[-2:]
        gate, log_b = torch.ones(1, 1, h, w), torch.full((1, 1, h, w), -8.0)
        gate[..., : w // 2] = 0
        log_b[..., : h // 2, :] = 0
        return {"out": ref, "log_b": log_b, "gate": gate}


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setitem(app._methods, "fake", FakeMethod())


@pytest.fixture
def clip(tmp_path):
    path = str(tmp_path / "clip.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(12):
        writer.write(np.full((48, 64, 3), 60 if i < 5 else 200, np.uint8))
    writer.release()
    return path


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


def test_reference_is_scaled_to_the_frame(fake):
    res, ms = app.infer(app.get_method("fake"), np.zeros((40, 60, 3), np.uint8),
                        np.full((20, 30, 3), 255, np.uint8))
    assert res["out"].shape == (1, 3, 40, 60) and res["out"].min() == 1 and ms >= 0


def test_unsure_marks_only_touch_uncertain_pixels(fake):
    grey = np.full((40, 60, 3), 100, np.uint8)
    method = app.get_method("fake")
    views = app.make_views(method, app.infer(method, grey, grey)[0])
    unsure = views[app.UNSURE]
    assert (unsure[:20] != 100).any(-1).all() and (unsure[20:] == 100).all()


def test_changed_marks_only_touch_rejected_areas(fake):
    grey = np.full((40, 60, 3), 100, np.uint8)
    method = app.get_method("fake")
    views = app.make_views(method, app.infer(method, grey, grey)[0])
    changed = views[app.CHANGED]
    assert (changed[:, :28] != 100).any(-1).all() and (changed[:, 32:] == 100).all()


def test_dcp_shows_no_uncertainty_it_does_not_have():
    method = app.get_method("dcp")
    img = np.random.default_rng(0).integers(0, 255, (48, 64, 3), np.uint8)
    assert list(app.make_views(method, app.infer(method, img, None)[0])) == [app.RESTORED]


def test_only_complete_cases_are_listed(tmp_path, monkeypatch):
    for name in ("case01_smoky", "case01_reference", "case01_ground_truth", "case02_smoky"):
        (tmp_path / f"{name}.png").touch()
    monkeypatch.setattr(app, "CASES_DIR", tmp_path)
    assert [c["smoky"].name for c in app.load_cases()] == ["case01_smoky.png"]


def test_ground_truth_is_shown_for_known_frames(fake, tmp_path, monkeypatch):
    smoky, truth = np.full((40, 60, 3), 90, np.uint8), np.full((40, 60, 3), 100, np.uint8)
    cv2.imwrite(str(tmp_path / "truth.png"), truth)
    monkeypatch.setitem(app._truth_by_pixels, smoky.tobytes(), tmp_path / "truth.png")
    result = app.process_image(smoky, truth, "fake", 640)
    assert (result["views"][app.TRUTH] == truth).all()
    assert result["facts"][-1].startswith("PSNR inf dB, smoky input 2")


def test_missing_inputs_are_reported_on_the_field(fake):
    img = np.zeros((8, 8, 3), np.uint8)
    valid = lambda *a: [r["is_valid"] for r in app.check_image(*a, "fake", 640, app.RESTORED)]
    assert valid(img, img) == [True] * 5
    assert valid(img, None) == [True, False, True, True, True]
    assert valid(None, img) == [False, True, True, True, True]


def test_model_change_never_leaves_a_stale_result(fake):
    img = np.zeros((8, 8, 3), np.uint8)
    old = {"smoky": img, "views": {app.RESTORED: img}, "facts": []}
    assert app.rerun_image(old, img, None, "fake", 640, app.RESTORED)[0] is None
    assert app.rerun_image(old, img, img, "fake", 640, app.RESTORED)[0] is not old


def test_clip_builds_its_own_reference_and_writes_every_view(fake, clip):
    *steps, last = app.desmoke_clip(clip, None, "fake", 5, 10, 640)
    assert steps == [(i, 10) for i in range(1, 11)]
    assert abs(int(last["auto_ref"].mean()) - 60) < 8  # the smoke-free frames, not the smoky ones
    assert last["facts"][:2] == ["fake", "First 10 of 12 frames"]
    assert list(last["views"]) == [app.SIDE_BY_SIDE, app.RESTORED, app.UNSURE, app.CHANGED]
    for name, path in last["views"].items():
        cap = cv2.VideoCapture(path)
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 10
        assert cap.get(cv2.CAP_PROP_FRAME_WIDTH) == (128 if name == app.SIDE_BY_SIDE else 64)


def test_unreadable_clip_is_rejected(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    assert app.open_clip(str(bad)) is None


def test_cancelling_a_clip_releases_its_files(fake, clip):
    job = app.desmoke_clip(clip, None, "fake", 5, 10, 640)
    next(job)
    job.close()
    Path(clip).unlink()  # fails on Windows if the capture is still open
