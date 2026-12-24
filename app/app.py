"""RefDesmoke demo: runs locally in the browser on your own GPU.

    python app/app.py              then open http://127.0.0.1:7860
    python app/app.py --all-runs   also list every training run in the model menu

Image tab: smoky frame (+ optional clean reference) -> restored frame, unsure areas, changed areas.
Video tab: CCTV clip -> side-by-side video [smoky | restored | unsure areas]. If no reference is
uploaded, the median of the first N frames is used, so the clip should start before the smoke.

Final checkpoints are read from C:/data/kaggle_ckpts (override with REFDESMOKE_CKPTS), training
runs from runs/.
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from refdesmoke.infer import load_method, to_batch, to_u8  # noqa: E402
from refdesmoke.metrics import psnr_from_mse, rgb_to_y  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIRS = (Path(os.environ.get("REFDESMOKE_CKPTS", "C:/data/kaggle_ckpts")), ROOT / "runs")

CASES_DIR = ROOT / "app_test_images"

MODEL_NAMES = {
    "gated_v2_e40_s0": "RefDesmoke",
    "concat_e40_s0": "Concat (no gate)",
    "single_large_e40_s0": "Single image (no reference)",
    "dcp": "DCP (classical baseline)",
}
DEFAULT_RUNS = ("gated_v2_e40_s0", "pilot_gated_v2_s0")
_methods = {}


def find_checkpoints():
    return {p.parent.name: str(p) for d in CKPT_DIRS for p in sorted(d.glob("*/best.pt"))}


def model_choices(all_runs=False):
    """(label, value) pairs: the paper's models first, training runs only if asked for or needed."""
    ckpts = find_checkpoints()
    choices = [(name, ckpts[run]) for run, name in MODEL_NAMES.items() if run in ckpts]
    if all_runs or not choices:
        choices += [(run, path) for run, path in ckpts.items() if run not in MODEL_NAMES]
    return choices + [(MODEL_NAMES["dcp"], "dcp")]


def default_model(choices):
    ckpts, values = find_checkpoints(), [v for _, v in choices]
    return next((ckpts[r] for r in DEFAULT_RUNS if ckpts.get(r) in values), values[0])


def get_method(spec):
    if spec not in _methods:
        _methods[spec] = load_method(spec, DEVICE)
        # The first GPU pass includes one-off setup; do it here so reported times are real.
        blank = np.zeros((360, 640, 3), np.uint8)
        infer(_methods[spec], blank, blank)
    return _methods[spec]


def infer(method, smoky, ref):
    """Run one frame; returns the raw method output and the model time in ms."""
    h, w = smoky.shape[:2]
    if ref is not None:
        if ref.shape[:2] != (h, w):
            ref = cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA)
        ref = to_batch(ref, DEVICE)
    smoky = to_batch(smoky, DEVICE)
    sync = torch.cuda.synchronize if DEVICE == "cuda" else lambda: None
    sync()
    t0 = time.perf_counter()
    res = method(smoky, ref)
    sync()
    return res, 1000 * (time.perf_counter() - t0)


AMBER, PINK = (245, 166, 35), (230, 70, 140)
ERR_LOW, ERR_HIGH = 8, 30  # expected error, in 0-255 levels, where the amber starts and peaks

RESTORED, UNSURE, CHANGED = "Restored", "Unsure areas", "Changed areas"


def tint(img, alpha, color):
    alpha = alpha[..., None]
    return (img * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def mark_unsure(img, log_b):
    err = 255 * np.exp(log_b[0, 0].float().cpu().numpy())
    return tint(img, 0.8 * np.clip((err - ERR_LOW) / (ERR_HIGH - ERR_LOW), 0, 1), AMBER)


def mark_changed(img, gate):
    rejected = (gate[0, 0].float().cpu().numpy() < 0.5).astype(np.uint8)
    out = np.ascontiguousarray(tint(img, 0.35 * rejected, PINK))
    edges, _ = cv2.findContours(rejected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, edges, -1, PINK, max(1, img.shape[1] // 320))
    return out


def make_views(method, res):
    out = to_u8(res["out"])
    views = {RESTORED: out}
    # DCP has no learned uncertainty, only a haze estimate, so it gets no "unsure" view.
    if res["log_b"] is not None and method.name != "dcp":
        views[UNSURE] = mark_unsure(out, res["log_b"])
    if res["gate"] is not None:
        views[CHANGED] = mark_changed(out, res["gate"])
    return views


def run_frame(method, smoky_u8, ref_u8):
    res, ms = infer(method, smoky_u8, ref_u8)
    views = make_views(method, res)
    return views[RESTORED], views.get(UNSURE), views.get(CHANGED), ms


def limit_width(img, max_w):
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    return cv2.resize(img, (max_w, int(h * max_w / w) // 2 * 2), interpolation=cv2.INTER_AREA)


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def load_cases():
    """Complete smoky / reference / ground truth triples in app_test_images/."""
    cases = []
    for smoky in sorted(CASES_DIR.glob("case*_smoky.png")):
        case = {"smoky": smoky, **{k: smoky.with_name(smoky.name.replace("smoky", k))
                                   for k in ("reference", "ground_truth")}}
        if all(p.exists() for p in case.values()):
            cases.append(case)
    return cases


CASES = load_cases()
_truth_by_pixels = {read_rgb(c["smoky"]).tobytes(): c["ground_truth"] for c in CASES}


def psnr_y(a, b):
    """Luma PSNR, computed as in the paper."""
    ya, yb = (rgb_to_y(to_batch(x, "cpu")) for x in (a, b))
    return psnr_from_mse(((ya - yb) ** 2).mean().item())


def image_tab(smoky, ref, spec, max_w):
    if smoky is None:
        raise gr.Error("Upload a smoky image.")
    method = get_method(spec)
    if method.needs_ref and ref is None:
        raise gr.Error("This model needs a clean reference frame of the same camera view.")
    truth_path = _truth_by_pixels.get(smoky.tobytes())
    smoky = limit_width(smoky, int(max_w))
    out, conf, gate, ms = run_frame(method, smoky, ref)
    info = f"{MODEL_NAMES.get(method.name, method.name)} on {DEVICE}: {ms:.1f} ms at {smoky.shape[1]}x{smoky.shape[0]}"
    if truth_path is not None:
        truth = limit_width(read_rgb(truth_path), int(max_w))
        info += f", PSNR {psnr_y(out, truth):.1f} dB (smoky input {psnr_y(smoky, truth):.1f} dB)"
    return out, conf, gate, info


def open_writer(w, h, fps):
    tmp = Path(tempfile.mkdtemp())
    for name, fourcc in (("out.webm", "VP80"), ("out.mp4", "avc1"), ("out.mp4", "mp4v")):
        wr = cv2.VideoWriter(str(tmp / name), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
        if wr.isOpened():
            return wr, str(tmp / name)
    raise gr.Error("OpenCV could not open a video writer on this machine.")


def video_tab(video, ref, spec, n_ref, max_frames, max_w, progress=gr.Progress()):
    if video is None:
        raise gr.Error("Upload a video.")
    method = get_method(spec)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames = []
    while len(frames) < int(max_frames):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(limit_width(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), int(max_w)))
    cap.release()
    if not frames:
        raise gr.Error("Could not read any frames from the video.")

    if ref is None and method.needs_ref:
        k = max(1, min(int(n_ref), len(frames)))
        ref = np.median(np.stack(frames[:k]), axis=0).astype(np.uint8)
        ref_note = f"reference = median of first {k} frames"
    else:
        ref_note = "reference = uploaded image" if ref is not None else "no reference used"

    h, w = frames[0].shape[:2]
    writer, path = open_writer(3 * w, h, fps)
    spent = 0.0
    for f in progress.tqdm(frames, desc="desmoking"):
        out, conf, _, ms = run_frame(method, f, ref)
        spent += ms
        conf = conf if conf is not None else np.zeros_like(f)
        writer.write(cv2.cvtColor(np.hstack([f, out, conf]), cv2.COLOR_RGB2BGR))
    writer.release()
    info = f"{len(frames)} frames at {w}x{h}, {spent / len(frames):.0f} ms per frame on {DEVICE}; {ref_note}"
    return path, path, (ref if ref is not None else None), info


def build_ui(all_runs=False):
    choices = model_choices(all_runs)
    with gr.Blocks(title="RefDesmoke") as ui:
        gr.Markdown("# RefDesmoke\nReference-guided, uncertainty-aware smoke removal for fixed cameras. "
                    "Amber marks pixels the model expects to get wrong; pink marks areas that "
                    "changed since the reference.")
        with gr.Row():
            method = gr.Dropdown(choices, value=default_model(choices), label="Method")
            refresh = gr.Button("Refresh models", scale=0)
            max_w = gr.Slider(256, 1280, value=640, step=32, label="Max width (px)")
        refresh.click(lambda: gr.Dropdown(choices=model_choices(all_runs)), outputs=method)

        with gr.Tab("Image"):
            with gr.Row():
                smoky = gr.Image(label="Smoky frame", type="numpy")
                ref = gr.Image(label="Clean reference (same camera, before the fire)", type="numpy")
            go = gr.Button("Desmoke", variant="primary")
            with gr.Row():
                out = gr.Image(label="Restored")
                conf = gr.Image(label=UNSURE)
                gate = gr.Image(label=CHANGED)
            info = gr.Markdown()
            go.click(image_tab, [smoky, ref, method, max_w], [out, conf, gate, info])

        with gr.Tab("Video"):
            with gr.Row():
                video = gr.Video(label="CCTV clip (should start before the smoke)")
                vref = gr.Image(label="Optional clean reference", type="numpy")
            with gr.Row():
                n_ref = gr.Number(value=15, precision=0, label="Frames for auto reference")
                max_frames = gr.Number(value=300, precision=0, label="Max frames")
            vgo = gr.Button("Desmoke video", variant="primary")
            vout = gr.Video(label="Smoky | Restored | Unsure areas")
            vfile = gr.File(label="Download")
            used_ref = gr.Image(label="Reference used")
            vinfo = gr.Markdown()
            vgo.click(video_tab, [video, vref, method, n_ref, max_frames, max_w],
                      [vout, vfile, used_ref, vinfo])
    return ui


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RefDesmoke demo")
    parser.add_argument("--all-runs", action="store_true", help="list every training run")
    args = parser.parse_args()
    build_ui(args.all_runs).launch(server_name="127.0.0.1")
