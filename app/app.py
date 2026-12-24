"""RefDesmoke demo: runs locally in the browser on your own GPU.

    python app/app.py              then open http://127.0.0.1:7860
    python app/app.py --all-runs   also list every training run in the model menu

Image tab: smoky frame + clean reference -> before/after slider, with the areas the model is
unsure about or where the reference is out of date marked on the result.
Video tab: CCTV clip -> the same views as video. Without a reference image, the median of the
first frames is used, so the clip should start before the smoke.

Final checkpoints are read from C:/data/kaggle_ckpts (override with REFDESMOKE_CKPTS), training
runs from runs/.
"""
import argparse
import itertools
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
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
OUT_DIR = tempfile.TemporaryDirectory(prefix="refdesmoke_")  # removed when the app exits

# ---------------------------------------------------------------- models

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


# ---------------------------------------------------------------- inference and overlays

AMBER, PINK = (245, 166, 35), (230, 70, 140)
ERR_LOW, ERR_HIGH = 8, 30  # expected error, in 0-255 levels, where the amber starts and peaks

RESTORED, UNSURE, CHANGED, TRUTH = "Restored", "Unsure areas", "Changed areas", "Ground truth"
SIDE_BY_SIDE = "Side by side"
CAPTIONS = {
    RESTORED: "Drag the handle: smoky input on the left, smoke removed on the right.",
    SIDE_BY_SIDE: "Smoky input on the left, smoke removed on the right.",
    UNSURE: '<i class="key amber"></i>Amber marks pixels the model expects to get wrong. '
            "Stronger means less certain.",
    CHANGED: '<i class="key pink"></i>Pink marks areas that changed since the reference, '
             "so the model ignored it there.",
    TRUTH: "The real smoke-free frame, for checking the result.",
}


def limit_width(img, max_w):
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    return cv2.resize(img, (int(max_w), int(h * max_w / w) // 2 * 2), interpolation=cv2.INTER_AREA)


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


# ---------------------------------------------------------------- test cases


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


# ---------------------------------------------------------------- image tab


def caption(view):
    return f'<p class="caption">{CAPTIONS[view]}</p>'


def facts(*items):
    return '<p class="facts">' + "".join(f"<span>{i}</span>" for i in items) + "</p>"


def process_image(smoky, ref, spec, max_w):
    """Returns {"smoky", "views", "facts"} for one frame."""
    truth_path = _truth_by_pixels.get(smoky.tobytes())
    method = get_method(spec)
    smoky = limit_width(smoky, max_w)
    res, ms = infer(method, smoky, ref)
    views = make_views(method, res)
    h, w = smoky.shape[:2]
    items = [MODEL_NAMES.get(method.name, method.name), f"{w} × {h}", f"{ms:.0f} ms"]
    if truth_path is not None:
        views[TRUTH] = limit_width(read_rgb(truth_path), max_w)
        before, after = (psnr_y(x, views[TRUTH]) for x in (smoky, views[RESTORED]))
        items.append(f"PSNR {after:.1f} dB, smoky input {before:.1f} dB")
    return {"smoky": smoky, "views": views, "facts": items}


def show_result(result, view):
    """Updates for [result, empty, panel, slider, view, caption, facts]."""
    if result is None:
        return None, gr.update(visible=True), gr.update(visible=False), None, gr.skip(), "", ""
    names = list(result["views"])
    view = view if view in names else RESTORED
    return (result, gr.update(visible=False), gr.update(visible=True),
            (result["smoky"], result["views"][view]), gr.update(choices=names, value=view),
            caption(view), facts(*result["facts"]))


def run_image(smoky, ref, spec, max_w, view):
    return show_result(process_image(smoky, ref, spec, max_w), view)


def check_image(smoky, ref, spec, max_w, view):
    needs_ref = get_method(spec).needs_ref
    ok = gr.validate(True, "")
    return [gr.validate(smoky is not None, "Add a smoky frame first."),
            gr.validate(ref is not None or not needs_ref,
                        "Add a clean frame from the same camera. This model compares the two."),
            ok, ok, ok]


def rerun_image(result, smoky, ref, spec, max_w, view):
    """After a model change: refresh a result that is on screen, never leave a stale one."""
    if result is None:
        return [gr.skip()] * 7
    if smoky is None or (ref is None and get_method(spec).needs_ref):
        return show_result(None, view)
    return run_image(smoky, ref, spec, max_w, view)


def switch_view(result, view):
    if result is None or view not in result["views"]:
        return gr.skip(), gr.skip()
    return (result["smoky"], result["views"][view]), caption(view)


def pick_case(event: gr.SelectData):
    case = CASES[event.index]
    return str(case["smoky"]), str(case["reference"])


# ---------------------------------------------------------------- video tab


def open_clip(path):
    """(capture, frame count, fps) or None if OpenCV cannot read it."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_WIDTH) < 1:
        cap.release()
        return None
    return cap, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 25


def read_frames(cap, limit, max_w):
    for _ in range(limit):
        ok, frame = cap.read()
        if not ok:
            return
        yield limit_width(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), max_w)


def open_writer(folder, name, w, h, fps):
    for ext, fourcc in ((".webm", "VP80"), (".mp4", "avc1"), (".mp4", "mp4v")):
        path = str(Path(folder) / (name + ext))
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
        if writer.isOpened():
            return writer, path
    raise gr.Error("Could not write a video on this machine: OpenCV has no usable codec.")


def write_views(method, smoky, res, folder, fps, writers, paths):
    """Append one frame to each view's video, opening the files on the first frame."""
    views = make_views(method, res)
    for name, img in {SIDE_BY_SIDE: np.hstack([smoky, views[RESTORED]]), **views}.items():
        if name not in writers:
            h, w = img.shape[:2]
            stem = "refdesmoke_" + name.lower().replace(" ", "_")
            writers[name], paths[name] = open_writer(folder, stem, w, h, fps)
        writers[name].write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def desmoke_clip(path, ref, spec, n_ref, max_frames, max_w):
    """Yields (frames done, frames to do), then the finished {"views", "facts", "auto_ref"}."""
    opened = open_clip(path)
    if opened is None:
        raise gr.Error("Could not read this video. Try an MP4 file.")
    cap, total, fps = opened
    method, writers, paths = get_method(spec), {}, {}
    try:
        frames = read_frames(cap, int(max_frames), max_w)
        auto_ref = None
        if ref is None and method.needs_ref:
            first = list(itertools.islice(frames, max(1, int(n_ref))))
            if not first:
                raise gr.Error("This video has no readable frames.")
            ref = auto_ref = np.median(np.stack(first), axis=0).astype(np.uint8)
            frames = itertools.chain(first, frames)

        todo = min(total, int(max_frames)) if total > 0 else int(max_frames)
        folder, done, spent, writing = tempfile.mkdtemp(dir=OUT_DIR.name), 0, 0.0, None
        with ThreadPoolExecutor(1) as pool:  # draw and encode while the GPU runs the next frame
            for smoky in frames:
                res, ms = infer(method, smoky, ref)
                if writing is not None:
                    writing.result()
                writing = pool.submit(write_views, method, smoky, res, folder, fps, writers,
                                      paths)
                done, spent = done + 1, spent + ms
                yield done, max(todo, done)
            if writing is not None:
                writing.result()
        if not done:
            raise gr.Error("This video has no readable frames.")
    finally:  # also runs when the user cancels
        cap.release()
        for writer in writers.values():
            writer.release()

    h, w = smoky.shape[:2]
    count = f"First {done} of {total} frames" if total > done else f"{done} frames"
    yield {"views": paths, "auto_ref": auto_ref,
           "facts": [MODEL_NAMES.get(method.name, method.name), count, f"{w} × {h}",
                     f"{spent / done:.0f} ms per frame"]}


def preview_clip(path):
    """Updates for [clip, result, empty, panel, player, view, caption, facts, auto_ref]."""
    hidden = gr.update(visible=False)
    if path is None:
        return None, None, gr.update(visible=True), hidden, None, hidden, "", "", hidden
    opened = open_clip(path)
    if opened is None:
        gr.Warning("Could not read this video. Try an MP4 file.")
        return None, None, gr.update(visible=True), hidden, None, hidden, "", "", hidden
    cap, total, fps = opened
    w, h = (int(cap.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return (path, None, hidden, gr.update(visible=True), path, hidden,
            '<p class="caption">Your clip, before processing.</p>',
            facts(f"{total} frames", f"{w} × {h}", f"{fps:.0f} fps"), hidden)


def run_video(path, ref, spec, n_ref, max_frames, max_w):
    """Updates for [result, player, view, caption, facts, auto_ref, run button, cancel button]."""
    skip, running = gr.skip(), (gr.update(visible=False), gr.update(visible=True))
    yield skip, skip, skip, skip, facts("Starting"), skip, *running
    shown = 0.0
    for step in desmoke_clip(path, ref, spec, n_ref, max_frames, max_w):
        # A page update costs about as much as a frame, so send a few per second at most.
        if isinstance(step, tuple) and time.perf_counter() - shown > 0.3:
            shown = time.perf_counter()
            done, todo = step
            bar = f'<progress value="{done}" max="{todo}"></progress>Frame {done} of {todo}'
            yield skip, skip, skip, skip, facts(bar), skip, skip, skip
    names = list(step["views"])
    auto_ref = step["auto_ref"]
    yield (step, step["views"][SIDE_BY_SIDE],
           gr.update(choices=names, value=SIDE_BY_SIDE, visible=True), caption(SIDE_BY_SIDE),
           facts(*step["facts"]), gr.update(value=auto_ref, visible=auto_ref is not None),
           gr.update(visible=True), gr.update(visible=False))


def check_video(path, *rest):
    return [gr.validate(path is not None, "Add a clip first."),
            *(gr.validate(True, "") for _ in rest)]


def switch_video(result, view):
    if result is None or view not in result["views"]:
        return gr.skip(), gr.skip()
    return result["views"][view], caption(view).replace("Drag the handle: s", "S")


# ---------------------------------------------------------------- interface


VIEWER_HEIGHT = "clamp(300px, calc(100vh - 372px), 640px)"  # keeps the page on one screen


def make_theme():
    """One neutral dark look for both browser colour schemes, so footage is what stands out."""
    bg, panel, raised, line = "#131313", "#1b1b1b", "#262626", "#333333"
    text, muted, strong = "#ededed", "#a6a6a6", "#ffffff"
    values = {
        "body_background_fill": bg, "body_text_color": text, "body_text_color_subdued": muted,
        "background_fill_primary": panel, "background_fill_secondary": bg,
        "border_color_primary": line, "border_color_accent": muted, "color_accent_soft": raised,
        "block_background_fill": panel, "block_border_color": line, "block_shadow": "none",
        "block_label_background_fill": "transparent", "block_label_text_color": text,
        "block_title_text_color": text, "block_info_text_color": muted,
        "input_background_fill": raised, "input_border_color": line,
        "input_border_color_focus": muted, "input_placeholder_color": muted,
        "slider_color": text, "link_text_color": text, "link_text_color_hover": strong,
        "button_primary_background_fill": text, "button_primary_background_fill_hover": strong,
        "button_primary_text_color": bg, "button_primary_text_color_hover": bg,
        "button_primary_border_color": text, "button_primary_border_color_hover": strong,
        "button_secondary_background_fill": raised, "button_secondary_text_color": text,
        "button_secondary_background_fill_hover": line, "button_secondary_border_color": line,
    }
    theme = gr.themes.Base(primary_hue="neutral", secondary_hue="neutral", neutral_hue="neutral",
                           radius_size="sm")
    return theme.set(**values, **{f"{k}_dark": v for k, v in values.items()})


def build_ui(all_runs=False):
    choices = model_choices(all_runs)
    start = default_model(choices)
    start_needs_ref = get_method(start).needs_ref

    with gr.Blocks(title="RefDesmoke", fill_width=True, delete_cache=(3600, 86400)) as ui:
        with gr.Row(elem_id="top"):
            gr.HTML("<h1>RefDesmoke</h1><p>Removes smoke from fixed-camera footage by comparing "
                    "it with a clean frame of the same view.</p>", padding=False)
            model = gr.Dropdown(choices, value=start, label="Model", filterable=False,
                                scale=0, min_width=280)

        with gr.Tab("Image"), gr.Row(elem_classes="work"):
            with gr.Column(scale=0, min_width=300, elem_classes="inputs"):
                smoky = gr.Image(label="Smoky frame", sources=["upload"], height=190,
                                 placeholder="Drop an image or click to choose", buttons=[],
                                 elem_classes="field")
                ref = gr.Image(label="Clean reference, same camera", height=190,
                               sources=["upload"], buttons=[],
                               placeholder="Drop an image or click to choose",
                               elem_classes="field", visible=start_needs_ref)
                go = gr.Button("Remove smoke", variant="primary")
                with gr.Accordion("Settings", open=False):
                    max_w = gr.Slider(256, 1280, value=1280, step=32, label="Processing width (px)",
                                      info="Wider frames are scaled down.")
            with gr.Column(elem_classes="stage"):
                result = gr.State()
                empty = gr.HTML('<div class="empty"><p>Your result will appear here.</p><p>'
                                + ("Pick a test case below, or add your own frames."
                                   if CASES else "Add a smoky frame and a clean reference.")
                                + "</p></div>", padding=False)
                with gr.Column(visible=False) as panel:
                    view = gr.Radio([RESTORED], value=RESTORED, show_label=False, label="View",
                                    container=False, elem_classes="views")
                    slider = gr.ImageSlider(show_label=False, label="Smoky input and result",
                                            format="png", buttons=["download", "fullscreen"],
                                            height=VIEWER_HEIGHT, max_height=VIEWER_HEIGHT,
                                            interactive=False, elem_classes="viewer")
                    with gr.Row(elem_classes="under"):
                        note = gr.HTML(padding=False)
                        info = gr.HTML(padding=False)
                if CASES:
                    gallery = gr.Gallery(
                        [(str(c["smoky"]), f"Case {i}") for i, c in enumerate(CASES, 1)],
                        label="Test cases", show_label=False, columns=len(CASES), height="auto",
                        allow_preview=False, buttons=[], interactive=False, object_fit="cover",
                        elem_classes="cases")

        with gr.Tab("Video"), gr.Row(elem_classes="work"):
            with gr.Column(scale=0, min_width=300, elem_classes="inputs"):
                clip = gr.File(label="CCTV clip", file_types=["video"], height=120,
                               elem_classes=["field", "clip"])
                vref = gr.Image(label="Clean reference (optional)", height=190, buttons=[],
                                sources=["upload"], visible=start_needs_ref,
                                placeholder="Without one, the first frames are used, so the clip "
                                            "should start before the smoke",
                                elem_classes="field")
                vgo = gr.Button("Remove smoke", variant="primary")
                cancel = gr.Button("Cancel", visible=False)
                with gr.Accordion("Settings", open=False):
                    vmax_w = gr.Slider(256, 1280, value=640, step=32, label="Processing width (px)",
                                       info="Wider frames are scaled down. Lower is faster.")
                    max_frames = gr.Number(300, precision=0, minimum=1, label="Frames to process")
                    n_ref = gr.Number(15, precision=0, minimum=1,
                                      label="Frames used to build a reference")
                auto_ref = gr.Image(label="Reference built from the clip", height=190, buttons=[],
                                    interactive=False, visible=False, elem_classes="field")
            with gr.Column(elem_classes="stage"):
                vresult = gr.State()
                vempty = gr.HTML('<div class="empty"><p>Your result will appear here.</p>'
                                 "<p>Add a clip from a fixed camera.</p></div>", padding=False)
                with gr.Column(visible=False) as vpanel:
                    vview = gr.Radio([SIDE_BY_SIDE], value=SIDE_BY_SIDE, show_label=False,
                                     label="View", container=False, visible=False,
                                     elem_classes="views")
                    player = gr.Video(show_label=False, label="Result", interactive=False,
                                      autoplay=True, loop=True, buttons=["download"],
                                      height=VIEWER_HEIGHT, elem_classes="viewer")
                    with gr.Row(elem_classes="under"):
                        vnote = gr.HTML(padding=False)
                        vinfo = gr.HTML(padding=False)

        # Image events
        image_in = [smoky, ref, model, max_w, view]
        image_out = [result, empty, panel, slider, view, note, info]
        go.click(run_image, image_in, image_out, validator=check_image, show_progress_on=slider)
        view.input(switch_view, [result, view], [slider, note], show_progress="hidden")
        gr.on([smoky.input, smoky.clear, ref.input, ref.clear],
              lambda v: show_result(None, v), view, image_out, show_progress="hidden")
        if CASES:
            gallery.select(pick_case, None, [smoky, ref], show_progress="hidden").success(
                run_image, image_in, image_out, show_progress_on=slider)

        # Video events
        video_out = [vresult, player, vview, vnote, vinfo, auto_ref, vgo, cancel]
        preview_out = [clip, vresult, vempty, vpanel, player, vview, vnote, vinfo, auto_ref]
        gr.on([clip.upload, clip.clear], preview_clip, clip, preview_out, show_progress="hidden")
        job = vgo.click(run_video, [clip, vref, model, n_ref, max_frames, vmax_w], video_out,
                        validator=check_video, show_progress="hidden")
        idle = lambda: (gr.update(visible=True), gr.update(visible=False))  # noqa: E731
        job.failure(idle, None, [vgo, cancel])
        cancel.click(None, cancels=[job]).then(
            lambda: (*idle(), facts("Cancelled")), None, [vgo, cancel, vinfo],
            show_progress="hidden")
        vview.input(switch_video, [vresult, vview], [player, vnote], show_progress="hidden")

        # Only show the reference inputs when the chosen model uses one.
        def on_model(spec):
            update = gr.update(visible=get_method(spec).needs_ref)
            return update, update

        model.change(on_model, model, [ref, vref], show_progress="hidden").success(
            rerun_image, [result, *image_in], image_out, show_progress_on=slider)
    return ui


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RefDesmoke demo")
    parser.add_argument("--all-runs", action="store_true", help="list every training run")
    args = parser.parse_args()
    build_ui(args.all_runs).launch(
        server_name="127.0.0.1", theme=make_theme(), footer_links=[],
        css_paths=Path(__file__).with_name("style.css"), allowed_paths=[str(CASES_DIR)])
