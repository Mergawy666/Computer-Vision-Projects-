"""Gradio web app: upload an image and watch each ISP stage update live."""

import argparse

import gradio as gr

from . import config
from .io import KINDS, load_any, load_real_example, read_rgb, simulate_frame
from .metrics import match_size, psnr, ssim
from .pipeline import STAGES, ISPParams, RawFrame, auto_gains, run_isp
from .scenes import SCENES

SAMPLES = {
    "Landscape (simulated)": "landscape",
    "Color chart (simulated)": "color_chart",
    "Fine detail (simulated)": "fine_detail",
}
REAL_SAMPLE = "Aurora from the ISS (real camera RAW)"

STAGE_HELP = {
    STAGES[0]: "What the sensor records: one colour per pixel, linear brightness, plus a "
    "constant offset. It looks dark and green because half of the pixels are green.",
    STAGES[1]: "The sensor's dark offset is removed, so black is really zero.",
    STAGES[2]: "The two missing colours at each pixel are estimated from its neighbours.",
    STAGES[3]: "Red, green and blue are scaled so that gray objects look gray.",
    STAGES[4]: "Linear values are brightened to suit human vision and displays.",
}


def load_frame(sample: str, path: str | None, kind: str, pattern: str) -> RawFrame:
    """An uploaded file takes priority over the selected sample."""
    if path:
        return load_any(path, kind, pattern)
    if sample == REAL_SAMPLE:
        return load_real_example()
    frame = simulate_frame(SCENES[SAMPLES[sample]](), pattern)
    frame.reference_label = "Original image (before simulation)"
    return frame


def _clamp(value: float, limits: tuple[float, float, float]) -> float:
    return min(max(value, limits[0]), limits[1])


def _slider_gains(gains) -> list[float]:
    return [round(_clamp(g, config.GAIN_RANGE), 2) for g in gains]


def on_load(sample, path, kind, pattern):
    """Load an input and set the sliders to sensible starting values."""
    try:
        frame = load_frame(sample, path, kind, pattern)
    except (ValueError, OSError) as error:
        raise gr.Error(str(error)) from error
    black = round(_clamp(frame.black_level, config.BLACK_LEVEL_RANGE))
    gains = _slider_gains(auto_gains(frame, black))
    return frame, black, *gains, config.DEFAULT_GAMMA, frame.note


def on_render(frame, stage, black, red, green, blue, gamma, method, jpeg_path):
    """Run the ISP once and refresh every picture on the page."""
    if frame is None:
        return None, "", None, None, None, None, ""
    params = ISPParams(black, (red, green, blue), gamma, method)
    result = run_isp(frame, params)
    selected = result.images[stage]
    means = " / ".join(f"{m:.0f}" for m in selected.mean(axis=(0, 1)))
    caption = f"{STAGE_HELP[stage]}  \nMean R / G / B shown: **{means}** (of 255)"
    gallery = [(image, name) for name, image in result.images.items()]

    reference, label = frame.reference, frame.reference_label
    if jpeg_path:
        try:
            reference, label = read_rgb(jpeg_path), "Uploaded camera JPEG"
        except (ValueError, OSError) as error:
            raise gr.Error(str(error)) from error
    final = result.final
    if reference is None:
        note = "No reference available for this input. Upload the camera's JPEG above."
        return selected, caption, gallery, final, None, None, note

    note = f"**Reference:** {label}"
    ref_ratio = reference.shape[1] / reference.shape[0]
    if abs(ref_ratio / (final.shape[1] / final.shape[0]) - 1) > 0.02:
        note += "  \nThe two images have different proportions, so they will not line up."
    reference = match_size(reference, final.shape)
    note += (
        f"  \n**PSNR** {psnr(final, reference):.1f} dB, **SSIM** {ssim(final, reference):.3f} "
        "(higher means closer to the reference, not better looking)"
    )
    return selected, caption, gallery, final, reference, (final, reference), note


def on_gray_world(frame, black, method):
    return _slider_gains(auto_gains(frame, black, method))


def on_as_shot(frame):
    if frame.as_shot_gains is None:
        gr.Warning("This file does not record the camera's white balance.")
        return [gr.skip()] * 3
    return _slider_gains(frame.as_shot_gains)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Build Your Own ISP") as demo:
        gr.Markdown(
            "# Build Your Own ISP\n"
            "Upload a camera RAW file, a Bayer mosaic or any ordinary image, then move the "
            "sliders to see what each stage of a camera's image pipeline does."
        )
        frame = gr.State()
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                sample = gr.Dropdown(
                    [*SAMPLES, REAL_SAMPLE], value=next(iter(SAMPLES)), label="Sample image"
                )
                upload = gr.File(
                    label="Or upload your own",
                    file_types=[*config.IMAGE_EXTENSIONS, *config.RAW_EXTENSIONS],
                    height=130,
                )
                info = gr.Markdown()
                black = gr.Slider(
                    *config.BLACK_LEVEL_RANGE[:2],
                    step=config.BLACK_LEVEL_RANGE[2],
                    value=config.DEFAULT_BLACK_LEVEL,
                    label="Black Level (12-bit DN)",
                )
                low, high, step = config.GAIN_RANGE
                red, green, blue = (
                    gr.Slider(low, high, value=1.0, step=step, label=f"{name} gain")
                    for name in ("Red", "Green", "Blue")
                )
                with gr.Row():
                    gray_world = gr.Button("Gray-World auto", variant="primary", size="sm")
                    as_shot = gr.Button("As-shot WB", size="sm")
                    neutral = gr.Button("Reset gains", size="sm")
                gamma = gr.Slider(
                    *config.GAMMA_RANGE[:2],
                    step=config.GAMMA_RANGE[2],
                    value=config.DEFAULT_GAMMA,
                    label="Gamma",
                )
                with gr.Accordion("Advanced", open=False):
                    method = gr.Radio(
                        list(config.DEMOSAIC_METHODS),
                        value=config.DEFAULT_DEMOSAIC,
                        label="Demosaic method",
                    )
                    kind = gr.Radio(
                        list(KINDS),
                        value="auto",
                        label="Treat upload as",
                        info="Auto treats 16-bit grayscale files as Bayer mosaics.",
                    )
                    pattern = gr.Radio(
                        list(config.BAYER_PATTERNS),
                        value=config.DEFAULT_PATTERN,
                        label="Bayer pattern",
                        info="Ignored when the file records its own pattern.",
                    )
            with gr.Column(scale=3, min_width=480):
                with gr.Tab("Pipeline"):
                    stage = gr.Radio(list(STAGES), value=STAGES[-1], label="Pipeline stage")
                    view = gr.Image(label="Selected stage", format="png", interactive=False)
                    caption = gr.Markdown()
                    gallery = gr.Gallery(
                        label="All stages", columns=5, height=230, interactive=False
                    )
                with gr.Tab("Compare with camera JPEG"):
                    jpeg = gr.File(
                        label="Camera JPEG of the same shot (optional)",
                        file_types=[*config.IMAGE_EXTENSIONS],
                        height=110,
                    )
                    scores = gr.Markdown()
                    with gr.Row():
                        ours = gr.Image(label="Custom ISP output", interactive=False)
                        theirs = gr.Image(label="Reference", interactive=False)
                    wipe = gr.ImageSlider(
                        label="Drag to wipe: custom ISP (left) / reference (right)",
                        interactive=False,
                    )

        gains = [red, green, blue]
        render = dict(
            fn=on_render,
            inputs=[frame, stage, black, *gains, gamma, method, jpeg],
            outputs=[view, caption, gallery, ours, theirs, wipe, scores],
            show_progress="hidden",
        )
        # "always_last" drops outdated requests while a slider is being dragged.
        controls = [stage, black, *gains, gamma, method, jpeg]
        gr.on([c.change for c in controls], **render, trigger_mode="always_last")

        load = dict(
            fn=on_load,
            inputs=[sample, upload, kind, pattern],
            outputs=[frame, black, *gains, gamma, info],
        )
        # Choosing a sample removes uploads; a new upload removes the old JPEG.
        sample.input(lambda: (None, None), outputs=[upload, jpeg]).then(**load).then(**render)
        upload.upload(lambda: None, outputs=jpeg).then(**load).then(**render)
        upload.clear(lambda: None, outputs=jpeg).then(**load).then(**render)
        gr.on([kind.input, pattern.input, demo.load], **load).then(**render)

        gray_world.click(on_gray_world, [frame, black, method], gains)
        as_shot.click(on_as_shot, frame, gains)
        neutral.click(lambda: (1.0, 1.0, 1.0), outputs=gains)
    return demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="minisp", description="Launch the ISP web app.")
    parser.add_argument("--share", action="store_true", help="create a public link (Colab)")
    parser.add_argument("--host", default=None, help="address to bind, e.g. 0.0.0.0")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)
    build_app().launch(share=args.share, server_name=args.host, server_port=args.port)
