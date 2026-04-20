"""Gradio front-end for podchap."""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr

from src.podchap import PipelineConfig, run_pipeline

OUT_DIR = Path("out")
OUT_DIR.mkdir(exist_ok=True)

def process(
    audio_path: str,
    whisper_model: str,
    window_seconds: float,
    min_chapter_seconds: float,
    alpha: float,
    max_chapters: int,
    progress: gr.Progress = gr.Progress(),
):
    if not audio_path:
        raise gr.Error("Please upload an audio file.")

    progress(0.05, desc="Starting ...")
    cfg = PipelineConfig(
        whisper_model=whisper_model,
        window_seconds=window_seconds,
        min_chapter_seconds=min_chapter_seconds,
        alpha=alpha,
        max_chapters=max_chapters if max_chapters > 0 else None,
    )
    result = run_pipeline(audio_path, OUT_DIR, cfg)

    md = "\n".join(
        f"### {c['index'] + 1}. {c['title']}\n"
        f"**{c['start_timestamp']}** — `t={c['start']:.1f}s`\n\n"
        f"{c['summary']}\n"
        for c in result["chapters"]
    )

    files = list(result["paths"].values())
    return (
        md,
        json.dumps(result["chapters"], indent=2, ensure_ascii=False),
        files,
    )

with gr.Blocks(title="Podcast Chaptering") as demo:
    gr.Markdown(
        "# Podcast Chaptering\n"
        "WhisperX → BGE-small-en-v1.5 → Qwen2.5-3B-Instruct. "
        "Upload a podcast, get timestamped chapter titles + summaries."
    )

    with gr.Row():
        with gr.Column():
            audio = gr.Audio(
                label="Podcast audio",
                type="filepath",
                sources=["upload"],
            )
            whisper_model = gr.Dropdown(
                choices=["large-v3-turbo", "large-v3", "medium", "small"],
                value="large-v3-turbo",
                label="Whisper model",
            )
            window_seconds = gr.Slider(20, 90, 45, step=5,
                                       label="Window size (s)")
            min_chapter_seconds = gr.Slider(60, 600, 120, step=10,
                                            label="Min chapter length (s)")
            alpha = gr.Slider(0.0, 1.5, 0.6, step=0.05,
                              label="Boundary threshold α")
            max_chapters = gr.Number(value=0, precision=0,
                                     label="Max chapters (0 = auto)")
            run_btn = gr.Button("Run", variant="primary")

        with gr.Column():
            md_out = gr.Markdown(label="Chapters")
            json_out = gr.Code(language="json", label="chapters.json")
            file_out = gr.Files(label="Downloads")

    run_btn.click(
        process,
        inputs=[audio, whisper_model, window_seconds,
                min_chapter_seconds, alpha, max_chapters],
        outputs=[md_out, json_out, file_out],
    )

if __name__ == "__main__":
    demo.queue().launch()