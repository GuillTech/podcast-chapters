"""Command-line entry point:  python cli.py path/to/audio.mp3 -o out/"""
from __future__ import annotations

from pathlib import Path

import typer

from src.podchap import PipelineConfig, run_pipeline

app = typer.Typer(add_completion=False, no_args_is_help=True)

@app.command()
def main(
    audio: Path = typer.Argument(..., exists=True, readable=True),
    out_dir: Path = typer.Option(Path("out"), "-o", "--out-dir"),
    whisper_model: str = typer.Option("large-v3-turbo", "--whisper-model"),
    window_seconds: float = typer.Option(45.0, "--window-sec"),
    min_chapter_seconds: float = typer.Option(120.0, "--min-chapter-sec"),
    alpha: float = typer.Option(0.6, "--alpha"),
    max_chapters: int = typer.Option(0, "--max-chapters",
                                     help="0 = unlimited"),
) -> None:
    cfg = PipelineConfig(
        whisper_model=whisper_model,
        window_seconds=window_seconds,
        min_chapter_seconds=min_chapter_seconds,
        alpha=alpha,
        max_chapters=max_chapters if max_chapters > 0 else None,
    )
    run_pipeline(audio, out_dir, cfg)

if __name__ == "__main__":
    app()