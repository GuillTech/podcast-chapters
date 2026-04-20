"""End-to-end orchestrator with sequential GPU loading for 6 GB cards."""
from __future__ import annotations

import gc
from dataclasses import dataclass, field
from pathlib import Path

import torch
from rich.console import Console

from .audio import load_audio
from .embed import Embedder
from .formats import (
    build_chapter_outs,
    write_json,
    write_markdown,
    write_srt,
    write_youtube,
)
from .segment import detect_chapters
from .summarize import Summarizer
from .transcribe import transcribe
from .windowing import build_windows

@dataclass
class PipelineConfig:
    whisper_model: str = "large-v3-turbo"
    whisper_compute: str = "float16"
    whisper_batch: int = 8
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_device: str = "cpu"
    qwen_model: str = "Qwen/Qwen2.5-3B-Instruct"
    qwen_4bit: bool = True
    window_seconds: float = 45.0
    block_k: int = 3
    alpha: float = 0.6
    min_chapter_seconds: float = 120.0
    max_chapters: int | None = None
    outputs: list[str] = field(
        default_factory=lambda: ["json", "md", "youtube", "srt"]
    )

console = Console()

def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def run_pipeline(
    audio_path: str | Path,
    out_dir: str | Path,
    config: PipelineConfig | None = None,
) -> dict:
    cfg = config or PipelineConfig()
    audio_path = Path(audio_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = audio_path.stem

    device = "cuda" if torch.cuda.is_available() else "cpu"
    console.rule(f"[bold cyan]podchap: {audio_path.name}")
    console.log(f"Device: {device}")

    # ---- 1. Decode ----
    console.log("Decoding audio ...")
    audio, sr, duration = load_audio(audio_path)
    console.log(f"Loaded {duration:.1f}s of audio @ {sr} Hz")

    # ---- 2. Transcribe (WhisperX) ----
    console.log(f"Transcribing with WhisperX ({cfg.whisper_model}) ...")
    segments = transcribe(
        audio,
        model_name=cfg.whisper_model,
        device=device,
        compute_type=cfg.whisper_compute if device == "cuda" else "int8",
        batch_size=cfg.whisper_batch,
        language="en",
    )
    console.log(f"ASR produced {len(segments)} segments")
    _free_cuda()

    # ---- 3. Window + embed ----
    windows = build_windows(segments, target_seconds=cfg.window_seconds)
    console.log(f"Built {len(windows)} windows")

    console.log(f"Embedding with {cfg.embed_model} on {cfg.embed_device} ...")
    embedder = Embedder(cfg.embed_model, device=cfg.embed_device)
    emb = embedder.embed_windows(windows)
    del embedder
    _free_cuda()

    # ---- 4. Topic-shift detection ----
    chapters = detect_chapters(
        windows,
        emb,
        block_k=cfg.block_k,
        alpha=cfg.alpha,
        min_chapter_seconds=cfg.min_chapter_seconds,
        max_chapters=cfg.max_chapters,
    )
    console.log(f"Detected {len(chapters)} chapters")

    # ---- 5. Title + summary (Qwen2.5-3B-Instruct) ----
    console.log("Loading Qwen2.5-3B-Instruct (4-bit) ...")
    summarizer = Summarizer(
        model_name=cfg.qwen_model, device=device, four_bit=cfg.qwen_4bit
    )
    labels = []
    for i, ch in enumerate(chapters, 1):
        console.log(f"  Labeling chapter {i}/{len(chapters)} ...")
        labels.append(summarizer.label(ch))
    summarizer.close()
    _free_cuda()

    # ---- 6. Write outputs ----
    outs = build_chapter_outs(chapters, labels)

    paths: dict[str, Path] = {}
    if "json" in cfg.outputs:
        p = out_dir / f"{stem}.chapters.json"
        write_json(p, outs)
        paths["json"] = p
    if "md" in cfg.outputs:
        p = out_dir / f"{stem}.chapters.md"
        write_markdown(p, outs, source=audio_path.name)
        paths["md"] = p
    if "youtube" in cfg.outputs:
        p = out_dir / f"{stem}.youtube.txt"
        write_youtube(p, outs)
        paths["youtube"] = p
    if "srt" in cfg.outputs:
        p = out_dir / f"{stem}.transcript.srt"
        write_srt(p, segments)
        paths["srt"] = p

    console.rule("[bold green]Done")
    for k, v in paths.items():
        console.log(f"{k}: {v}")

    return {
        "duration_sec": duration,
        "num_segments": len(segments),
        "num_windows": len(windows),
        "chapters": [o.__dict__ for o in outs],
        "paths": {k: str(v) for k, v in paths.items()},
    }