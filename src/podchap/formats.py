"""Output writers: JSON, Markdown, YouTube chapters, SRT."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .segment import Chapter
from .summarize import ChapterLabel
from .transcribe import Segment

@dataclass
class ChapterOut:
    index: int
    start: float
    end: float
    start_timestamp: str
    title: str
    summary: str

def fmt_hms(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"

def fmt_srt_ts(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def build_chapter_outs(
    chapters: list[Chapter], labels: list[ChapterLabel]
) -> list[ChapterOut]:
    return [
        ChapterOut(
            index=i,
            start=ch.start,
            end=ch.end,
            start_timestamp=fmt_hms(ch.start),
            title=lbl.title,
            summary=lbl.summary,
        )
        for i, (ch, lbl) in enumerate(zip(chapters, labels))
    ]

def write_json(path: Path, outs: list[ChapterOut]) -> None:
    path.write_text(
        json.dumps([asdict(o) for o in outs], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

def write_markdown(path: Path, outs: list[ChapterOut], source: str) -> None:
    lines = [f"# Chapters for `{source}`", ""]
    for o in outs:
        lines.append(f"## {o.index + 1}. {o.title}")
        lines.append(f"**{o.start_timestamp}** — {fmt_hms(o.end)}")
        lines.append("")
        lines.append(o.summary)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")

def write_youtube(path: Path, outs: list[ChapterOut]) -> None:
    # YouTube requires the first chapter to start at 00:00.
    lines = []
    for i, o in enumerate(outs):
        ts = "00:00" if i == 0 else o.start_timestamp
        lines.append(f"{ts} {o.title}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def write_srt(path: Path, segments: list[Segment]) -> None:
    blocks = []
    for i, seg in enumerate(segments, 1):
        blocks.append(
            f"{i}\n"
            f"{fmt_srt_ts(seg.start)} --> {fmt_srt_ts(seg.end)}\n"
            f"{seg.text}\n"
        )
    path.write_text("\n".join(blocks), encoding="utf-8")