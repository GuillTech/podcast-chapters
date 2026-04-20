from __future__ import annotations

from dataclasses import dataclass

import nltk

from .transcribe import Segment

@dataclass
class Window:
    start: float
    end: float
    text: str

def _ensure_punkt() -> None:
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)

def build_windows(
    segments: list[Segment],
    *,
    target_seconds: float = 45.0,
    min_seconds: float = 20.0,
) -> list[Window]:
    _ensure_punkt()

    if not segments:
        return []

    # First, flatten to sentences with timestamps using word timings when present.
    sentences: list[Window] = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        pieces = nltk.sent_tokenize(text)
        if len(pieces) <= 1 or not seg.words:
            sentences.append(Window(seg.start, seg.end, text))
            continue

        # Distribute word timings across sentences by character offset.
        char_cursor = 0
        word_idx = 0
        words = seg.words
        for piece in pieces:
            start_char = text.find(piece, char_cursor)
            end_char = start_char + len(piece)
            char_cursor = end_char

            s_start = None
            s_end = None
            # Walk the word list greedily.
            while word_idx < len(words):
                w = words[word_idx]
                w_start = float(w.get("start", seg.start))
                w_end = float(w.get("end", seg.end))
                if s_start is None:
                    s_start = w_start
                s_end = w_end
                word_idx += 1
                # Stop once we've consumed roughly the chars in this sentence.
                if word_idx >= len(words):
                    break
                consumed = sum(
                    len(x.get("word", "")) + 1 for x in words[: word_idx]
                )
                if consumed >= end_char - (start_char if start_char > 0 else 0):
                    break
            sentences.append(
                Window(
                    start=s_start if s_start is not None else seg.start,
                    end=s_end if s_end is not None else seg.end,
                    text=piece.strip(),
                )
            )

    # Greedy pack sentences into windows near target_seconds.
    windows: list[Window] = []
    cur_text: list[str] = []
    cur_start: float | None = None
    cur_end: float = 0.0
    for s in sentences:
        if cur_start is None:
            cur_start = s.start
        cur_text.append(s.text)
        cur_end = s.end
        if cur_end - cur_start >= target_seconds:
            windows.append(Window(cur_start, cur_end, " ".join(cur_text)))
            cur_text, cur_start = [], None

    if cur_text and cur_start is not None:
        if windows and (cur_end - cur_start) < min_seconds:
            # Append tail to previous window.
            prev = windows[-1]
            windows[-1] = Window(
                prev.start, cur_end, prev.text + " " + " ".join(cur_text)
            )
        else:
            windows.append(Window(cur_start, cur_end, " ".join(cur_text)))
    return windows