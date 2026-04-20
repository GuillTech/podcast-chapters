"""TextTiling-style topic-shift detection on window embeddings."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .windowing import Window

@dataclass
class Chapter:
    start: float
    end: float
    window_range: tuple[int, int]  # [start_idx, end_idx) over windows
    text: str

def _block_similarity(emb: np.ndarray, i: int, k: int) -> float:
    """Cosine similarity between left block (..i] and right block (i..) of size k."""
    n = emb.shape[0]
    left = emb[max(0, i - k + 1): i + 1].mean(axis=0)
    right = emb[i + 1: min(n, i + 1 + k)].mean(axis=0)
    left /= np.linalg.norm(left) + 1e-9
    right /= np.linalg.norm(right) + 1e-9
    return float(np.dot(left, right))

def _depth_scores(sims: np.ndarray) -> np.ndarray:
    """Classic TextTiling depth score: how much each gap dips vs its neighbours."""
    n = len(sims)
    depths = np.zeros(n, dtype=np.float32)
    for i in range(n):
        left_peak = sims[i]
        j = i - 1
        while j >= 0 and sims[j] >= left_peak:
            left_peak = sims[j]
            j -= 1
        right_peak = sims[i]
        j = i + 1
        while j < n and sims[j] >= right_peak:
            right_peak = sims[j]
            j += 1
        depths[i] = (left_peak - sims[i]) + (right_peak - sims[i])
    return depths

def detect_chapters(
    windows: list[Window],
    embeddings: np.ndarray,
    *,
    block_k: int = 3,
    alpha: float = 0.6,
    min_chapter_seconds: float = 120.0,
    max_chapters: int | None = None,
) -> list[Chapter]:
    """Return chapters given windows + their embeddings."""
    n = len(windows)
    if n == 0:
        return []
    if n <= 2:
        w0, wN = windows[0], windows[-1]
        text = " ".join(w.text for w in windows)
        return [Chapter(w0.start, wN.end, (0, n), text)]

    # Gap similarities between consecutive block means.
    sims = np.array(
        [_block_similarity(embeddings, i, block_k) for i in range(n - 1)],
        dtype=np.float32,
    )
    depths = _depth_scores(sims)

    threshold = depths.mean() + alpha * depths.std()
    candidates = [i for i, d in enumerate(depths) if d > threshold]

    # Enforce min chapter length by greedy filtering.
    boundaries: list[int] = []
    last_t = windows[0].start
    for idx in candidates:
        b_time = windows[idx].end
        if b_time - last_t >= min_chapter_seconds:
            boundaries.append(idx + 1)  # boundary lies AFTER window `idx`
            last_t = b_time

    # Optionally trim to top-N deepest boundaries.
    if max_chapters is not None and len(boundaries) + 1 > max_chapters:
        ranked = sorted(
            boundaries, key=lambda b: depths[b - 1], reverse=True
        )[: max_chapters - 1]
        boundaries = sorted(ranked)

    # Materialise chapters from boundary indices.
    edges = [0] + boundaries + [n]
    chapters: list[Chapter] = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg_windows = windows[a:b]
        chapters.append(
            Chapter(
                start=seg_windows[0].start,
                end=seg_windows[-1].end,
                window_range=(a, b),
                text=" ".join(w.text for w in seg_windows).strip(),
            )
        )
    return chapters