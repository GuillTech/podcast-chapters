"""WhisperX wrapper: ASR + forced word-level alignment."""
from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import whisperx

_orig_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[dict[str, Any]] = field(default_factory=list)

def transcribe(
    audio: np.ndarray,
    *,
    model_name: str = "large-v3-turbo",
    device: str = "cuda",
    compute_type: str = "float16",
    batch_size: int = 8,
    language: str = "en",
) -> list[Segment]:
    """Transcribe with WhisperX and return sentence-ish segments w/ word timings."""
    # 1) ASR (VAD-chunked) via faster-whisper backend.
    asr = whisperx.load_model(
        model_name,
        device=device,
        compute_type=compute_type,
        language=language,
        asr_options={"hotwords": None},
    )
    result = asr.transcribe(audio, batch_size=batch_size, language=language)

    del asr
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    align_model, align_meta = whisperx.load_align_model(
        language_code=language, device=device
    )
    aligned = whisperx.align(
        result["segments"],
        align_model,
        align_meta,
        audio,
        device,
        return_char_alignments=False,
    )

    del align_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    out: list[Segment] = []
    for seg in aligned["segments"]:
        out.append(
            Segment(
                start=float(seg["start"]),
                end=float(seg["end"]),
                text=seg["text"].strip(),
                words=seg.get("words", []),
            )
        )
    return out