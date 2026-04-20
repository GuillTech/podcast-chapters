from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchaudio

TARGET_SR = 16_000

def load_audio(path: str | Path) -> tuple[np.ndarray, int, float]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    waveform, sr = torchaudio.load(str(path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != TARGET_SR:
        waveform = torchaudio.functional.resample(waveform, sr, TARGET_SR)
    audio = waveform.squeeze(0).contiguous()
    if audio.dtype != torch.float32:
        audio = audio.to(torch.float32)
    arr = audio.cpu().numpy()
    duration = float(arr.shape[-1]) / TARGET_SR
    return arr, TARGET_SR, duration