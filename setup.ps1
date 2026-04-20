# Run from PowerShell in the project root.
# Requires: Python 3.12, NVIDIA driver >= 551, FFmpeg on PATH.

$ErrorActionPreference = "Stop"

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python not found on PATH."
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warning "ffmpeg not found. Install with: winget install Gyan.FFmpeg"
}

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip wheel
pip install -r requirements.txt
winget install Gyan.FFmpeg
pip install `
    torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 `
    --index-url https://download.pytorch.org/whl/cu121

# 4) One-off NLTK data needed for sentence tokenisation.
python -c "import nltk; nltk.download('punkt_tab', quiet=True)"

Write-Host "`nSetup complete. Activate with: .\.venv\Scripts\Activate.ps1" `
    -ForegroundColor Green