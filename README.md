# podchap — Automatic Podcast Chaptering with Neural Networks

> CSCI 4052U — Machine Learning II — Final Project

**podchap** is an end-to-end AI application that automatically converts long-form podcast audio into timestamped chapter titles with summaries. It chains three pretrained neural network models — speech recognition, sentence embeddings, and a large language model — through a classical topic-segmentation algorithm to produce ready-to-use chapter metadata in multiple formats.

![Gradio UI example](image.png)

---

## Table of Contents

1. [Problem Description](#problem-description)
2. [Neural Network Components](#neural-network-components)
3. [End-to-End Application Pipeline](#end-to-end-application-pipeline)
4. [Setup Instructions](#setup-instructions)
5. [Running the Application](#running-the-application)
6. [Output Formats](#output-formats)
7. [VRAM Budget](#vram-budget)
8. [Project Structure](#project-structure)
9. [Citations](#citations)

---

## Problem Description

Podcasts are long, unstructured audio conversations that are difficult to navigate. Listeners have no table of contents, and creators must manually listen through their own episodes to write chapter titles and descriptions — a tedious, time-consuming process.

### Why Traditional Approaches Fail

- **Speech-to-text** at scale requires robust handling of overlapping speakers, filler words, and varying audio quality. Rule-based or classical HMM-based ASR systems perform poorly on conversational speech.
- **Topic segmentation** in free-form dialogue has no clear structural markers (headings, paragraphs). Keyword-based approaches (TF-IDF) miss semantic shifts when vocabulary stays similar across topics.
- **Title and summary generation** requires natural language understanding and generation — tasks where template-based methods produce generic, uninformative outputs.

### The Neural Network Solution

Each of these sub-problems is addressed by a dedicated pretrained neural network:

| Sub-Problem | Traditional Limitation | Neural Solution |
|---|---|---|
| Speech Recognition | HMM/GMM models fail on noisy, conversational audio | Whisper (Transformer encoder-decoder) trained on 680K hours of web audio |
| Semantic Similarity | TF-IDF/BoW miss meaning-level topic shifts | BGE sentence embeddings (BERT-based) encode meaning into dense vectors |
| Title & Summary Generation | Templates produce generic output | Qwen2.5-3B-Instruct (causal Transformer LLM) generates context-aware text |

---

## Neural Network Components

### 1. WhisperX — Automatic Speech Recognition

- **Architecture:** Whisper is an encoder-decoder Transformer. The encoder processes log-Mel spectrogram features (80 channels, 30 s windows) through self-attention layers. The decoder autoregressively generates text tokens conditioned on the encoder output. WhisperX extends Whisper with Voice Activity Detection (VAD) chunking and forced phoneme alignment for word-level timestamps.
- **Model variant:** `large-v3-turbo` — 809M parameters, executed via the CTranslate2 inference engine in float16.
- **Pretrained weights:** Trained by OpenAI on 680,000 hours of weakly supervised web audio covering 99 languages (Radford et al., 2022). Weights are downloaded from Hugging Face on first run.
- **Fine-tuning:** None. The pretrained model is used as-is.
- **Tensor encoding (input):** Raw audio is decoded via `torchaudio` and resampled to mono 16 kHz `float32`. The Whisper frontend converts this to log-Mel spectrograms of shape `(80, T)` where `T = samples / hop_length`.
- **Tensor encoding (output):** Token IDs decoded to text segments, each with `start` and `end` timestamps in seconds, plus word-level alignment data.

### 2. BAAI/bge-small-en-v1.5 — Sentence Embeddings

- **Architecture:** A 6-layer BERT (Bidirectional Encoder Representations from Transformers) model fine-tuned for sentence similarity via contrastive learning. Produces 384-dimensional dense vectors.
- **Model variant:** `BAAI/bge-small-en-v1.5` — 33M parameters, executed on CPU to free GPU memory for other models.
- **Pretrained weights:** Trained by BAAI on large-scale English text corpora using the C-Pack training methodology, including retrieval, semantic similarity, and classification tasks (Xiao et al., 2024). Weights from Hugging Face.
- **Fine-tuning:** None. The pretrained model is used as-is.
- **Tensor encoding (input):** Tokenized text windows (subword token IDs) of shape `(batch, seq_len)`.
- **Tensor encoding (output):** L2-normalized embedding vectors of shape `(num_windows, 384)`, suitable for cosine similarity via dot product.

### 3. Qwen2.5-3B-Instruct — Title and Summary Generation

- **Architecture:** A causal (decoder-only) Transformer language model with 3 billion parameters, featuring Grouped-Query Attention (GQA), RoPE positional encoding, and SwiGLU activations. Instruction-tuned via supervised fine-tuning (SFT) and reinforcement learning from human feedback (RLHF).
- **Model variant:** `Qwen/Qwen2.5-3B-Instruct` — loaded in 4-bit NF4 (Normal Float 4-bit) quantization with double quantization via `bitsandbytes`, reducing memory footprint to ~2.8 GB.
- **Pretrained weights:** Pre-trained by the Qwen Team on 18 trillion tokens of multilingual web text, code, and books. Instruction-tuned on curated dialogue and instruction-following datasets (Qwen Team, 2024). Weights from Hugging Face.
- **Fine-tuning:** None. The pretrained model is used as-is with prompt engineering.
- **Tensor encoding (input):** Chat-template-formatted text is tokenized into `input_ids` of shape `(1, seq_len)`. Long chapter transcripts are truncated to 3,072 tokens using a 70% head / 30% tail strategy to preserve both context and conclusion.
- **Tensor encoding (output):** Greedy-decoded token IDs (up to 220 new tokens) are detokenized to a JSON string containing `title` and `summary` fields.

### 4. TextTiling on Neural Embeddings — Topic Segmentation

- **Algorithm:** TextTiling (Hearst, 1997) — a classical unsupervised algorithm that detects topic boundaries by measuring coherence drops between adjacent text blocks. In our implementation, coherence is measured via **cosine similarity** on the BGE embedding vectors rather than term frequency.
- **Boundary detection:** For each gap between windows, a depth score is computed as the difference between the local similarity and the mean of its two nearest peaks. Boundaries are placed where depth exceeds `μ + α·σ` (configurable `α`, default 0.6), subject to a minimum chapter duration (default 120 s).
- **No training required.** This component is purely algorithmic and operates on the embeddings produced by the BGE model.

---

## End-to-End Application Pipeline

```
┌──────────────────────────────────────────────────────────────────┐
│                     Podcast Audio File (.mp3)                    │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
              ┌──────────────────────────────┐
              │  1. Audio Decode (torchaudio) │
              │  Resample → mono 16 kHz f32  │
              └──────────────┬───────────────┘
                             │  NumPy float32 array
                             ▼
              ┌──────────────────────────────┐
              │  2. Transcribe (WhisperX)    │
              │  ASR + word-level alignment  │  ← GPU (~2.5 GB), then freed
              └──────────────┬───────────────┘
                             │  List[Segment(start, end, text, words)]
                             ▼
              ┌──────────────────────────────┐
              │  3. Windowing (NLTK Punkt)   │
              │  Sentence-split + ~45 s pack │
              └──────────────┬───────────────┘
                             │  List[Window(start, end, text)]
                             ▼
              ┌──────────────────────────────┐
              │  4. Embed (BGE-small, CPU)   │
              │  384-dim normalized vectors  │
              └──────────────┬───────────────┘
                             │  Tensor (N, 384) float32
                             ▼
              ┌──────────────────────────────┐
              │  5. Segment (TextTiling)     │
              │  Cosine similarity + depth   │
              │  scoring → chapter boundaries│
              └──────────────┬───────────────┘
                             │  List[Chapter(start, end, text)]
                             ▼
              ┌──────────────────────────────┐
              │  6. Label (Qwen2.5-3B, GPU)  │
              │  4-bit NF4 quantized         │  ← GPU (~2.8 GB), then freed
              │  → JSON {title, summary}     │
              └──────────────┬───────────────┘
                             │  List[ChapterOut(title, summary, start, end)]
                             ▼
              ┌──────────────────────────────┐
              │  7. Write Output Files       │
              │  JSON / Markdown / YouTube / │
              │  SRT transcript              │
              └──────────────────────────────┘
```

### Data Flow and Tensor Encoding

| Stage | Input Tensor | Output Tensor |
|---|---|---|
| Decode | Raw bytes (MP3/WAV) | `float32` array at 16 kHz mono |
| Transcribe | `float32` audio → log-Mel spectrogram `(80, T)` | Text segments with timestamps |
| Window | Text segments (strings) | ~45 s text windows (strings) |
| Embed | Tokenized text `(batch, seq_len)` | Normalized embeddings `(N, 384)` |
| Segment | Embedding matrix `(N, 384)` | Similarity scores `(N-1,)`, chapter boundaries |
| Label | Token IDs `(1, seq_len)` | Decoded JSON string `{title, summary}` |

### Application-to-Model Interface

The pipeline orchestrator (`pipeline.py`) loads each model **sequentially** to fit within a 6 GB VRAM budget. After each neural network stage completes, the model is deleted and `torch.cuda.empty_cache()` is called to reclaim GPU memory before the next model is loaded. The BGE embedder runs on CPU by default to avoid contention with GPU-resident models.

---

## Setup Instructions

### System Requirements

| Requirement | Minimum |
|---|---|
| OS | Windows 10/11 |
| Python | 3.12 |
| GPU | NVIDIA GPU with ≥ 6 GB VRAM |
| CUDA Driver | ≥ 551 |
| FFmpeg | On `PATH` (`winget install Gyan.FFmpeg`) |

### Installation

```powershell
git clone https://github.com/<your-username>/podcast-chapters.git
cd podcast-chapters
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\Activate.ps1
pip install -e .
```

The `setup.ps1` script creates a Python 3.12 virtual environment, installs PyTorch with CUDA 12.1 support, installs all dependencies from `requirements.txt`, and downloads the NLTK Punkt tokenizer.

---

## Running the Application

### Option 1: Command-Line Interface

```powershell
python cli.py path\to\episode.mp3 -o out\
```

**CLI Options:**

| Flag | Default | Description |
|---|---|---|
| `-o`, `--out-dir` | `out` | Output directory |
| `--whisper-model` | `large-v3-turbo` | Whisper model size |
| `--window-sec` | `45.0` | Window duration in seconds |
| `--min-chapter-sec` | `120.0` | Minimum chapter length in seconds |
| `--alpha` | `0.6` | Boundary detection threshold |
| `--max-chapters` | `0` (auto) | Maximum number of chapters |

### Option 2: Gradio Web UI

```powershell
python app.py
```

Opens a local web interface at `http://localhost:7860` with interactive controls for all pipeline parameters, a live chapter preview, and downloadable output files.

![Gradio UI example](image.png)

### Option 3: Jupyter Notebook

Open `run_podchap.ipynb` and run all cells. The Gradio UI launches inline within the notebook.

---

## Output Formats

For an input file `episode.mp3`, the pipeline produces:

| File | Format | Use Case |
|---|---|---|
| `episode.chapters.json` | JSON | Programmatic access, downstream tools |
| `episode.chapters.md` | Markdown | Documentation, show notes |
| `episode.youtube.txt` | YouTube chapter format | Paste into YouTube video description |
| `episode.transcript.srt` | SRT subtitle | Full transcript with timestamps |

---

## VRAM Budget

Models are loaded sequentially — only one neural network is in GPU memory at a time:

| Stage | Device | Peak VRAM |
|---|---|---|
| WhisperX `large-v3-turbo` (fp16) | GPU | ~2.5 GB |
| BGE-small-en-v1.5 | CPU | 0 GB |
| Qwen2.5-3B-Instruct (4-bit NF4) | GPU | ~2.8 GB |
| **Total peak** | | **~2.8 GB** |

Tested on an NVIDIA RTX 3050 Laptop GPU with 6 GB VRAM.

---

## Project Structure

```
podcast-chapters/
├── app.py                  # Gradio web UI
├── cli.py                  # Typer CLI entry point
├── setup.ps1               # Automated environment setup
├── requirements.txt        # Python dependencies
├── pyproject.toml          # Package metadata
├── run_podchap.ipynb       # Jupyter notebook runner
├── src/podchap/
│   ├── __init__.py
│   ├── audio.py            # Audio loading and resampling (torchaudio)
│   ├── transcribe.py       # WhisperX speech recognition
│   ├── windowing.py        # Sentence-aligned window packing
│   ├── embed.py            # BGE sentence embedding
│   ├── segment.py          # TextTiling topic segmentation
│   ├── summarize.py        # Qwen2.5 title/summary generation
│   ├── formats.py          # Output format writers (JSON, MD, YouTube, SRT)
│   └── pipeline.py         # End-to-end pipeline orchestrator
```

---

## Citations

1. Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision.* arXiv:2212.04356.
2. Bain, M., Huh, J., Han, T., & Zisserman, A. (2023). *WhisperX: Time-Accurate Speech Transcription of Long-Form Audio.* Proc. Interspeech 2023.
3. Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2024). *C-Pack: Packed Resources For General Chinese Embeddings.* Proc. SIGIR 2024.
4. Qwen Team. (2024). *Qwen2.5 Technical Report.* arXiv:2412.15115.
5. Hearst, M. A. (1997). *TextTiling: Segmenting Text into Multi-Paragraph Subtopic Passages.* Computational Linguistics, 23(1), 33–64.
# podchap — Podcast Chaptering

End-to-end pipeline that converts long podcast audio into timestamped
chapter titles with summaries.
![example](image.png)

**Models**

| Stage | Model | Why |
|---|---|---|
| Decode | torchcodec | FFmpeg-backed, tensor-native, avoids librosa/soundfile conflicts |
| ASR + word alignment | WhisperX (`large-v3-turbo`) | VAD-chunked + forced phoneme alignment |
| Passage embeddings | BAAI/bge-small-en-v1.5 | 384-dim, top-tier retrieval quality, runs on CPU |
| Topic segmentation | TextTiling on BGE embeddings | Unsupervised, no training required |
| Title + summary | Qwen2.5-3B-Instruct (4-bit NF4) | Fits in ~2.5 GB VRAM, great instruction following |

## Requirements

- Windows 10/11
- Python **3.12**
- NVIDIA GPU with ≥ 6 GB VRAM (tested on RTX 3050 Laptop 6 GB)
- FFmpeg on `PATH` (`winget install Gyan.FFmpeg`)

## Setup

```powershell
git clone <your-repo>
cd podcast-chapters
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\Activate.ps1
pip install -e .
```

## Run — CLI

```powershell
python cli.py path\to\episode.mp3 -o out\
```

Outputs in`out\`:

-`<name>.chapters.json`
-`<name>.chapters.md`
-`<name>.youtube.txt` (paste into YouTube description)
-`<name>.transcript.srt`

## Run — Gradio UI

```powershell
python app.py
```

Then open the URL printed in the console.

## How it works

1. **Decode** —`torchcodec.AudioDecoder` resamples to mono 16 kHz float32.
2. **Transcribe** — WhisperX runs`faster-whisper` (CTranslate2) with
`large-v3-turbo`, then forced-aligns words to phonemes for
   precise timestamps.
3. **Window** — ASR segments are re-grouped into ~45 s
   sentence-aligned windows (never mid-sentence) using NLTK Punkt.
4. **Embed** — each window is embedded with`bge-small-en-v1.5`
   (normalised, on CPU so it doesn’t fight the GPU).
5. **Segment** — cosine similarity is computed between left/right
   block means around each window gap; depth scores are peaked with
   a`μ + α·σ` threshold, subject to a minimum chapter length. This
   is the classic Hearst TextTiling criterion on neural embeddings.
6. **Label** — Qwen2.5-3B-Instruct (4-bit NF4) is prompted with the
   chapter transcript and asked for a JSON object containing
`title` and`summary`.
7. **Write** — JSON, Markdown, YouTube chapter list, SRT.

## VRAM budget on a 6 GB card

| Stage | Peak VRAM |
|---|---|
| WhisperX`large-v3-turbo` fp16 | ~2.5 GB |
| BGE-small on CPU | 0 GB |
| Qwen2.5-3B in 4-bit NF4 | ~2.8 GB |

Models are loaded **sequentially**;`torch.cuda.empty_cache()` is
called between stages.

## Citations

- Radford et al., *Robust Speech Recognition via Large-Scale Weak
  Supervision* (Whisper), 2022.
- Bain et al., *WhisperX: Time-Accurate Speech Transcription*,
  InterSpeech 2023.
- Xiao et al., *C-Pack: Packed Resources For General Chinese
  Embeddings* (BGE), SIGIR 2024.
- Qwen Team, *Qwen2.5 Technical Report*, 2024.
- Hearst, *TextTiling: Segmenting Text into Multi-Paragraph Subtopic
  Passages*, Computational Linguistics 1997.