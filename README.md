# podchap — Automatic Podcast Chaptering with Neural Networks

> CSCI 4052U — Machine Learning II — Final Project

**podchap** is an end-to-end AI application that automatically converts long-form podcast audio into timestamped chapter titles with summaries. It chains three pretrained neural network models — speech recognition, sentence embeddings, and a large language model — through a classical topic-segmentation algorithm to produce ready-to-use chapter metadata in multiple formats.

![Gradio UI example](image.png)


---

## Problem Description

Podcasts are long, unstructured audio conversations that are difficult to navigate. Listeners have no table of contents, and creators must manually listen through their own episodes to write chapter titles and descriptions — a tedious, time-consuming process.

### The Neural Network Solution

| Sub-Problem | Traditional Limitation | Neural Solution |
|---|---|---|
| Speech Recognition | HMM/GMM models fail on noisy, conversational audio | Whisper (Transformer encoder-decoder) trained on 680K hours of web audio |
| Semantic Similarity | TF-IDF/BoW miss meaning-level topic shifts | BGE sentence embeddings (BERT-based) encode meaning into dense vectors |
| Title & Summary Generation | Templates produce generic output | Qwen2.5-3B-Instruct (causal Transformer LLM) generates context-aware text |

---

## Neural Network Components

### 1. WhisperX — Automatic Speech Recognition

- **Architecture:** Whisper is an encoder-decoder Transformer. The encoder processes log-Mel spectrogram features (80 channels, 30 s windows) through self-attention layers. The decoder autoregressively generates text tokens conditioned on the encoder output.
- **Pretrained weights:** Trained by OpenAI on 680,000 hours of weakly supervised web audio covering 99 languages (Radford et al., 2022). Weights are downloaded from Hugging Face on first run.
- **Tensor encoding (input):** Raw audio is decoded via `torchaudio` and resampled to mono 16 kHz `float32`. The Whisper frontend converts this to log-Mel spectrograms of shape `(80, T)` where `T = samples / hop_length`.
- **Tensor encoding (output):** Token IDs decoded to text segments, each with `start` and `end` timestamps in seconds, plus word-level alignment data.
- https://cdn.openai.com/papers/whisper.pdf
### 2. BAAI/bge-small-en-v1.5 — Sentence Embeddings

- **Architecture:** A 6-layer BERT (Bidirectional Encoder Representations from Transformers) model fine-tuned for sentence similarity via contrastive learning. Produces 384-dimensional dense vectors.
- **Model variant:** `BAAI/bge-small-en-v1.5` — 33M parameters, executed on CPU to free GPU memory for other models.
- **Pretrained weights:** Trained by BAAI on large-scale English text corpora using the C-Pack training methodology, including retrieval, semantic similarity, and classification tasks. Weights from Hugging Face.
- **Tensor encoding (input):** Tokenized text windows (subword token IDs) of shape `(batch, seq_len)`.
- **Tensor encoding (output):** L2-normalized embedding vectors of shape `(num_windows, 384)`, suitable for cosine similarity via dot product.
- https://huggingface.co/BAAI/bge-small-en-v1.5

### 3. Qwen2.5-3B-Instruct — Title and Summary Generation

- **Architecture:** A causal (decoder-only) Transformer language model with 3 billion parameters, featuring Grouped-Query Attention (GQA), RoPE positional encoding, and SwiGLU activations. Instruction-tuned via supervised fine-tuning (SFT) and reinforcement learning from human feedback (RLHF).
- **Model variant:** `Qwen/Qwen2.5-3B-Instruct` — loaded in 4-bit NF4 (Normal Float 4-bit) quantization with double quantization via `bitsandbytes`.
- **Pretrained weights:** Pre-trained by the Qwen Team on 18 trillion tokens of multilingual web text, code, and books. Instruction-tuned on curated dialogue and instruction-following datasets. Weights from Hugging Face.
- **Tensor encoding (input):** Chat-template-formatted text is tokenized into `input_ids` of shape `(1, seq_len)`. Long chapter transcripts are truncated to 3,072 tokens using a 70% head / 30% tail strategy to preserve both context and conclusion.
- **Tensor encoding (output):** Greedy-decoded token IDs (up to 220 new tokens) are detokenized to a JSON string containing `title` and `summary` fields.
- https://huggingface.co/Qwen/Qwen2.5-3B-Instruct

---

### Data Flow and Tensor Encoding

| Stage | Input Tensor | Output Tensor |
|---|---|---|
| Decode | Raw bytes (MP3/WAV) | `float32` array at 16 kHz mono |
| Transcribe | `float32` audio → log-Mel spectrogram `(80, T)` | Text segments with timestamps |
| Window | Text segments (strings) | ~45 s text windows (strings) |
| Embed | Tokenized text `(batch, seq_len)` | Normalized embeddings `(N, 384)` |
| Segment | Embedding matrix `(N, 384)` | Similarity scores `(N-1,)`, chapter boundaries |
| Label | Token IDs `(1, seq_len)` | Decoded JSON string `{title, summary}` |


## Setup Instructions


| Requirement | Minimum |
|---|---|
| OS | Windows 10/11 |
| Python | 3.12 |
| GPU | NVIDIA GPU with ≥ 6 GB VRAM |
| CUDA Driver | ≥ 551 |
| FFmpeg | On `PATH` (`winget install Gyan.FFmpeg`) |

### Installation

```powershell
git clone https://github.com/<GuillTech>/podcast-chapters.git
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

### Option 2: Gradio Web UI

```powershell
python app.py
```

Opens a local web interface at `http://localhost:7860` with interactive controls for all pipeline parameters, a live chapter preview, and downloadable output files.

<img src="image.png" alt="Alt Text" width="300" height="200">

## Output Formats

For an input file `episode.mp3`, the pipeline produces:

| File | Format | Use Case |
|---|---|---|
| `episode.chapters.json` | JSON | Programmatic access, downstream tools |
| `episode.chapters.md` | Markdown | Documentation, show notes |
| `episode.youtube.txt` | YouTube chapter format | Paste into YouTube video description |
| `episode.transcript.srt` | SRT subtitle | Full transcript with timestamps |

---

---

**Models**

| Stage | Model | Why |
|---|---|---|
| Decode | torchcodec | FFmpeg-backed, tensor-native, avoids librosa/soundfile conflicts |
| ASR + word alignment | WhisperX (`large-v3-turbo`) | VAD-chunked + forced phoneme alignment |
| Passage embeddings | BAAI/bge-small-en-v1.5 | 384-dim, top-tier retrieval quality, runs on CPU |
| Topic segmentation | TextTiling on BGE embeddings | Unsupervised, no training required |
| Title + summary | Qwen2.5-3B-Instruct (4-bit NF4) | Fits in ~2.5 GB VRAM, great instruction following |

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
   a`μ + α·σ` threshold, subject to a minimum chapter length. 
6. **Label** — Qwen2.5-3B-Instruct (4-bit NF4) is prompted with the
   chapter transcript and asked for a JSON object containing
`title` and`summary`.
7. **Write** — JSON, Markdown, YouTube chapter list, SRT.
