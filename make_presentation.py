"""Generate a PowerPoint presentation for the podchap project."""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# ── Colour palette ──────────────────────────────────────────────
BG        = RGBColor(0x0F, 0x17, 0x2A)   # dark navy
ACCENT    = RGBColor(0x38, 0xBD, 0xF8)   # bright cyan
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT     = RGBColor(0xCB, 0xD5, 0xE1)   # muted grey
DARK_CARD = RGBColor(0x1E, 0x29, 0x3B)   # card bg

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

prs = Presentation()
prs.slide_width  = SLIDE_W
prs.slide_height = SLIDE_H
BLANK = prs.slide_layouts[6]  # blank layout


# ── helpers ─────────────────────────────────────────────────────

def _bg(slide):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG


def _text_box(slide, left, top, width, height, text, *,
              font_size=18, bold=False, color=WHITE, align=PP_ALIGN.LEFT,
              font_name="Calibri", line_spacing=1.15):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.font.name = font_name
    p.alignment = align
    p.space_after = Pt(0)
    p.line_spacing = Pt(font_size * line_spacing)
    return tf


def _add_para(tf, text, *, font_size=18, bold=False, color=WHITE,
              align=PP_ALIGN.LEFT, font_name="Calibri", space_before=6,
              line_spacing=1.15):
    p = tf.add_paragraph()
    p.text = text
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.font.name = font_name
    p.alignment = align
    p.space_before = Pt(space_before)
    p.line_spacing = Pt(font_size * line_spacing)
    return p


def _card(slide, left, top, width, height):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                   left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = DARK_CARD
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def _section_header(slide, text):
    """Accent bar + section title at the top."""
    # accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                 Inches(0.6), Inches(0.5),
                                 Inches(0.15), Inches(0.55))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    _text_box(slide, Inches(1.0), Inches(0.45), Inches(11), Inches(0.7),
              text, font_size=32, bold=True, color=ACCENT)


def _bullet(tf, text, *, font_size=17, color=LIGHT, indent=0):
    p = tf.add_paragraph()
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.name = "Calibri"
    p.space_before = Pt(4)
    p.level = indent
    p.line_spacing = Pt(font_size * 1.25)
    return p


# ── SLIDE 1 — Title ────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); _bg(s)
_text_box(s, Inches(1), Inches(1.8), Inches(11), Inches(1),
          "podchap", font_size=54, bold=True, color=ACCENT,
          align=PP_ALIGN.CENTER)
_text_box(s, Inches(1), Inches(3.0), Inches(11), Inches(0.8),
          "Automatic Podcast Chaptering with Neural Networks",
          font_size=28, bold=False, color=WHITE, align=PP_ALIGN.CENTER)
_text_box(s, Inches(1), Inches(4.2), Inches(11), Inches(0.6),
          "CSCI 4052U · Machine Learning II · Final Project",
          font_size=20, color=LIGHT, align=PP_ALIGN.CENTER)
_text_box(s, Inches(1), Inches(5.4), Inches(11), Inches(0.6),
          "Guillaume Tousignant",
          font_size=20, color=LIGHT, align=PP_ALIGN.CENTER)

# ── SLIDE 2 — Problem ──────────────────────────────────────────
s = prs.slides.add_slide(BLANK); _bg(s)
_section_header(s, "The Problem")

tf = _text_box(s, Inches(0.8), Inches(1.5), Inches(11.5), Inches(5.5),
    "Podcasts are long, unstructured audio conversations that are "
    "difficult to navigate. Listeners have no table of contents, and "
    "creators must manually listen through episodes to write chapter "
    "titles and descriptions — a tedious, time-consuming process.",
    font_size=20, color=LIGHT, line_spacing=1.3)

_add_para(tf,
    "This problem is hard for traditional approaches because conversational "
    "audio is noisy, informal, and semantically unstructured. Rule-based or "
    "HMM-based ASR systems perform poorly on spontaneous speech. Keyword-count "
    "or TF-IDF segmentation misses topic transitions when adjacent sections "
    "share vocabulary. Template-based title generation produces generic, "
    "low-quality output.",
    font_size=20, color=LIGHT, space_before=14, line_spacing=1.3)

_add_para(tf,
    "Our solution uses three pretrained neural networks — a speech recognizer, "
    "a sentence embedder, and a language model — chained through a classical "
    "topic-segmentation algorithm to produce timestamped chapters with titles "
    "and summaries automatically.",
    font_size=20, color=LIGHT, space_before=14, line_spacing=1.3)

# ── SLIDE 3 — Neural Network Overview ──────────────────────────
s = prs.slides.add_slide(BLANK); _bg(s)
_section_header(s, "Neural Network Components — Overview")

models = [
    ("WhisperX  (large-v3-turbo)",
     "Encoder-decoder Transformer · 809 M params · float16\n"
     "Trained by OpenAI on 680 K hours of web audio (Radford et al., 2022).\n"
     "Converts audio → timestamped transcript with word-level alignment."),
    ("BGE-small-en-v1.5",
     "6-layer BERT · 33 M params · runs on CPU\n"
     "Trained by BAAI via C-Pack contrastive learning (Xiao et al., 2024).\n"
     "Encodes transcript windows → 384-dim normalized embeddings."),
    ("Qwen2.5-3B-Instruct  (4-bit NF4)",
     "Decoder-only Transformer · 3 B params · ~2.8 GB VRAM\n"
     "Trained by Qwen Team on 18 T tokens (Qwen Team, 2024).\n"
     "Generates JSON {title, summary} per chapter from transcript."),
]

top = Inches(1.5)
for title, body in models:
    _card(s, Inches(0.6), top, Inches(12), Inches(1.6))
    _text_box(s, Inches(0.9), top + Inches(0.12), Inches(11.4), Inches(0.4),
              title, font_size=20, bold=True, color=ACCENT)
    _text_box(s, Inches(0.9), top + Inches(0.55), Inches(11.4), Inches(1.0),
              body, font_size=16, color=LIGHT, line_spacing=1.25)
    top += Inches(1.85)

# ── SLIDE 4 — WhisperX Detail ──────────────────────────────────
s = prs.slides.add_slide(BLANK); _bg(s)
_section_header(s, "WhisperX — Automatic Speech Recognition")

tf = _text_box(s, Inches(0.8), Inches(1.5), Inches(11.5), Inches(5.5),
    "Architecture: Whisper is an encoder-decoder Transformer. The encoder "
    "processes 80-channel log-Mel spectrogram features through self-attention "
    "layers. The decoder autoregressively generates text tokens conditioned on "
    "the encoder output. WhisperX extends this with VAD-based chunking and "
    "forced phoneme alignment for word-level timestamps.",
    font_size=19, color=LIGHT, line_spacing=1.3)

_add_para(tf,
    "Model: large-v3-turbo (809 M parameters), run via CTranslate2 in float16. "
    "Pretrained by OpenAI on 680,000 hours of weakly supervised web audio "
    "covering 99 languages (Radford et al., 2022). No fine-tuning applied.",
    font_size=19, color=LIGHT, space_before=14, line_spacing=1.3)

_add_para(tf,
    "Tensor encoding — Input: raw audio decoded via torchaudio, resampled to "
    "mono 16 kHz float32, then converted to log-Mel spectrograms of shape "
    "(80, T). Output: token IDs decoded to text segments with start/end "
    "timestamps in seconds, plus word-level alignment data.",
    font_size=19, color=LIGHT, space_before=14, line_spacing=1.3)

# ── SLIDE 5 — BGE + TextTiling Detail ──────────────────────────
s = prs.slides.add_slide(BLANK); _bg(s)
_section_header(s, "BGE Embeddings + TextTiling Segmentation")

tf = _text_box(s, Inches(0.8), Inches(1.5), Inches(11.5), Inches(5.5),
    "BGE-small-en-v1.5 is a 6-layer BERT model (33 M params) fine-tuned for "
    "sentence similarity via contrastive learning. It produces L2-normalized "
    "384-dimensional embeddings. Trained by BAAI on large-scale English corpora "
    "using C-Pack methodology (Xiao et al., 2024). Runs on CPU to free GPU "
    "memory. No fine-tuning applied.",
    font_size=19, color=LIGHT, line_spacing=1.3)

_add_para(tf,
    "Tensor encoding — Input: tokenized text windows as subword IDs of shape "
    "(batch, seq_len). Output: normalized embedding vectors of shape "
    "(num_windows, 384), suitable for cosine similarity via dot product.",
    font_size=19, color=LIGHT, space_before=14, line_spacing=1.3)

_add_para(tf,
    "Topic Segmentation: TextTiling (Hearst, 1997) is applied on the BGE "
    "embeddings. For each gap between windows, cosine similarity between left "
    "and right block means is computed. Depth scores identify where coherence "
    "drops sharply. Boundaries are placed where depth exceeds μ + α·σ "
    "(default α = 0.6), subject to a minimum chapter duration of 120 seconds. "
    "This is a hybrid design: neural embeddings + classical unsupervised "
    "segmentation.",
    font_size=19, color=LIGHT, space_before=14, line_spacing=1.3)

# ── SLIDE 6 — Qwen Detail ──────────────────────────────────────
s = prs.slides.add_slide(BLANK); _bg(s)
_section_header(s, "Qwen2.5-3B-Instruct — Chapter Labeling")

tf = _text_box(s, Inches(0.8), Inches(1.5), Inches(11.5), Inches(5.5),
    "Architecture: A decoder-only causal Transformer with 3 billion parameters, "
    "featuring Grouped-Query Attention (GQA), RoPE positional encoding, and "
    "SwiGLU activations. Instruction-tuned via SFT and RLHF.",
    font_size=19, color=LIGHT, line_spacing=1.3)

_add_para(tf,
    "Quantization: Loaded in 4-bit NF4 (Normal Float 4-bit) with double "
    "quantization via bitsandbytes, reducing the memory footprint to ~2.8 GB. "
    "Pretrained by the Qwen Team on 18 trillion tokens of multilingual web "
    "text, code, and books (Qwen Team, 2024). No fine-tuning — the system "
    "relies on prompt engineering.",
    font_size=19, color=LIGHT, space_before=14, line_spacing=1.3)

_add_para(tf,
    "Tensor encoding — Input: chat-template text tokenized into input_ids of "
    "shape (1, seq_len). Long transcripts are truncated to 3,072 tokens using "
    "a 70 % head / 30 % tail strategy. Output: greedy-decoded tokens (up to "
    "220 new) detokenized to a JSON string with title and summary fields.",
    font_size=19, color=LIGHT, space_before=14, line_spacing=1.3)

# ── SLIDE 7 — Pipeline ─────────────────────────────────────────
s = prs.slides.add_slide(BLANK); _bg(s)
_section_header(s, "End-to-End Application Pipeline")

steps = [
    ("1. Audio Decode",    "torchaudio resamples to mono 16 kHz float32"),
    ("2. Transcribe",      "WhisperX (large-v3-turbo) → timestamped segments   [GPU ~2.5 GB, then freed]"),
    ("3. Window",          "NLTK Punkt sentence-splits & packs into ~45 s windows"),
    ("4. Embed",           "BGE-small → (N, 384) normalized embeddings   [CPU]"),
    ("5. Segment",         "TextTiling cosine depth scoring → chapter boundaries"),
    ("6. Label",           "Qwen2.5-3B (4-bit NF4) → JSON {title, summary}   [GPU ~2.8 GB, then freed]"),
    ("7. Write",           "Export to JSON, Markdown, YouTube chapters, SRT transcript"),
]

top = Inches(1.5)
for label, desc in steps:
    _card(s, Inches(0.6), top, Inches(12), Inches(0.7))
    _text_box(s, Inches(0.8), top + Inches(0.1), Inches(2.6), Inches(0.5),
              label, font_size=17, bold=True, color=ACCENT)
    _text_box(s, Inches(3.5), top + Inches(0.1), Inches(8.8), Inches(0.5),
              desc, font_size=16, color=LIGHT)
    top += Inches(0.8)

# ── SLIDE 8 — Tensor Data Flow ─────────────────────────────────
s = prs.slides.add_slide(BLANK); _bg(s)
_section_header(s, "Tensor Encoding & Model Interface")

tf = _text_box(s, Inches(0.8), Inches(1.5), Inches(11.5), Inches(5.5),
    "The pipeline orchestrator (pipeline.py) loads each neural model "
    "sequentially to fit within a 6 GB VRAM budget. After each stage, the "
    "model is deleted and torch.cuda.empty_cache() reclaims GPU memory before "
    "the next model loads. The BGE embedder runs on CPU by default to avoid "
    "contention.",
    font_size=19, color=LIGHT, line_spacing=1.3)

rows = [
    ("Decode",     "Raw MP3/WAV bytes",                       "float32 array at 16 kHz mono"),
    ("Transcribe", "float32 audio → log-Mel (80, T)",         "Text segments with timestamps"),
    ("Window",     "Text segments (strings)",                  "~45 s text windows (strings)"),
    ("Embed",      "Tokenized text (batch, seq_len)",          "Normalized embeddings (N, 384)"),
    ("Segment",    "Embedding matrix (N, 384)",                "Chapter boundaries + depth scores"),
    ("Label",      "Token IDs (1, seq_len)",                   "JSON string {title, summary}"),
]

_add_para(tf, "", font_size=8, space_before=10)
# header row
_add_para(tf, f"{'Stage':<14}  {'Input Tensor':<42}  {'Output Tensor'}",
          font_size=15, bold=True, color=ACCENT, space_before=6,
          font_name="Consolas")
for stage, inp, out in rows:
    _add_para(tf, f"{stage:<14}  {inp:<42}  {out}",
              font_size=14, color=LIGHT, space_before=2,
              font_name="Consolas")

# ── SLIDE 9 — Deployment ───────────────────────────────────────
s = prs.slides.add_slide(BLANK); _bg(s)
_section_header(s, "Deployment")

tf = _text_box(s, Inches(0.8), Inches(1.5), Inches(11.5), Inches(5.5),
    "The application is deployed locally on a consumer GPU (NVIDIA RTX 3050 "
    "Laptop, 6 GB VRAM). All three neural models fit sequentially within this "
    "budget because they are loaded one at a time with explicit GPU memory "
    "clearing between stages. The peak VRAM usage at any point is ~2.8 GB "
    "(Qwen2.5 in 4-bit NF4).",
    font_size=19, color=LIGHT, line_spacing=1.3)

_add_para(tf,
    "Two user interfaces are provided. The CLI (via Typer) accepts an audio "
    "file path and pipeline parameters, runs the full pipeline, and writes "
    "output files. The Gradio web UI provides interactive sliders, an audio "
    "upload widget, and live chapter previews with downloadable output — ideal "
    "for demonstration.",
    font_size=19, color=LIGHT, space_before=14, line_spacing=1.3)

_add_para(tf,
    "System requirements: Windows 10/11, Python 3.12, NVIDIA GPU ≥ 6 GB VRAM, "
    "CUDA driver ≥ 551, FFmpeg on PATH. Setup is automated via a PowerShell "
    "script that creates a virtual environment, installs PyTorch with CUDA 12.1 "
    "support, and downloads all model weights from Hugging Face on first run.",
    font_size=19, color=LIGHT, space_before=14, line_spacing=1.3)

# ── SLIDE 10 — Demo / Screenshot ───────────────────────────────
s = prs.slides.add_slide(BLANK); _bg(s)
_section_header(s, "Live Demo — Gradio Interface")

img_path = Path(__file__).with_name("image.png")
if img_path.exists():
    s.shapes.add_picture(str(img_path),
                         Inches(1.2), Inches(1.6),
                         width=Inches(10.8))
else:
    _text_box(s, Inches(1), Inches(3), Inches(11), Inches(1),
              "[screenshot: image.png not found — add it to the repo root]",
              font_size=22, color=LIGHT, align=PP_ALIGN.CENTER)

# ── SLIDE 11 — References ──────────────────────────────────────
s = prs.slides.add_slide(BLANK); _bg(s)
_section_header(s, "References")

refs = [
    "Radford, A. et al. (2022). Robust Speech Recognition via Large-Scale "
    "Weak Supervision. arXiv:2212.04356.",
    "Bain, M. et al. (2023). WhisperX: Time-Accurate Speech Transcription "
    "of Long-Form Audio. Proc. Interspeech 2023.",
    "Xiao, S. et al. (2024). C-Pack: Packed Resources For General Chinese "
    "Embeddings. Proc. SIGIR 2024.",
    "Qwen Team. (2024). Qwen2.5 Technical Report. arXiv:2412.15115.",
    "Hearst, M. A. (1997). TextTiling: Segmenting Text into Multi-Paragraph "
    "Subtopic Passages. Computational Linguistics, 23(1), 33–64.",
]

tf = _text_box(s, Inches(0.8), Inches(1.5), Inches(11.5), Inches(5.5),
               refs[0], font_size=17, color=LIGHT, line_spacing=1.3)
for r in refs[1:]:
    _add_para(tf, r, font_size=17, color=LIGHT, space_before=12,
              line_spacing=1.3)

# ── Save ────────────────────────────────────────────────────────
out = Path(__file__).with_name("presentation.pptx")
prs.save(str(out))
print(f"Saved → {out}")
