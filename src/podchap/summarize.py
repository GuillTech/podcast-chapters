"""Chapter title + summary via Qwen2.5-3B-Instruct (4-bit)."""
from __future__ import annotations

import gc
import json
import re
from dataclasses import dataclass

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from .segment import Chapter

SYSTEM_PROMPT = (
    "You label podcast chapters. Given a chapter transcript you return a "
    "concise chapter title (<= 8 words, no quotes, Title Case) and a "
    "2-3 sentence neutral summary. Respond ONLY with a JSON object of the "
    'form: {"title": "...", "summary": "..."}.'
)

USER_TEMPLATE = (
    "Chapter transcript (may be truncated):\n---\n{text}\n---\n"
    "Return the JSON now."
)

@dataclass
class ChapterLabel:
    title: str
    summary: str

class Summarizer:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        device: str = "cuda",
        four_bit: bool = True,
        max_input_tokens: int = 3072,
        max_new_tokens: int = 220,
    ):
        self.device = device
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        kwargs = {"torch_dtype": torch.float16}
        if four_bit and device == "cuda":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = "auto"
        else:
            kwargs["device_map"] = device

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.model.eval()

    def close(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------- internals ----------
    def _truncate(self, text: str) -> str:
        ids = self.tokenizer(text, add_special_tokens=False).input_ids
        if len(ids) <= self.max_input_tokens:
            return text
        # Keep head + tail to preserve topical framing.
        head = ids[: int(self.max_input_tokens * 0.7)]
        tail = ids[-int(self.max_input_tokens * 0.3):]
        return (
            self.tokenizer.decode(head, skip_special_tokens=True)
            + " ... "
            + self.tokenizer.decode(tail, skip_special_tokens=True)
        )

    def _parse(self, raw: str) -> ChapterLabel:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
                title = str(obj.get("title", "")).strip().strip('"')
                summary = str(obj.get("summary", "")).strip()
                if title:
                    return ChapterLabel(title, summary)
            except json.JSONDecodeError:
                pass
        # Fallback: use first line as title, rest as summary.
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        title = lines[0][:60] if lines else "Untitled Chapter"
        summary = " ".join(lines[1:]) if len(lines) > 1 else ""
        return ChapterLabel(title, summary)

    @torch.inference_mode()
    def label(self, chapter: Chapter) -> ChapterLabel:
        text = self._truncate(chapter.text)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(text=text)},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        gen = out[0, inputs.input_ids.shape[1]:]
        raw = self.tokenizer.decode(gen, skip_special_tokens=True)
        return self._parse(raw)

    def label_all(self, chapters: list[Chapter]) -> list[ChapterLabel]:
        return [self.label(ch) for ch in chapters]