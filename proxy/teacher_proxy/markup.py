"""Text that must not appear where the proxy splices or delivers model text: the student tokenizer's added
tokens (all 33 of Qwen3.8-27B's tokenizer_config.json; written as text they become control token ids), the
Qwen3 XML tool-call tags, and control characters."""
from __future__ import annotations

import re

ADDED_TOKENS = (
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>",
    "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
    "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>",
    "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
    "<think>", "</think>", "<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>",
    "<tts_text_bos_single>", "<|audio_pad|>",
)
TOOL_TAGS = ("<function=", "</function>", "<parameter=", "</parameter>")

_MARKUP = re.compile("|".join(re.escape(t) for t in ADDED_TOKENS + TOOL_TAGS))
_PIPE_TOKEN = re.compile(r"<\|[^<>|\s]{1,64}\|>")          # any <|...|>, also ones a future tokenizer adds
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f￾￿\ud800-\udfff]")   # incl. lone surrogates


def has_markup(text: str) -> bool:
    """Exact added tokens or tool-call tags. Used on model-written text (kept thinking, continuation)."""
    return bool(_MARKUP.search(text or ""))


def has_control_chars(text: str) -> bool:
    return bool(_CONTROL.search(text or ""))


def reflection_problem(text: str) -> str | None:
    """Stricter check for the teacher's reflection, which should be plain prose."""
    if _MARKUP.search(text) or _PIPE_TOKEN.search(text):
        return "reflection contains template / tool-call markup"
    if _CONTROL.search(text):
        return "reflection contains control characters"
    return None
