"""Lightweight, reproducible text normalization."""
import re

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\u0000", " ")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^\w\s.,!?;:'\"()-]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()
