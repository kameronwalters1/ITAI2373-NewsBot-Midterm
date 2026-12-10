"""Best-effort language detection; returns unknown on short/ambiguous text."""
try:
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed=0
except ImportError: detect=None
def detect_language(text):
    if not text or len(text.strip())<20: return "unknown"
    if detect is None: return "unknown"
    try: return detect(text)
    except Exception: return "unknown"
