"""Extractive summary baseline: selects central sentences, no generative claims."""
import re
from collections import Counter
STOP={"the","and","for","that","with","this","from","were","have","has","are","was","will","into","about","after","before","their","they","said"}
def summarize(text,max_sentences=3):
    sentences=[s.strip() for s in re.split(r"(?<=[.!?])\s+",text) if len(s.strip())>25]
    if len(sentences)<=max_sentences: return " ".join(sentences)
    words=Counter(w.lower() for w in re.findall(r"[A-Za-z]{3,}",text) if w.lower() not in STOP)
    ranked=sorted(enumerate(sentences),key=lambda p:(-sum(words[w.lower()] for w in re.findall(r"[A-Za-z]{3,}",p[1])),p[0]))
    chosen=sorted(i for i,_ in ranked[:max_sentences]); return " ".join(sentences[i] for i in chosen)
