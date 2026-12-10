"""Simple explainable entity hints for a dependency-light demo.

This rule-based extractor is not a replacement for a trained NER model.
"""
import re
PATTERNS={"PERSON":r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b","ORGANIZATION":r"\b(?:[A-Z][A-Za-z&.-]*\s+){0,3}(?:Inc|Corp|Company|University|Agency|Council|Bank|Labs)\b","LOCATION":r"\b(?:Houston|Austin|Washington|London|Paris|Tokyo|China|India|Europe|Texas|United States)\b"}
def extract_entities(text):
    found=[]
    for label,pattern in PATTERNS.items():
        found.extend({"text":m.group(0),"label":label,"method":"rule-based"} for m in re.finditer(pattern,text))
    seen=set(); out=[]
    for item in found:
        k=(item["text"],item["label"])
        if k not in seen: seen.add(k); out.append(item)
    return out
