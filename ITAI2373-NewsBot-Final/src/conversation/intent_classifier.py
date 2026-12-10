"""Rule-based intent detection for the supported demo queries."""
import re
def classify_intent(query):
    q=query.lower()
    if re.search(r"summary|summarize|brief",q): return "summary"
    if re.search(r"positive|negative|neutral|sentiment|tone",q): return "sentiment"
    if re.search(r"topic|theme|trend",q): return "topics"
    if re.search(r"similar|related|search|find",q): return "search"
    if re.search(r"language|languages|translate|translation",q): return "languages"
    return "overview"
