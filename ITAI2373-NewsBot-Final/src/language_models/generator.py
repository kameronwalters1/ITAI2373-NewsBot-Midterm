"""Structured insight text generated from measured analysis outputs."""
def generate_insight(article):
    title=article.get("title","Untitled article")
    category=article.get("category","unclassified")
    sentiment=article.get("sentiment",{}).get("label","unknown")
    entities=article.get("entities",[])
    names=", ".join(dict.fromkeys(e["text"] for e in entities[:4])) or "no named entities detected"
    return f"{title}: categorized as {category}; language tone is {sentiment}; entity hints include {names}. Treat this as an automated screening result and verify against the source article."
