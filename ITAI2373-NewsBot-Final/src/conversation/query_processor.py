"""Conversation layer for questions over an in-memory article table."""
from src.conversation.intent_classifier import classify_intent
from src.language_models.summarizer import summarize
class QueryProcessor:
    def __init__(self,articles): self.articles=articles
    def process(self,query):
        intent=classify_intent(query); rows=self.articles
        if intent=="sentiment" and "sentiment" in rows.columns:
            term=next((x for x in ("positive","negative","neutral") if x in query.lower()),None)
            subset=rows[rows.sentiment==term] if term else rows
            return f"Found {len(subset)} articles matching the sentiment query." if term else "Sentiment counts: "+str(rows.sentiment.value_counts().to_dict())
        if intent=="topics" and "topic_label" in rows.columns: return "Topic counts: "+str(rows.topic_label.value_counts().to_dict())
        if intent=="languages" and "language" in rows.columns: return "Language counts: "+str(rows.language.value_counts().to_dict())
        if intent=="summary":
            if rows.empty:return "No articles are loaded."
            return summarize(str(rows.iloc[0].get("text","")))
        if intent=="search":
            needle=query.lower().replace("find"," ").replace("search"," ").replace("similar"," ").replace("related"," ").strip()
            matches=rows[rows.title.fillna("").str.lower().str.contains(needle[:30],regex=False)] if needle else rows.head(5)
            return "Matching headlines: "+"; ".join(matches.title.head(5).tolist()) if not matches.empty else "No headline matched that phrase. Try a category, entity, or a shorter term."
        return f"NewsBot has {len(rows)} articles loaded across {rows.category.nunique() if 'category' in rows else 0} categories. Ask about sentiment, topics, languages, summaries, or a headline."
