"""VADER sentiment wrapper with an explicit neutral fallback."""
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
except ImportError: SentimentIntensityAnalyzer=None

class SentimentAnalyzer:
    def __init__(self): self.analyzer=SentimentIntensityAnalyzer() if SentimentIntensityAnalyzer else None
    def analyze(self,text):
        if not self.analyzer: return {"label":"unavailable","compound":0.0,"note":"Install requirements.txt to enable VADER."}
        scores=self.analyzer.polarity_scores(text); c=scores["compound"]
        label="positive" if c>=0.05 else "negative" if c<=-0.05 else "neutral"
        return {"label":label,"compound":float(c),"positive":scores["pos"],"neutral":scores["neu"],"negative":scores["neg"]}
