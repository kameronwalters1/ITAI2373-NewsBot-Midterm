"""Confidence-scored category prediction trained from available examples."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from src.data_processing.text_preprocessor import clean_text

class NewsClassifier:
    def __init__(self): self.model=make_pipeline(TfidfVectorizer(stop_words="english",ngram_range=(1,2)), LogisticRegression(max_iter=1000, class_weight="balanced")); self.ready=False
    def fit(self, texts, labels):
        if len(set(labels))<2: raise ValueError("At least two categories are required to train the classifier.")
        self.model.fit([clean_text(x) for x in texts],labels); self.ready=True; return self
    def predict(self, text):
        if not self.ready: raise RuntimeError("Call fit() with labeled examples before prediction.")
        probs=self.model.predict_proba([clean_text(text)])[0]; classes=self.model.classes_; i=probs.argmax()
        return {"category":str(classes[i]),"confidence":float(probs[i]),"scores":{str(c):float(p) for c,p in zip(classes,probs)}}
