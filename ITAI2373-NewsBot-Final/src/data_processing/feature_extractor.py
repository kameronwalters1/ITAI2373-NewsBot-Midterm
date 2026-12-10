"""TF-IDF features and semantic similarity using scikit-learn."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.data_processing.text_preprocessor import clean_text

class FeatureExtractor:
    def __init__(self, max_features=5000):
        self.vectorizer=TfidfVectorizer(stop_words="english", max_features=max_features, ngram_range=(1,2))
        self.matrix=None
    def fit_transform(self, texts):
        clean=[clean_text(t) for t in texts]
        self.matrix=self.vectorizer.fit_transform(clean)
        return self.matrix
    def transform(self, texts): return self.vectorizer.transform([clean_text(t) for t in texts])
    def similar(self, query, texts, top_k=5):
        if self.matrix is None: self.fit_transform(texts)
        q=self.transform([query])
        scores=cosine_similarity(q,self.matrix).ravel()
        return sorted(enumerate(scores),key=lambda x:x[1],reverse=True)[:top_k]
