"""Fit LDA or NMF topics and assign documents to their strongest topic."""
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from src.data_processing.text_preprocessor import clean_text

class TopicModeler:
    def __init__(self,n_topics=5,method="lda",random_state=42):
        if method not in {"lda","nmf"}: raise ValueError("method must be 'lda' or 'nmf'")
        self.n_topics=n_topics; self.method=method; self.random_state=random_state; self.vectorizer=None; self.model=None; self.doc_topics=None
    def fit_transform(self,documents):
        docs=[clean_text(d) for d in documents]
        self.vectorizer=(CountVectorizer(stop_words="english",max_features=3000) if self.method=="lda" else TfidfVectorizer(stop_words="english",max_features=3000))
        matrix=self.vectorizer.fit_transform(docs)
        if matrix.shape[1]==0: raise ValueError("No usable vocabulary was found in the documents.")
        n=min(self.n_topics,matrix.shape[0],matrix.shape[1])
        self.model=(LatentDirichletAllocation(n_components=n,random_state=self.random_state,learning_method="batch",max_iter=10) if self.method=="lda" else NMF(n_components=n,random_state=self.random_state,init="nndsvda",max_iter=400))
        self.doc_topics=self.model.fit_transform(matrix); return self.doc_topics
    def get_topic_words(self,topic_id,n_words=10):
        if self.model is None: raise RuntimeError("Fit the model first.")
        words=self.vectorizer.get_feature_names_out(); weights=self.model.components_[topic_id]
        ids=weights.argsort()[::-1][:n_words]; return [(str(words[i]),float(weights[i])) for i in ids]
    def labels(self): return self.doc_topics.argmax(axis=1) if self.doc_topics is not None else []
    def visualize_topics(self):
        return {f"Topic {i+1}":[w for w,_ in self.get_topic_words(i)] for i in range(self.model.n_components)}
