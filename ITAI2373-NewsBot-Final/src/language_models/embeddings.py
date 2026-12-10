"""TF-IDF vectors serve as the offline semantic-search baseline."""
from src.data_processing.feature_extractor import FeatureExtractor
class EmbeddingSearch(FeatureExtractor):
    """Search for related articles with sparse TF-IDF cosine similarity."""
    pass
