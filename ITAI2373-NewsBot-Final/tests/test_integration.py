import pandas as pd
from src.data_processing.data_validator import validate_articles
from src.conversation.query_processor import QueryProcessor

def test_sample_schema_and_query():
    frame=pd.DataFrame([{"title":"City expands cooling centers","text":"The city expanded cooling centers for the summer season and residents welcomed the new services.","category":"World","language":"en","published_at":"2026-01-12","source":"Demo"}])
    assert validate_articles(frame) == []
    assert "1 articles" in QueryProcessor(frame).process("show overview")
