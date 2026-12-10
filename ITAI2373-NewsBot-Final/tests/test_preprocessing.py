from src.data_processing.text_preprocessor import clean_text

def test_clean_text_removes_url_and_normalizes_spaces():
    assert clean_text("Read https://example.com   now") == "Read now"
