from src.analysis.classifier import NewsClassifier

def test_classifier_returns_confidence():
    model=NewsClassifier().fit(["team won the match","market stocks increased","team scored goals","company shares fell"],["Sports","Business","Sports","Business"])
    result=model.predict("the team scored")
    assert result["category"] in {"Sports","Business"}
    assert 0 <= result["confidence"] <= 1
