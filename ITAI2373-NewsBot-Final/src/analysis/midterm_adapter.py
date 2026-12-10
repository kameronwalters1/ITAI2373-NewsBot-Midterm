"""Optional inference bridge for the serialized midterm scikit-learn pipeline.

Copy the midterm's `newsbot_classifier.joblib` into `data/models/` only after
checking the BBC dataset and model's permitted use. This adapter does not train
or claim to reproduce the midterm model.
"""
from pathlib import Path

import joblib

from src.data_processing.text_preprocessor import clean_text


class MidtermClassifierAdapter:
    """Expose midterm predictions through the final system's small API."""

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Midterm model artifact not found: {self.model_path}")
        self.pipeline = joblib.load(self.model_path)

    def predict(self, text: str) -> dict:
        """Return a category and available confidence scores.

        LinearSVC exposes decision scores rather than calibrated probabilities;
        in that case the raw decision scores are returned separately and are not
        represented as probabilities.
        """
        cleaned = clean_text(text)
        category = str(self.pipeline.predict([cleaned])[0])
        result = {"category": category, "confidence": None}
        if hasattr(self.pipeline, "predict_proba"):
            scores = self.pipeline.predict_proba([cleaned])[0]
            classes = self.pipeline.classes_
            result["confidence"] = float(max(scores))
            result["scores"] = {str(label): float(score) for label, score in zip(classes, scores)}
            result["score_type"] = "probability"
        elif hasattr(self.pipeline, "decision_function"):
            scores = self.pipeline.decision_function([cleaned])[0]
            classes = getattr(self.pipeline, "classes_", range(len(scores)))
            result["scores"] = {str(label): float(score) for label, score in zip(classes, scores)}
            result["score_type"] = "decision_score_not_probability"
        return result
