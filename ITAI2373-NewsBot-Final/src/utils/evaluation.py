"""Evaluation helpers that require held-out labeled data."""
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
def evaluate_classifier(model,texts,labels):
    predicted=[model.predict(t)["category"] for t in texts]
    return {"accuracy":float(accuracy_score(labels,predicted)),"report":classification_report(labels,predicted,output_dict=True,zero_division=0),"confusion_matrix":confusion_matrix(labels,predicted).tolist()}
