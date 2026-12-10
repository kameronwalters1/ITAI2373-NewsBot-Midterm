# Midterm Baseline and Final Extension

## Starting point

The final project extends Kameron Walters' individual midterm repository: [ITAI2373-NewsBot-Midterm](https://github.com/kameronwalters1/ITAI2373-NewsBot-Midterm). Its core was a Jupyter notebook and `newsbot_pipeline.py` using the BBC News Classification dataset. The pipeline cleaned articles, removed duplicates, compared Multinomial Naive Bayes, logistic regression, and Linear SVM on TF-IDF features, and added VADER sentiment plus spaCy entity, part-of-speech, and dependency analysis.

The midterm README reports 1,490 source rows, 1,440 unique labeled articles after removing 50 exact duplicates, five news categories, and Linear SVM results of 96.9% held-out accuracy and 96.7% macro F1. These are the reported midterm results. The final's included illustrative sample is a separate UI fixture; it is not the BBC dataset and is not used to restate those benchmark metrics.

## What the final adds

- Modular `src/` packages to separate preprocessing, analysis, language functions, multilingual hooks, conversation, exports, and visualizations.
- LDA and NMF topic discovery with per-article topic assignment.
- Extractive summaries and TF-IDF article similarity for offline use.
- A Streamlit interface with charts, sample-article inspection, topic exploration, and supported natural-language queries.
- A midterm model adapter that can load a compatible serialized scikit-learn pipeline, including LinearSVC decision scores labeled as scores rather than probabilities.
- Data validation, API and deployment documentation, example notebooks, and clear evaluation and responsible-use limitations.

## Reconnecting the trained midterm model

If the original trained artifact is available and permitted for reuse, copy it to `data/models/newsbot_classifier.joblib` and load it through `MidtermClassifierAdapter`. The adapter requires a compatible scikit-learn `Pipeline`. Check the model's package versions and the BBC competition terms before using or sharing it. No model artifact or source dataset was present in the final workspace, so this handoff remains optional and the final demo runs on its own fixture.

## Evidence and limits

The final application code in this workspace was assembled as an extension scaffold. It does not reproduce the midterm's numerical score, retrain on BBC data, or claim that the sample fixture is representative. A course submission should preserve the original repository link and clearly identify which metrics come from the earlier run.
