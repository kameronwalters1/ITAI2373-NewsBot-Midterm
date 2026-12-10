# Technical Documentation

## Purpose and scope
NewsBot is a local educational system that turns article text into structured screening outputs. The app loads a CSV, validates its required fields, calculates sentiment and language estimates, visualizes category counts, and exposes topic modeling, summaries, entity hints, and basic questions. It does not fetch live stories, provide factual verification, or provide professional editorial recommendations.

## Architecture

```text
CSV input -> validation and cleaning -> analysis modules -> query and chart layer -> Streamlit UI / CSV-JSON exports
```

Modules are independent Python components under `src/`. Configuration and data paths are centralized in `config/settings.py`. The UI imports modules directly; no external API is called in the default configuration.

## Installation
1. Install Python 3.10 or later.
2. Create and activate a virtual environment.
3. Run `pip install -r requirements.txt`.
4. From the project root, run `streamlit run app.py`.
5. Open the local address printed by Streamlit.

## Input schema
Required CSV columns: `title`, `text`, `category`, `language`, `published_at`, `source`. Dates should use ISO format when possible. Rows with missing text are flagged. The included dataset is synthetic and for interface demonstration only.

## Core methods
- **Preprocessing:** strips URLs, control characters, and repeated whitespace while retaining basic punctuation.
- **Classification:** TF-IDF word and bigram features with logistic regression. `NewsClassifier.fit(texts, labels)` trains a model; `predict(text)` returns the predicted class and class probabilities.
- **Sentiment:** VADER compound score mapped to positive (>= 0.05), negative (<= -0.05), or neutral.
- **Topic modeling:** LDA uses count vectors; NMF uses TF-IDF. `TopicModeler.fit_transform(documents)` returns document-topic weights.
- **Entities:** regular-expression hints for a small group of names, locations, and organization suffixes.
- **Summary:** extractive frequency ranking; selected sentences are returned in original order.
- **Similarity:** TF-IDF cosine similarity over loaded articles.
- **Language:** optional `langdetect`; returns `unknown` when unavailable, text is short, or detection fails.
- **Translation:** intentionally fails closed unless a provider is separately implemented and configured.
- **Conversation:** regex intents support overview, sentiment, topics, languages, summary, and headline search.

## Configuration
`NEWSBOT_TOPIC_COUNT` sets the default topic count. `NEWSBOT_MAX_ARTICLE_CHARS` documents a deployment limit for future ingestion; the current CSV loader does not enforce it. Translation environment variables are placeholders only. Never place a real key in source control.

## API reference
See `api_reference.md`. Data checks report missing schema fields, empty data, null text/title, and possible duplicate title/source pairs. Export helpers create parent directories before writing CSV or JSON.

## Evaluation plan
Use labeled, licensed data with a stratified train/test split. Compare classification against a majority-class baseline and report per-class precision, recall, F1, accuracy, and confusion matrix. For topics, inspect coherence and topic stability across seeds; for sentiment and language detection, manually review a balanced sample by language and topic. Current included examples are too small and synthetic for performance claims.

## Privacy and security
The application processes local files only. Do not upload confidential or personal data. No API keys are needed. For hosted use, add authentication, input size limits, structured logs with redaction, dependency scanning, and a reviewed translation provider before deployment.

## References
- Blei, Ng, and Jordan (2003), “Latent Dirichlet Allocation,” *Journal of Machine Learning Research*, 3, 993–1022. https://jmlr.org/papers/v3/blei03a.html
- Hutto and Gilbert (2014), “VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text.” https://doi.org/10.1609/icwsm.v8i1.14550
- scikit-learn user guide, text feature extraction and decomposition. https://scikit-learn.org/stable/user_guide.html
