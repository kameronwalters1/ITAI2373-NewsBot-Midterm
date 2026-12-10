# API Reference

## Data processing
- `clean_text(text: str) -> str`: normalize a string for analysis.
- `validate_articles(frame: pandas.DataFrame) -> list[str]`: return readable schema and quality warnings.
- `FeatureExtractor(max_features=5000)`: fit TF-IDF and retrieve top cosine-similar rows.

## Analysis
- `NewsClassifier.fit(texts, labels) -> self`: fit supervised category model.
- `NewsClassifier.predict(text) -> dict`: returns category, confidence, and score map.
- `SentimentAnalyzer.analyze(text) -> dict`: returns label and VADER scores or an unavailable status.
- `extract_entities(text) -> list[dict]`: regex-based entity hints with label and method.
- `TopicModeler(n_topics=5, method='lda')`: use `fit_transform(documents)`, `get_topic_words(topic_id, n_words=10)`, `labels()`, and `visualize_topics()`.

## Language models and multilingual
- `summarize(text, max_sentences=3) -> str`: extractive sentence summary.
- `generate_insight(article: dict) -> str`: compose a short report from computed fields.
- `detect_language(text) -> str`: language code or `unknown`.
- `translate_text(text, target_language, source_language='auto') -> dict`: safe configuration status; does not translate in this build.
- `compare_languages(frame) -> pandas.DataFrame`: article counts by language and category.

## Conversation and exports
- `classify_intent(query) -> str`: one of summary, sentiment, topics, search, languages, overview.
- `QueryProcessor(articles).process(query) -> str`: return a response grounded in loaded rows.
- `export_csv(frame, path)` and `export_json(frame, path)`: persist rows.
- `evaluate_classifier(model, texts, labels) -> dict`: metrics on caller-supplied labeled data.

## Midterm model compatibility
`MidtermClassifierAdapter(model_path).predict(text)` loads a compatible serialized scikit-learn pipeline. For LinearSVC, returned decision scores are explicitly not probabilities. See `docs/midterm_baseline.md` before reconnecting the artifact.
