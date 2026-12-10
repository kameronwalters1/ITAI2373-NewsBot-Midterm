# NewsBot Intelligence System 2.0

An offline-first NLP portfolio project extending [Kameron's NewsBot Midterm](https://github.com/kameronwalters1/ITAI2373-NewsBot-Midterm). The midterm established BBC News classification and linguistic analysis; this final adds a modular integration layer for LDA/NMF topic discovery, extractive summaries, TF-IDF similarity, language detection, cross-language reporting, structured queries, exports, and an interactive interface.

> **Data note:** `data/raw/sample_news.csv` contains clearly labeled illustrative sample records. They are not current news, real reporting, or evidence of real events. The original BBC training file is not included in this final workspace; BBC-specific model metrics below are carried forward from the midterm README and have not been independently rerun here. The project does not scrape the web or verify claims.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The core runs locally without API keys. To use your own dataset, replace the sample CSV with a CSV containing `title,text,category,language,published_at,source`. Keep private credentials in your shell environment; never commit them.

## Repository map

- `app.py`: Streamlit interface
- `src/data_processing/`: cleaning, validation, TF-IDF features
- `src/analysis/`: classifier, VADER sentiment, rule-based entity extraction, LDA/NMF
- `src/language_models/`: extractive summary, structured insights, semantic search
- `src/multilingual/`: language detection, translation boundary, cross-language tables
- `src/conversation/`: supported query intents and responses
- `src/utils/`: charts, evaluation, exports
- `notebooks/`: guided exploration and model walkthroughs
- `docs/`: technical, user, API, deployment, and contribution notes
- `reports/`: final submission documents

## Capabilities and limits

| Capability | Implementation | Main limitation |
|---|---|---|
| Category prediction | TF-IDF + logistic regression in the standalone demo; midterm baseline used Linear SVM | Midterm reported 96.9% held-out accuracy and 96.7% macro F1 on its BBC split; not a final-system benchmark |
| Sentiment | VADER lexicon | Not a measure of truth, bias, or author intent |
| Topics | LDA or NMF | Topics are model-dependent and need human labels |
| Entities | Transparent regular expressions | Demonstration only; misses many entities |
| Summary | Extractive sentence ranking | Can omit nuance; does not generate new facts |
| Language | `langdetect` when installed | Short text and mixed language reduce reliability |
| Translation | Provider boundary only | No translation API is configured |
| Search | TF-IDF cosine similarity | Lexical similarity, not a transformer embedding |
| Chat | Rule-based query intents | Handles a small set of intents, not open-domain conversation |

## Development and responsible use

The midterm's README reports 1,440 unique labeled BBC articles after removing 50 exact duplicates and a 96.9% accuracy / 96.7% macro F1 Linear SVM on a stratified held-out split. Those figures describe the midterm run, not a fresh final-system evaluation. To reproduce or extend that result, place the authorized BBC training CSV in `data/raw/` and connect the midterm pipeline or its model artifact through `src/analysis/midterm_adapter.py`. Review the dataset's competition terms before redistribution. Report precision, recall, F1, and class balance; do not present training performance as generalization.

## Attribution

Core workflow and integration code created for this course project. Third-party packages are credited in `requirements.txt`; see `docs/technical_documentation.md` for methods and references. AI assistance was used for drafting and code scaffolding; review and adapt the implementation and submission to match your course policy and actual work.
