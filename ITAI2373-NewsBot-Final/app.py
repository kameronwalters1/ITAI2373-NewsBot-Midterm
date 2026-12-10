"""NewsBot Streamlit interface. Run: streamlit run app.py"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pandas as pd
import streamlit as st
from config.settings import SAMPLE_DATA
from src.analysis.sentiment_analyzer import SentimentAnalyzer
from src.analysis.topic_modeler import TopicModeler
from src.analysis.ner_extractor import extract_entities
from src.data_processing.data_validator import validate_articles
from src.language_models.summarizer import summarize
from src.multilingual.language_detector import detect_language
from src.conversation.query_processor import QueryProcessor
from src.utils.visualization import category_chart,sentiment_chart

st.set_page_config(page_title="NewsBot Intelligence",page_icon="📰",layout="wide")
st.title("NewsBot Intelligence System 2.0")
st.caption("Offline NLP demonstration using included illustrative sample articles. Model outputs require human review.")
@st.cache_data
def load_data(): return pd.read_csv(SAMPLE_DATA)
df=load_data(); issues=validate_articles(df)
if issues:
    st.warning("Data checks: "+" ".join(issues))
sa=SentimentAnalyzer(); df["sentiment"]=df.text.fillna("").map(lambda x:sa.analyze(x)["label"]); df["language_detected"]=df.text.fillna("").map(detect_language)
for cat,sub in [("Technology",df.category=="Technology"),("Business",df.category=="Business"),("World",df.category=="World")]: pass
a,b,c=st.columns(3); a.metric("Articles",len(df)); b.metric("Categories",df.category.nunique()); c.metric("Languages detected",df.language_detected.nunique())
left,right=st.columns(2); left.plotly_chart(category_chart(df),use_container_width=True); right.plotly_chart(sentiment_chart(df),use_container_width=True)
with st.expander("Analyze one article"):
    choice=st.selectbox("Select a sample",df.title.tolist()); row=df.loc[df.title==choice].iloc[0]; text=row.text
    st.write("**Extractive summary**",summarize(text)); st.write("**Entities (rule-based hints)**",extract_entities(text)); st.write("**Detected language**",detect_language(text)); st.info("Summaries and entity hints are automated and may be incomplete.")
with st.expander("Explore topics"):
    method=st.selectbox("Model",["lda","nmf"]); k=st.slider("Number of topics",2,8,5)
    if st.button("Fit topic model"):
        try:
            model=TopicModeler(k,method); model.fit_transform(df.text.fillna("").tolist()); st.json(model.visualize_topics()); df["topic_label"]=[f"Topic {i+1}" for i in model.labels()]
        except Exception as e: st.error(str(e))
with st.expander("Ask NewsBot"):
    q=st.text_input("Ask about the loaded sample",placeholder="How many positive articles are there?")
    if q: st.write(QueryProcessor(df).process(q))
st.subheader("Sample headlines"); st.dataframe(df[["published_at","title","category","source","sentiment","language_detected"]],use_container_width=True,hide_index=True)
st.caption("This is an educational prototype, not a live news feed or fact-checking system. Dataset records are synthetic examples, not current reporting.")
