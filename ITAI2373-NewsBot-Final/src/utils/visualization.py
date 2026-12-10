"""Plotly visualizations for category and sentiment summaries."""
import plotly.express as px
def category_chart(frame): return px.bar(frame.category.value_counts().rename_axis("category").reset_index(name="articles"),x="category",y="articles",title="Articles by category")
def sentiment_chart(frame): return px.bar(frame.sentiment.value_counts().rename_axis("sentiment").reset_index(name="articles"),x="sentiment",y="articles",title="Article sentiment mix",color="sentiment")
