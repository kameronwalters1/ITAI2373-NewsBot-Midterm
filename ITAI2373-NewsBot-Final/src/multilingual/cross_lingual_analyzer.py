"""Compare article groups by language using transparent aggregate summaries."""
import pandas as pd
def compare_languages(frame):
    if "language" not in frame or "category" not in frame: return pd.DataFrame()
    return (frame.groupby(["language","category"],dropna=False).size().rename("article_count").reset_index().sort_values(["language","article_count"],ascending=[True,False]))
