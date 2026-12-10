"""Data quality checks that return readable warnings."""
import pandas as pd
REQUIRED_COLUMNS = {"title", "text", "category", "language", "published_at", "source"}

def validate_articles(frame: pd.DataFrame) -> list[str]:
    issues=[]
    missing=REQUIRED_COLUMNS-set(frame.columns)
    if missing: return [f"Missing required columns: {', '.join(sorted(missing))}"]
    if frame.empty: issues.append("Dataset contains no rows.")
    if frame["text"].isna().any(): issues.append(f"{int(frame['text'].isna().sum())} rows have no article text.")
    if frame["title"].isna().any(): issues.append(f"{int(frame['title'].isna().sum())} rows have no title.")
    dup=int(frame.duplicated(subset=["title","source"]).sum())
    if dup: issues.append(f"{dup} possible duplicate title/source pairs.")
    return issues
