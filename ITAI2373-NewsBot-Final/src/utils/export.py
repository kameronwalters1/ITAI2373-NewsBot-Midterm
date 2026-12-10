"""Export analysis rows to CSV or JSON."""
from pathlib import Path
def export_csv(frame,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); frame.to_csv(path,index=False); return path
def export_json(frame,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); frame.to_json(path,orient="records",indent=2); return path
