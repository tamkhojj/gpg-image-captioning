"""Report serialization helpers (CSV, Markdown tables, JSON)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def save_dataframe_report(df: pd.DataFrame, tables_dir: str, stem: str, title: str = "") -> Path:
    out_dir = Path(tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{stem}.csv", index=False)
    md_path = out_dir / f"{stem}.md"
    header = f"## {title}\n\n" if title else ""
    md_path.write_text(header + df.to_markdown(index=False) + "\n", encoding="utf-8")
    return md_path


def save_json(payload: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
