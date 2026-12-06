"""
column_viz_analyzer.py

Goal:
    Load a CSV, detect each column's type, and decide which columns
    are worth visualizing.

Output (for the model):
    A two-column list: (column_name, verdict)
    verdict ∈ {"plot", "maybe", "skip"}
    Only "plot" and "maybe" are meant to be sent to the LLM.

The LLM's job (next stage):
    Given (name, verdict), decide the best chart type per column.
"""

import os
import re
import sys
import pandas as pd

# --------------------------------------------------------------------------
# Thresholds (adjust here if needed)
# --------------------------------------------------------------------------
NULL_SKIP_THRESHOLD = 90.0  # % null above which we drop the column
FREE_TEXT_AVG_LEN = 40  # avg chars above which a string is "text"
FREE_TEXT_UNIQUE_RATIO = 0.5  # uniqueness ratio for text
CATEGORICAL_MAX_UNIQUE = 50  # <= this is a normal categorical
CATEGORICAL_MAYBE_MAX = 200  # 50 < nunique <= 200 → "maybe"

# Column names that scream "identifier"
ID_NAME_PATTERN = re.compile(
    r"(^id$|_id$|^id_|uuid|guid|^code$|_code$|serial|^key$|_key$|^index$|"
    r"^pk_|^sk_|^row_?id$|^ref$|_ref$)",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------
# 1) Load dataset
# --------------------------------------------------------------------------
def load_dataset(path: str):
    if not os.path.exists(path):
        print(f"[ERROR] File not found: {path}")
        return None
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"[ERROR] Failed to read CSV: {e}")
        return None
    if df.empty:
        print("[ERROR] Dataset is empty")
        return None
    print(f"[OK] Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


# --------------------------------------------------------------------------
# 2) Small helpers for type detection
# --------------------------------------------------------------------------
def _try_datetime(series: pd.Series) -> bool:
    """True if >90% of non-null values parse as dates."""
    s = series.dropna()
    if len(s) == 0:
        return False
    try:
        parsed = pd.to_datetime(s, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        try:
            parsed = pd.to_datetime(s, errors="coerce")
        except Exception:
            return False
    return parsed.notna().mean() > 0.9


def _try_numeric_string(series: pd.Series) -> bool:
    """True if >90% of non-null strings parse as numbers."""
    s = series.dropna()
    if len(s) == 0:
        return False
    try:
        parsed = pd.to_numeric(s, errors="coerce")
    except Exception:
        return False
    return parsed.notna().mean() > 0.9


def _looks_like_time_only(series: pd.Series) -> bool:
    """Detect strings like 'HH:MM' or 'HH:MM:SS'."""
    s = series.dropna().astype(str)
    if len(s) == 0:
        return False
    pattern = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?$")
    return s.str.match(pattern).mean() > 0.9


def _looks_like_id(series: pd.Series, name: str, nrows: int) -> bool:
    """
    Return True if the column is almost certainly an identifier.
    Three independent signals are combined:
      1) Column name pattern
      2) Very high uniqueness ratio
      3) Code-like string pattern (consistent length + digits + separators)
    """
    nunique = series.nunique(dropna=True)
    unique_ratio = nunique / max(nrows, 1)
    name_hit = bool(ID_NAME_PATTERN.search(name))

    # Signal 1 + 2: name says ID and values are mostly unique
    if name_hit and unique_ratio > 0.5:
        return True
    if name_hit and nunique == nrows and nunique > 10:
        return True

    # Signal 2 alone: nearly all values are unique
    if unique_ratio > 0.9 and nunique > 10:
        return True

    # Signal 3: code-like strings, e.g. "ANON-0000-0000-0001"
    if pd.api.types.is_object_dtype(series):
        s = series.dropna().astype(str)
        if len(s) > 0:
            lengths = s.str.len()
            if lengths.std() == 0 and lengths.iloc[0] >= 10:
                has_digits = s.str.contains(r"\d").mean()
                has_separator = s.str.contains(r"[-_./]").mean()
                if has_digits > 0.9 and has_separator > 0.5:
                    return True

    return False


# --------------------------------------------------------------------------
# 3) Detect column type
# --------------------------------------------------------------------------
def detect_column_type(series: pd.Series, name: str, nrows: int) -> str:
    """
    Return one of:
      empty, constant, boolean, datetime, time_of_day,
      id, free_text, numeric, categorical, unknown
    """
    s_notna = series.dropna()
    if len(s_notna) == 0:
        return "empty"

    nunique = series.nunique(dropna=True)
    if nunique == 1:
        return "constant"

    # Boolean-like (2 values, yes/no, 0/1, true/false)
    if nunique == 2:
        vals = {str(v).strip().lower() for v in s_notna.unique()}
        bool_set = {"0", "1", "true", "false", "yes", "no", "y", "n", "t", "f"}
        if vals.issubset(bool_set):
            return "boolean"

    # Already-datetime dtype
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    # Already-numeric dtype
    if pd.api.types.is_numeric_dtype(series):
        return "id" if _looks_like_id(series, name, nrows) else "numeric"

    # Object / string
    if pd.api.types.is_object_dtype(series):
        # Time-of-day strings like "06:14"
        if _looks_like_time_only(series):
            return "time_of_day"

        # Date-like strings
        if _try_datetime(series):
            return "datetime"

        # Numeric-looking strings
        if _try_numeric_string(series):
            converted = pd.to_numeric(series, errors="coerce")
            return "id" if _looks_like_id(converted, name, nrows) else "numeric"

        # ID-like values
        if _looks_like_id(series, name, nrows):
            return "id"

        # Free text
        avg_len = s_notna.astype(str).str.len().mean()
        unique_ratio = nunique / max(nrows, 1)
        if avg_len > FREE_TEXT_AVG_LEN and unique_ratio > FREE_TEXT_UNIQUE_RATIO:
            return "free_text"

        return "categorical"

    return "unknown"


# --------------------------------------------------------------------------
# 4) Decide verdict + reason
# --------------------------------------------------------------------------
def decide_verdict(col_type: str, series: pd.Series, nrows: int):
    """
    Return (verdict, reason).
    verdict ∈ {"plot", "maybe", "skip"}.
    """
    null_pct = series.isna().mean() * 100
    nunique = series.nunique(dropna=True)

    if col_type == "empty":
        return "skip", "column is fully empty"
    if col_type == "constant":
        return "skip", "only one value (no variation)"
    if null_pct > NULL_SKIP_THRESHOLD:
        return "skip", f"too many missing values ({null_pct:.1f}%)"
    if col_type == "id":
        return "skip", "identifier (unique per row, not plot-friendly)"
    if col_type == "free_text":
        return "skip", "free text with high cardinality"

    if col_type == "categorical":
        if nunique <= CATEGORICAL_MAX_UNIQUE:
            return "plot", "categorical with manageable cardinality"
        if nunique <= CATEGORICAL_MAYBE_MAX:
            return "maybe", "high-cardinality categorical (top-N may work)"
        return "skip", f"too many unique values ({nunique})"

    if col_type == "numeric":
        if series.std(skipna=True) == 0:
            return "skip", "zero variance"
        return "plot", "numeric distribution"

    if col_type == "boolean":
        return "plot", "boolean splits the data in two"

    if col_type == "datetime":
        if nunique < 2:
            return "skip", "only one date"
        return "plot", "time series / trend over time"

    if col_type == "time_of_day":
        return "maybe", "time of day (hourly patterns possible)"

    return "maybe", "unknown type, deferring decision to the model"


# --------------------------------------------------------------------------
# 5) Main analyzer
# --------------------------------------------------------------------------
def analyze_columns_for_viz(df: pd.DataFrame) -> list:
    """
    Return a list of dicts, one per column:
    {
      "name", "type", "verdict",
      "nunique", "null_pct", "reason"
    }
    """
    nrows = len(df)
    results = []
    for name in df.columns:
        s = df[name]
        col_type = detect_column_type(s, name, nrows)
        verdict, reason = decide_verdict(col_type, s, nrows)
        results.append(
            {
                "name": name,
                "type": col_type,
                "verdict": verdict,
                "nunique": int(s.nunique(dropna=True)),
                "null_pct": round(s.isna().mean() * 100, 2),
                "reason": reason,
            }
        )
    return results


# --------------------------------------------------------------------------
# 6) Output for the model:  (name, verdict)  — only plot + maybe
# --------------------------------------------------------------------------
def get_model_input(analysis: list) -> list:
    """
    Return [(name, verdict), ...] for columns worth sending to the LLM.
    Skips are dropped.
    """
    return [(row["name"], row["verdict"]) for row in analysis if row["verdict"] != "skip"]


def build_model_payload(analysis: list) -> dict:
    """
    Compact payload to send to the LLM:
    {
      "columns_to_plot": {"date": "plot", "time": "maybe", ...},
      "skipped": [{"name": "card", "reason": "identifier"}, ...]
    }
    """
    plot_cols = {r["name"]: r["verdict"] for r in analysis if r["verdict"] != "skip"}
    skipped = [
        {"name": r["name"], "reason": r["reason"]} for r in analysis if r["verdict"] == "skip"
    ]
    return {"columns_to_plot": plot_cols, "skipped": skipped}


# --------------------------------------------------------------------------
# 7) Pretty printer for debugging
# --------------------------------------------------------------------------
def print_report(analysis: list):
    print("\n" + "=" * 90)
    print(f"{'COLUMN':<20}{'TYPE':<14}{'VERDICT':<9}{'NUNIQ':<8}{'NULL%':<7}REASON")
    print("-" * 90)
    for r in analysis:
        print(
            f"{r['name']:<20}{r['type']:<14}{r['verdict']:<9}"
            f"{r['nunique']:<8}{r['null_pct']:<7}{r['reason']}"
        )
    print("=" * 90 + "\n")


# --------------------------------------------------------------------------
# 8) Test / CLI
# --------------------------------------------------------------------------
if __name__ == "__main__":
    # path = sys.argv[1] if len(sys.argv) > 1 else "data.csv"
    DATASET_PATH = "data/coffee_sales.csv"
    df = load_dataset(DATASET_PATH)

    if df is not None:
        analysis = analyze_columns_for_viz(df)
        print_report(analysis)

        model_input = get_model_input(analysis)
        print(f"Columns to send to model ({len(model_input)} of {len(df.columns)}):")
        for name, verdict in model_input:
            print(f"  • {name:<20} → {verdict}")

        print(build_model_payload(analysis))
