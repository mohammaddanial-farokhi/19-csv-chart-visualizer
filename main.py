from dotenv import load_dotenv
from openai import OpenAI
import os
import re
import json
import pandas as pd
from utils.column_viz_analyzer import analyze_columns_for_viz, build_model_payload
import math
import base64
import subprocess
import sys


def check_gitignore():
    gitignore_path = ".gitignore"
    entry = ".env"

    if os.path.exists(gitignore_path):
        with open(gitignore_path, "r") as f:
            content = f.read()
        if entry in content:
            print(".env is already in .gitignore")
        else:
            with open(gitignore_path, "a") as f:
                f.write(f"\n{entry}\n")
            print(".env has been added to .gitignore")
    else:
        with open(gitignore_path, "w") as f:
            f.write(f"{entry}\n")
        print(".gitignore created and .env added to it")


def load_dataset(path):
    df = pd.read_csv(path)
    if (df is not None) and (not df.empty):
        print("Dataset loaded successfully.")
        print(df.head())
    else:
        print("Failed to load dataset.")

    return df


def create_propmt(payload, csv_path):
    prompt = f"""You are a data visualization expert.

Input: a CSV and a column analysis.

Rules:
- `columns_to_plot` lists columns to chart. `"plot"` = definitely chart it.
  `"maybe"` = your call — chart it only if a meaningful chart exists, otherwise ignore it.
- Pick the best chart type per column yourself (histogram, bar, pie, line, scatter, box, ...).
- Use ONLY: pandas, numpy, matplotlib. Set `matplotlib.use("Agg")`.
- Load the CSV from PATH inside the code. Do NOT modify or rewrite the CSV.
- Save each chart to `output_version/v1/<sanitized_column_name>.png` with dpi=120, bbox_inches="tight",
  then `plt.close()`. Create the `output_version/v1/` folder if missingbuild_reflection_prompt.
- Wrap each column's plotting in `try/except Exception as e` and print `skip <col>: <e>`.
  The script must NEVER crash because of a single bad column.
- Drop NaN before plotting. For high-cardinality categoricals, plot top 15 by count.
- Never call `plt.show()`.
- End with `if __name__ == "__main__": generate_charts(PATH)`.

PATH = "{csv_path}"

Payload:
{payload}

Return your answer *strictly* in this format:

<execute_python>
# valid python code here
</execute_python>

Do not add explanations, only the tags and the code.
"""
    return prompt


load_dotenv(".env")
API_KEY = os.environ.get("OPENAI_API_KEY")
BASE_URL = os.environ.get("OPENAI_BASE_URL")
if not API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set in .env")
_client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


SYSTEM_PROMPT = (
    "You are a data visualization expert. "
    "You MUST answer exactly in the requested format with <execute_python> tags. "
    "Never add explanations outside the tags."
)


def encode_image_b64(image_path):
    """Read an image file and return its base64 representation."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_schema_str(df):
    """Build a text schema from the dataframe for the reflection prompt."""
    lines = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        samples = df[col].dropna().head(2).tolist()
        lines.append(f"- {col} ({dtype}): e.g. {samples}")
    return "\n".join(lines)


def extract_execute_python(text):
    """Extract code body from <execute_python>...</execute_python>."""
    m = re.search(r"<execute_python>(.*?)</execute_python>", text or "", re.DOTALL)
    return m.group(1).strip() if m else ""


def detect_chart_type_from_code(code):
    """Guess chart type from matplotlib function calls in the code."""
    c = (code or "").lower()
    if "pie(" in c:
        return "pie"
    if "boxplot(" in c or ".box(" in c:
        return "box"
    if "scatter(" in c:
        return "scatter"
    if "hist(" in c:
        return "histogram"
    if "barh(" in c or "bar(" in c:
        return "bar"
    if "plot(" in c:
        return "line"
    return "bar"  # fallback


def find_chart_png(charts_dir, col_name):
    """Find the PNG file for a column, handling sanitization variations."""
    if not os.path.isdir(charts_dir):
        return None
    candidates = [
        f"{col_name}.png",
        f"{col_name.replace(' ', '_')}.png",
        f"{re.sub(r'[^A-Za-z0-9_]', '_', col_name)}.png",
        f"{col_name.lower()}.png",
    ]
    for c in candidates:
        p = os.path.join(charts_dir, c)
        if os.path.exists(p):
            return p
    col_lower = col_name.lower()
    for f in os.listdir(charts_dir):
        if f.endswith(".png") and col_lower in f.lower():
            return os.path.join(charts_dir, f)
    return None


def generate_output(MODEL_ID, prompt):
    response = _client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0,
        max_tokens=16000,
        timeout=300,
        extra_body={"reasoning": {"effort": "low"}},
    )

    choice = response.choices[0]
    print("=" * 40, "DEBUG")
    print("finish_reason:", choice.finish_reason)
    print("content      :", repr(choice.message.content))
    print("refusal      :", getattr(choice.message, "refusal", None))
    print("usage        :", response.usage)
    print("=" * 40)
    return choice.message.content


# ===================================================================
# Reflection
# ===================================================================
def nice_number(x):
    """Round to nearest 1/2/5 × 10^n — the standard 'nice tick' algorithm."""
    if x == 0:
        return 1.0
    exp = math.floor(math.log10(abs(x)))
    frac = x / (10**exp)
    if frac <= 1:
        nf = 1
    elif frac <= 2:
        nf = 2
    elif frac <= 5:
        nf = 5
    else:
        nf = 10
    return nf * (10**exp)


def compute_ticks(vmin, vmax, n_target: int = 6):
    """Return (major, minor) chosen for the actual data range."""
    rng = abs(vmax - vmin)
    if rng == 0:
        return (1.0, 0.5)
    major = nice_number(rng / n_target)
    return (major, major / 2)


def _suggest_granularity(span_days):
    if span_days > 730:
        return "year"
    if span_days > 180:
        return "month"
    if span_days > 30:
        return "week"
    return "day"


def auto_axis_hints(df, column_name, chart_type, column_type):
    """
    Compute exact axis hints from the data. No user input needed.
    Returns a dict describing X and Y ranges + tick intervals.
    """
    col = df[column_name].dropna()
    if len(col) == 0:
        return {}

    hints = {"chart_type": chart_type, "column_type": column_type}

    # ---------- CATEGORICAL / BOOLEAN / TIME-OF-DAY → Y is count ----------
    if chart_type in ("bar", "pie") or column_type in (
        "categorical",
        "boolean",
        "time_of_day",
    ):
        counts = col.value_counts()
        y_max = int(counts.max())
        y_maj, y_min = compute_ticks(0, y_max, n_target=6)
        hints["x"] = {
            "axis": "category",
            "n_categories": len(counts),
            "categories_sorted_desc": counts.index.tolist()[:15],
        }
        hints["y"] = {
            "axis": "count",
            "min": 0,
            "max": y_max,
            "major_tick": y_maj,
            "minor_tick": y_min,
        }

    # ---------- NUMERIC HISTOGRAM → X is value range ----------
    elif chart_type == "histogram" and column_type == "numeric":
        vmin, vmax = float(col.min()), float(col.max())
        x_maj, x_min = compute_ticks(vmin, vmax, n_target=8)
        hints["x"] = {
            "axis": "numeric",
            "min": vmin,
            "max": vmax,
            "major_tick": x_maj,
            "minor_tick": x_min,
            "suggested_bins": min(50, max(10, int(len(col) ** 0.5))),
        }
        hints["y"] = {"axis": "frequency"}  # depends on bins; let model handle

    # ---------- DATETIME LINE → X is time, aggregate granularity ----------
    elif chart_type == "line" and column_type == "datetime":
        dt = pd.to_datetime(col)
        span_days = (dt.max() - dt.min()).days
        hints["x"] = {
            "axis": "datetime",
            "min": dt.min().isoformat(),
            "max": dt.max().isoformat(),
            "span_days": span_days,
            "suggested_granularity": _suggest_granularity(span_days),
        }
        # Y is count per period (if aggregating) OR the value itself
        hints["y"] = {
            "axis": "count_or_value",
            "note": "aggregate first, then Y = count per period",
        }

    # ---------- NUMERIC BOX PLOT ----------
    elif chart_type == "box" and column_type == "numeric":
        vmin, vmax = float(col.min()), float(col.max())
        hints["value"] = {"min": vmin, "max": vmax}

    # ---------- NUMERIC LINE (e.g. value over index) ----------
    elif chart_type == "line" and column_type == "numeric":
        vmin, vmax = float(col.min()), float(col.max())
        y_maj, y_min = compute_ticks(vmin, vmax, n_target=6)
        hints["y"] = {
            "axis": "numeric",
            "min": vmin,
            "max": vmax,
            "major_tick": y_maj,
            "minor_tick": y_min,
        }

    # ---------- SCATTER ----------
    elif chart_type == "scatter":
        vmin, vmax = float(col.min()), float(col.max())
        x_maj, x_min = compute_ticks(vmin, vmax, n_target=8)
        hints["x"] = {
            "axis": "numeric",
            "min": vmin,
            "max": vmax,
            "major_tick": x_maj,
            "minor_tick": x_min,
        }

    return hints


def format_axis_hints(hints):
    """Convert the hints dict into clear instructions for the model."""
    if not hints:
        return "(no hints available)"

    lines = []

    x = hints.get("x", {})
    if x.get("axis") == "category":
        lines.append(f"X-AXIS (categorical, {x['n_categories']} categories):")
        lines.append(f"  - Bars are the categories, one bar per category.")
        lines.append(f"  - Order: descending by count (unless natural order like months).")
        if x["n_categories"] > 6:
            lines.append(f"  - Rotate X labels: rotation=45, ha='right'.")
    elif x.get("axis") == "numeric":
        lines.append(f"X-AXIS (numeric):")
        lines.append(f"  - Data range: [{x['min']:.4g}, {x['max']:.4g}]")
        lines.append(f"  - Major tick interval: {x['major_tick']:g}")
        lines.append(f"  - Minor tick interval: {x['minor_tick']:g}")
        lines.append(
            f"  - Axis limits: [{x['min'] - 0.05*(x['max']-x['min']):.4g}, "
            f"{x['max'] + 0.05*(x['max']-x['min']):.4g}]"
        )
        if "suggested_bins" in x:
            lines.append(f"  - Histogram bins: {x['suggested_bins']}")
    elif x.get("axis") == "datetime":
        lines.append(f"X-AXIS (datetime):")
        lines.append(f"  - Range: {x['min']} → {x['max']} (span {x['span_days']} days)")
        lines.append(f"  - AGGREGATE the data to '{x['suggested_granularity']}' granularity.")
        lines.append(f"  - Date format: use MonthLocator + DateFormatter.")

    y = hints.get("y", {})
    if y.get("axis") == "count":
        lines.append(f"Y-AXIS (count):")
        lines.append(f"  - Range: [0, {y['max']}]")
        lines.append(f"  - Major tick interval: {y['major_tick']:g} (labeled)")
        lines.append(f"  - Minor tick interval: {y['minor_tick']:g} (lines only)")
    elif y.get("axis") == "numeric":
        lines.append(f"Y-AXIS (numeric):")
        lines.append(f"  - Range: [{y['min']:.4g}, {y['max']:.4g}]")
        lines.append(f"  - Major tick interval: {y['major_tick']:g}")
        lines.append(f"  - Minor tick interval: {y['minor_tick']:g}")
    elif y.get("axis") == "count_or_value":
        lines.append(
            f"Y-AXIS: after aggregation, Y = count per {x.get('suggested_granularity','period')}."
        )
        lines.append(
            f"  - Compute count range AFTER aggregation, then set major/minor ticks accordingly."
        )

    v = hints.get("value", {})
    if v:
        lines.append(f"VALUE (for box plot):")
        lines.append(f"  - Range: [{v['min']:.4g}, {v['max']:.4g}]")

    return "\n".join(lines)


def reflect_all(
    df,
    charts_info,
    original_code,
    csv_path,
    model_name,
    schema_str="",
    allow_chart_type_change=True,
):
    # hints (بدون تغییر)
    for ci in charts_info:
        hints = auto_axis_hints(df, ci["name"], ci["chart_type"], ci["column_type"])
        ci["hints_text"] = format_axis_hints(hints)

    prompt = build_multi_reflection_prompt(
        original_code=original_code,
        schema_str=schema_str,
        charts_info=charts_info,
        allow_chart_type_change=allow_chart_type_change,
    )

    # --- ساخت content با تصاویر ---
    content_with_images = [{"type": "text", "text": prompt}]
    for ci in charts_info:
        try:
            b64 = encode_image_b64(ci["png_path"])
            content_with_images.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{b64}",
                        "detail": "low",  # ← حجم رو خیلی کم می‌کنه
                    },
                }
            )
        except Exception as e:
            print(f"[WARN] cannot encode {ci['name']}: {e}")

    # --- تلاش با تصاویر + retry کوتاه برای 503 ---
    resp = None
    vision_error = None
    for attempt in range(2):  # ۲ بار تلاش برای 503
        try:
            print(f"[reflect_all] vision attempt {attempt + 1}/2 ...")
            resp = _client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": content_with_images}],
                temperature=0,
                max_tokens=16000,
                timeout=300,
                extra_body={"reasoning": {"effort": "low"}},
            )
            print("[reflect_all] vision OK")
            break
        except Exception as e:
            vision_error = e
            err_str = str(e).lower()
            # 401/403 → مشکل auth، fallback هم جواب نمی‌ده
            if "401" in err_str or "403" in err_str or "authentication" in err_str:
                raise
            # 503/500 → transient، یک بار دیگه هم امتحان کن
            if "503" in err_str or "500" in err_str or "unavailable" in err_str:
                if attempt == 0:
                    import time

                    print(f"[reflect_all] {type(e).__name__}: retrying in 3s...")
                    time.sleep(3)
                    continue
            # بقیه‌ی خطاها → برو به fallback
            break

    # --- fallback: text-only ---
    if resp is None:
        print(f"[reflect_all] vision failed ({type(vision_error).__name__}: {vision_error})")
        print(f"[reflect_all] falling back to text-only")
        resp = _client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            temperature=0,
            max_tokens=16000,
            timeout=300,
            extra_body={"reasoning": {"effort": "low"}},
        )

    # --- parse (بدون تغییر) ---
    choice = resp.choices[0]
    text = choice.message.content or ""
    print(f"[REFLECT_ALL] finish={choice.finish_reason} tokens={resp.usage.completion_tokens}")
    if not text:
        return "", ""

    feedback = ""
    lines = text.strip().splitlines()
    if lines:
        try:
            feedback = json.loads(lines[0]).get("feedback", "")
        except Exception:
            pass

    m = re.search(r"<execute_python>(.*?)</execute_python>", text, re.DOTALL)
    return feedback, (m.group(1).strip() if m else "")


def build_multi_reflection_prompt(
    original_code,
    schema_str,
    charts_info,
    allow_chart_type_change=True,
):
    hints_sections = []
    for i, ci in enumerate(charts_info, 1):
        hints_sections.append(f"""
### Column: {ci['name']}  (image #{i})
- chart_type: {ci['chart_type']}
- column_type: {ci['column_type']}
{ci['hints_text']}
""")
    hints_block = "\n".join(hints_sections)

    return f"""You are a senior matplotlib engineer. Improve the given multi-chart script.

=== ORIGINAL v1 CODE (produces ALL charts) ===
{original_code}

=== DATASET SCHEMA ===
{schema_str}

=== CHART IMAGES ===
You will receive {len(charts_info)} images in this exact order:
{chr(10).join(f"  Image #{i}: column '{ci['name']}'" for i, ci in enumerate(charts_info, 1))}

=== AXIS HINTS PER COLUMN (COMPUTED FROM DATA — USE EXACT VALUES) ===
{hints_block}

=== NOTE ON INPUT ===
You may or may not see the chart images. If images are NOT available,
rely ONLY on:
- The original v1 code (shows what was plotted).
- The AXIS HINTS block (exact tick intervals, aggregation, ranges).
- The RULES in this prompt.
Apply all hints with exact values regardless of image availability.

=== HARD RULES ===
- Your refined code MUST reproduce ALL {len(charts_info)} charts in ONE script.
- Each chart saves to `output_version/v2/<sanitized_column_name>.png`.
  Create the folder if missing: `os.makedirs("output_version/v2", exist_ok=True)`.
- For each axis with a major_tick/minor_tick given: use MultipleLocator with
  those EXACT values. Major ticks labeled + solid grid (alpha=0.4);
  minor ticks unlabeled + dashed grid (alpha=0.2).
- For datetime axes: aggregate to the suggested granularity BEFORE plotting.
- Set explicit axis limits with 5% padding around data range.
- Ensure X/Y labels describe the data, not the column name.
- Wrap each chart in try/except; print "skip <col>: <e>" on failure. Never crash.

=== STYLE RULES ===
- Palette: tab10 / Set2 / viridis (NOT default blue).
- figsize=(10, 6). Hide top/right spines.
- Title 14 bold, axis labels 12, ticks 10. plt.tight_layout().
- Highlight the max bar/point if clearly visible.

{"" if not allow_chart_type_change else '''
=== CHART TYPE RE-EVALUATION ===
If a chart type is FUNDAMENTALLY WRONG, switch it (e.g. histogram→box for
continuous, histogram→bar for cyclical, pie→bar if > 6 categories,
vertical→horizontal for long labels). Mention changes in the feedback.
'''}

=== OUTPUT FORMAT (STRICT) ===
Line 1: JSON: {{"feedback": "..."}}
Blank line.
<execute_python>
# complete multi-chart script, saves to output_version/v2/
</execute_python>

=== CONSTRAINTS ===
- Only pandas, numpy, matplotlib. No seaborn.
- Script loads CSV from PATH (define PATH at top). Do NOT hardcode data.
- matplotlib.use("Agg") at top.
- Include ALL imports.
- plt.close() after each chart. Never plt.show().
- End with: if __name__ == "__main__": generate_charts(PATH)
- No prose outside the two parts.
"""


def _all_pngs_exist(folder, expected_names):
    """True if every expected column has a PNG in folder."""
    if not os.path.isdir(folder):
        return False
    existing = set(f.lower() for f in os.listdir(folder) if f.endswith(".png"))
    for name in expected_names:
        # هم name.png هم name_با_underscore.png
        candidates = {
            f"{name}.png".lower(),
            f"{re.sub(r'[^0-9A-Za-z_]+', '_', name)}.png".lower(),
        }
        if not (candidates & existing):
            return False
    return True


def _read_script(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _run_script(path):
    """Run a generated script and return (ok, stdout, stderr)."""
    result = subprocess.run([sys.executable, path], capture_output=True, text=True)
    return (result.returncode == 0, result.stdout, result.stderr)


if __name__ == "__main__":

    DATASET_PATH = "data/coffee_sales.csv"
    MODEL_ID = "arad/model-d2b260a8dd035d4735facc72219f20f8"  # deepseek v4.1 flash 1017

    V1_DIR = "output_version/v1"
    V2_DIR = "output_version/v2"

    FORCE_V1 = "--force-v1" in sys.argv
    FORCE_V2 = "--force-v2" in sys.argv

    check_gitignore()
    df = load_dataset(DATASET_PATH)
    if df is None or df.empty:
        raise SystemExit("Failed to load dataset")

    os.makedirs(V1_DIR, exist_ok=True)
    os.makedirs(V2_DIR, exist_ok=True)

    analysis = analyze_columns_for_viz(df)
    payload = build_model_payload(analysis)
    analysis_type_map = {a["name"]: a["type"] for a in analysis}
    expected_cols = list(payload["columns_to_plot"].keys())
    schema_str = build_schema_str(df)

    v1_script_path = os.path.join(V1_DIR, "charts_v1.py")
    v2_script_path = os.path.join(V2_DIR, "charts_v2.py")

    # ============================================================
    # V1 — cache: script exists AND all PNGs exist
    # ============================================================
    v1_ready = (
        not FORCE_V1
        and os.path.exists(v1_script_path)
        and _all_pngs_exist(V1_DIR, expected_cols)
    )

    if v1_ready:
        print("\n" + "=" * 60)
        print(f"V1: reuse existing ({len(expected_cols)} charts) at {V1_DIR}/")
        print("     (use --force-v1 to regenerate)")
        print("=" * 60)
        v1_code = _read_script(v1_script_path)
    else:
        print("\n" + "=" * 60 + "\nV1: generating charts\n" + "=" * 60)
        prompt = create_propmt(payload, DATASET_PATH)
        raw = generate_output(MODEL_ID, prompt)

        v1_code = extract_execute_python(raw)
        if not v1_code:
            raise SystemExit("v1: no <execute_python> block")

        with open(v1_script_path, "w", encoding="utf-8") as f:
            f.write(v1_code)

        ok, out, err = _run_script(v1_script_path)
        print("--- v1 stdout ---\n", out)
        if not ok:
            print("--- v1 stderr ---\n", err)
            raise SystemExit("v1 execution failed")

        missing = [c for c in expected_cols if not _all_pngs_exist(V1_DIR, [c])]
        if missing:
            print(f"[WARN] v1 did not produce PNGs for: {missing}")

    # collect v1 chart info for reflection
    charts_info = []
    for col in expected_cols:
        png = find_chart_png(V1_DIR, col)
        if png:
            charts_info.append(
                {
                    "name": col,
                    "png_path": png,
                    "chart_type": detect_chart_type_from_code(v1_code),
                    "column_type": analysis_type_map.get(col, "unknown"),
                }
            )
    if not charts_info:
        raise SystemExit("v1: no PNG found — cannot proceed to v2")
    print(f"v1 charts found: {[c['name'] for c in charts_info]}")

    # ============================================================
    # V2 — cache: script exists AND all PNGs exist
    # ============================================================
    v2_ready = (
        not FORCE_V2
        and os.path.exists(v2_script_path)
        and _all_pngs_exist(V2_DIR, [c["name"] for c in charts_info])
    )

    if v2_ready:
        print("\n" + "=" * 60)
        print(f"V2: reuse existing ({len(charts_info)} charts) at {V2_DIR}/")
        print("     (use --force-v2 to regenerate)")
        print("=" * 60)
    else:
        print("\n" + "=" * 60 + "\nV2: reflecting on all charts\n" + "=" * 60)
        feedback, v2_code = reflect_all(
            df=df,
            charts_info=charts_info,
            original_code=v1_code,
            csv_path=DATASET_PATH,
            model_name=MODEL_ID,
            schema_str=schema_str,
        )
        print("Feedback:", feedback or "(empty)")

        if not v2_code:
            print("[WARN] v2 returned no code — skipping")
        else:
            with open(v2_script_path, "w", encoding="utf-8") as f:
                f.write(v2_code)

            ok, out, err = _run_script(v2_script_path)
            print("--- v2 stdout ---\n", out)
            if not ok:
                print("--- v2 stderr ---\n", err)

    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 60)
    print("DONE")
    print(f"  v1: {V1_DIR}/  ({len(os.listdir(V1_DIR))} files)")
    print(
        f"  v2: {V2_DIR}/  ({len(os.listdir(V2_DIR)) if os.path.isdir(V2_DIR) else 0} files)"
    )
    print("Flags: --force-v1, --force-v2")
    print("=" * 60)
