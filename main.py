from dotenv import load_dotenv
from openai import OpenAI
import os
import re
import json
import pandas as pd
from utils.column_viz_analyzer import analyze_columns_for_viz, build_model_payload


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
- Save each chart to `charts/<sanitized_column_name>.png` with dpi=120, bbox_inches="tight",
  then `plt.close()`. Create the `charts/` folder if missing.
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


if __name__ == "__main__":
    DATASET_PATH = "data/coffee_sales.csv"
    MODEL_ID = "arad/model-d2b260a8dd035d4735facc72219f20f8"

    check_gitignore()
    df = load_dataset(DATASET_PATH)

    analysis = analyze_columns_for_viz(df)
    payload = build_model_payload(analysis)

    prompt = create_propmt(payload, DATASET_PATH)
    response = generate_output(MODEL_ID, prompt)
    print(response)
