import os
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _sanitize(name):
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_")
    return safe or "column"


def _save_and_close(fig, col, out_dir):
    fig.tight_layout()
    fig.savefig(
        os.path.join(out_dir, _sanitize(col) + ".png"),
        dpi=120,
        bbox_inches="tight",
    )
    plt.close(fig)


def generate_charts(path):
    out_dir = os.path.join("output_version", "v1")
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(path)

    columns_to_plot = {
        "date": "plot",
        "time": "maybe",
        "cash_type": "plot",
        "price": "plot",
        "coffee_name": "plot",
    }

    for col, decision in columns_to_plot.items():
        if decision not in ("plot", "maybe"):
            continue

        try:
            if col not in df.columns:
                print(f"skip {col}: column not found")
                continue

            s = df[col].dropna()
            if s.empty:
                print(f"skip {col}: no data")
                continue

            fig = None

            if col == "date":
                d = pd.to_datetime(s, errors="coerce").dropna()
                if d.empty:
                    print(f"skip {col}: could not parse dates")
                    continue
                counts = d.dt.date.value_counts().sort_index()
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.plot([str(x) for x in counts.index], counts.values, marker="o")
                ax.set_title("Records by date")
                ax.set_xlabel("date")
                ax.set_ylabel("count")
                ax.tick_params(axis="x", rotation=45)

            elif col == "time":
                t = pd.to_datetime(s.astype(str), errors="coerce")
                if t.notna().sum() == 0:
                    vc = s.astype(str).value_counts().head(15)
                    if len(vc) < 2:
                        print(f"skip {col}: not enough distinct values")
                        continue
                    fig, ax = plt.subplots(figsize=(10, 4))
                    vc.plot(kind="bar", ax=ax)
                    ax.set_title("Top time values")
                    ax.set_xlabel("time")
                    ax.set_ylabel("count")
                else:
                    hours = t.dt.hour.dropna()
                    if hours.empty:
                        print(f"skip {col}: no valid hours")
                        continue
                    counts = hours.value_counts().sort_index()
                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.bar(counts.index.astype(int), counts.values)
                    ax.set_title("Records by hour")
                    ax.set_xlabel("hour")
                    ax.set_ylabel("count")
                    ax.set_xticks(range(0, 24))

            elif col == "cash_type":
                vc = s.astype(str).value_counts()
                fig, ax = plt.subplots(figsize=(6, 4))
                vc.plot(kind="bar", ax=ax)
                ax.set_title("Cash type distribution")
                ax.set_xlabel("cash_type")
                ax.set_ylabel("count")

            elif col == "price":
                vals = pd.to_numeric(s, errors="coerce").dropna()
                if vals.empty:
                    print(f"skip {col}: no numeric values")
                    continue
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.hist(vals, bins=30)
                ax.set_title("Price distribution")
                ax.set_xlabel("price")
                ax.set_ylabel("frequency")

            elif col == "coffee_name":
                vc = s.astype(str).value_counts().head(15)
                if len(vc) < 2:
                    print(f"skip {col}: not enough distinct values")
                    continue
                fig, ax = plt.subplots(figsize=(10, 5))
                vc.plot(kind="bar", ax=ax)
                ax.set_title("Top coffee names")
                ax.set_xlabel("coffee_name")
                ax.set_ylabel("count")

            else:
                if pd.api.types.is_numeric_dtype(s):
                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.hist(s, bins=30)
                    ax.set_title(f"{col} distribution")
                    ax.set_xlabel(col)
                    ax.set_ylabel("frequency")
                else:
                    vc = s.astype(str).value_counts().head(15)
                    if len(vc) < 2:
                        print(f"skip {col}: not enough distinct values")
                        continue
                    fig, ax = plt.subplots(figsize=(10, 5))
                    vc.plot(kind="bar", ax=ax)
                    ax.set_title(f"Top {col} values")
                    ax.set_xlabel(col)
                    ax.set_ylabel("count")

            if fig is None:
                continue

            _save_and_close(fig, col, out_dir)

        except Exception as e:
            print(f"skip {col}: {e}")
            plt.close("all")


if __name__ == "__main__":
    PATH = "data/coffee_sales.csv"
    generate_charts(PATH)