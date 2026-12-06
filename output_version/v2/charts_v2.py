import os
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MultipleLocator

PATH = "data/coffee_sales.csv"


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


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.title.set_fontsize(14)
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(12)
    ax.yaxis.label.set_fontsize(12)
    ax.tick_params(axis="both", labelsize=10)


def generate_charts(path):
    out_dir = os.path.join("output_version", "v2")
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(path)

    # ---------------- date ----------------
    try:
        s = df["date"].dropna()
        d = pd.to_datetime(s, errors="coerce").dropna()
        if d.empty:
            raise ValueError("no valid dates")
        counts = d.dt.date.value_counts().sort_index()
        dates = pd.to_datetime([str(x) for x in counts.index])
        vals = counts.values.astype(float)

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = [plt.cm.tab10(0)] * len(dates)
        imax = int(np.argmax(vals))
        colors[imax] = plt.cm.tab10(3)
        ax.bar(dates, vals, color=colors, width=0.8)

        ax.set_title("Daily Record Counts")
        ax.set_xlabel("Date")
        ax.set_ylabel("Number of Records")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

        xmin, xmax = dates.min(), dates.max()
        pad = (xmax - xmin) * 0.05 if xmax > xmin else pd.Timedelta(days=1)
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(0, vals.max() * 1.05)
        ax.grid(True, which="major", alpha=0.4, linestyle="-")
        _style_axes(ax)
        _save_and_close(fig, "date", out_dir)
    except Exception as e:
        print(f"skip date: {e}")
        plt.close("all")

    # ---------------- time (aggregated to hour-of-day) ----------------
    try:
        s = df["time"].dropna()
        t = pd.to_datetime(s.astype(str), errors="coerce")
        if t.notna().sum() == 0:
            raise ValueError("could not parse times")
        hours = t.dt.hour.dropna()
        counts = hours.value_counts().sort_index()
        all_hours = pd.Series(0, index=range(24), dtype=float)
        all_hours.update(counts)

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = [plt.cm.tab10(0)] * 24
        imax = int(np.argmax(all_hours.values))
        colors[imax] = plt.cm.tab10(3)
        ax.bar(all_hours.index, all_hours.values, color=colors)

        ax.set_title("Records by Hour of Day")
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Number of Records")
        ax.set_xticks(range(0, 24))
        ax.yaxis.set_major_locator(MultipleLocator(5))
        ax.yaxis.set_minor_locator(MultipleLocator(2.5))
        ax.grid(True, which="major", alpha=0.4, linestyle="-")
        ax.grid(True, which="minor", alpha=0.2, linestyle="--")
        ax.set_ylim(0, all_hours.max() * 1.05)
        _style_axes(ax)
        _save_and_close(fig, "time", out_dir)
    except Exception as e:
        print(f"skip time: {e}")
        plt.close("all")

    # ---------------- cash_type ----------------
    try:
        s = df["cash_type"].dropna()
        vc = s.astype(str).value_counts()
        if vc.empty:
            raise ValueError("no data")

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = [plt.cm.Set2(i) for i in range(len(vc))]
        imax = int(np.argmax(vc.values))
        colors[imax] = plt.cm.tab10(3)
        ax.bar(vc.index, vc.values, color=colors)

        ax.set_title("Cash Type Distribution")
        ax.set_xlabel("Payment Method")
        ax.set_ylabel("Number of Transactions")
        ax.yaxis.set_major_locator(MultipleLocator(1000))
        ax.yaxis.set_minor_locator(MultipleLocator(500))
        ax.grid(True, which="major", alpha=0.4, linestyle="-")
        ax.grid(True, which="minor", alpha=0.2, linestyle="--")
        ax.set_ylim(0, vc.max() * 1.05)
        _style_axes(ax)
        _save_and_close(fig, "cash_type", out_dir)
    except Exception as e:
        print(f"skip cash_type: {e}")
        plt.close("all")

    # ---------------- price ----------------
    try:
        s = df["price"].dropna()
        vals = pd.to_numeric(s, errors="coerce").dropna()
        if vals.empty:
            raise ValueError("no numeric values")

        fig, ax = plt.subplots(figsize=(10, 6))
        n, bins, patches = ax.hist(
            vals, bins=50, color=plt.cm.tab10(0), edgecolor="white"
        )
        imax = int(np.argmax(n))
        patches[imax].set_facecolor(plt.cm.tab10(3))

        ax.set_title("Price Distribution")
        ax.set_xlabel("Price")
        ax.set_ylabel("Frequency")
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.xaxis.set_minor_locator(MultipleLocator(0.25))
        ax.grid(True, which="major", alpha=0.4, linestyle="-")
        ax.grid(True, which="minor", alpha=0.2, linestyle="--")
        ax.set_xlim(1.703, 4.109)
        ax.set_ylim(0, n.max() * 1.05)
        _style_axes(ax)
        _save_and_close(fig, "price", out_dir)
    except Exception as e:
        print(f"skip price: {e}")
        plt.close("all")

    # ---------------- coffee_name ----------------
    try:
        s = df["coffee_name"].dropna()
        vc = s.astype(str).value_counts()
        if vc.empty:
            raise ValueError("no data")

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = [plt.cm.Set2(i) for i in range(len(vc))]
        imax = int(np.argmax(vc.values))
        colors[imax] = plt.cm.tab10(3)
        ax.bar(vc.index, vc.values, color=colors)

        ax.set_title("Coffee Name Distribution")
        ax.set_xlabel("Coffee Type")
        ax.set_ylabel("Number of Sales")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        ax.yaxis.set_major_locator(MultipleLocator(200))
        ax.yaxis.set_minor_locator(MultipleLocator(100))
        ax.grid(True, which="major", alpha=0.4, linestyle="-")
        ax.grid(True, which="minor", alpha=0.2, linestyle="--")
        ax.set_ylim(0, vc.max() * 1.05)
        _style_axes(ax)
        _save_and_close(fig, "coffee_name", out_dir)
    except Exception as e:
        print(f"skip coffee_name: {e}")
        plt.close("all")


if __name__ == "__main__":
    generate_charts(PATH)