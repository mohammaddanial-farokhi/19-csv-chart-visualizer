from dotenv import load_dotenv
from openai import OpenAI
import os
import re
import json
import pandas as pd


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


if __name__ == "__main__":
    DATASET_PATH = "data/coffee_sales.csv"

    check_gitignore()
    load_dataset(DATASET_PATH)
