import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent  # codeforces_data/


def main() -> None:
    xlsx_path = DATA_DIR / "question_description.xlsx"
    jsonl_path = DATA_DIR / "question_description.jsonl"

    if not xlsx_path.exists():
        raise FileNotFoundError(f"question_description.xlsx does not exist: {xlsx_path}")

    df = pd.read_excel(xlsx_path)

    with jsonl_path.open("w", encoding="utf-8") as f_out:
        for _, row in df.iterrows():
            obj = row.to_dict()
            f_out.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"Converted {xlsx_path.name} to JSONL: {jsonl_path.name}")


if __name__ == "__main__":
    main()

