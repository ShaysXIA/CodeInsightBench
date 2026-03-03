import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent  # codeforces_data/


def build_question_descriptions() -> pd.DataFrame:
    """Build question_description table automatically from the three task CSV files."""
    task_files = [
        (1, DATA_DIR / "subset" / "task1_data.csv"),
        (2, DATA_DIR / "subset" / "task2_data.csv"),
        (3, DATA_DIR / "subset" / "task3_data.csv"),
    ]

    records = {}

    for task_id, path in task_files:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for problem in df["Problem"].unique():
            if problem in records:
                continue
            if task_id == 1:
                question = (
                    f"You are given two code submissions (code1 and code2) for the "
                    f"Codeforces problem {problem}. Decide which submission is correct."
                )
                example = (
                    "Example: If code1 compiles and returns the expected outputs on all "
                    "test cases while code2 fails on some tests, then code1 is correct."
                )
            elif task_id == 2:
                question = (
                    f"You are given multiple submissions for the Codeforces problem {problem} "
                    "in a random order. Recover the true chronological submission order "
                    "from earliest to latest based on their content and behavior."
                )
                example = (
                    "Example: If one submission clearly fixes the bug from a previous "
                    "attempt, then the bug-fixing submission should appear later in the order."
                )
            else:  # task_id == 3
                question = (
                    f"You are given two implementations (code1 and code2) for the "
                    f"Codeforces problem {problem}. Compare their time complexity and "
                    "decide which one is more efficient, or if they are roughly the same."
                )
                example = (
                    "Example: An O(n log n) solution should be considered more efficient "
                    "than an O(n^2) solution on large inputs."
                )

            records[problem] = {
                "question_id": problem,
                "question": question,
                "example": example,
            }

    df_out = pd.DataFrame(list(records.values()))
    return df_out


def main() -> None:
    df = build_question_descriptions()

    jsonl_path = DATA_DIR / "question_description.jsonl"
    xlsx_path = DATA_DIR / "question_description.xlsx"

    # Write JSONL
    with jsonl_path.open("w", encoding="utf-8") as f_out:
        for _, row in df.iterrows():
            obj = row.to_dict()
            f_out.write(json.dumps(obj, ensure_ascii=False) + "\n")

    # Write Excel
    df.to_excel(xlsx_path, index=False)

    print(f"Generated {jsonl_path} and {xlsx_path} with {len(df)} question entries.")


if __name__ == "__main__":
    main()

