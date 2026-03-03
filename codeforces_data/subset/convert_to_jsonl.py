import csv
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


TASK_FILES = [
    ("task1_data.csv", "task1_data.jsonl"),
    ("task2_data.csv", "task2_data.jsonl"),
    ("task3_data.csv", "task3_data.jsonl"),
]


def convert_csv_to_jsonl(csv_name: str, jsonl_name: str) -> None:
    csv_path = BASE_DIR / csv_name
    jsonl_path = BASE_DIR / jsonl_name

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file does not exist: {csv_path}")

    # Use DictReader row by row to preserve newlines in code fields
    with csv_path.open("r", encoding="utf-8", newline="") as f_in, jsonl_path.open(
        "w", encoding="utf-8"
    ) as f_out:
        reader = csv.DictReader(f_in)
        for row in reader:
            # Remove identity-related field
            row.pop("Who", None)
            # Write one JSON object per line, column names as keys
            json_line = json.dumps(row, ensure_ascii=False)
            f_out.write(json_line + "\n")


def main() -> None:
    for csv_name, jsonl_name in TASK_FILES:
        print(f"Converting {csv_name} -> {jsonl_name}")
        convert_csv_to_jsonl(csv_name, jsonl_name)
    print("All CSV files have been converted to JSONL.")


if __name__ == "__main__":
    main()

