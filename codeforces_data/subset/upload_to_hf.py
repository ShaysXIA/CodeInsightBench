from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    """
    Upload all files in the current directory to the HuggingFace dataset
    repository ShaysXIA/CodeInsightBench.

    Before running, make sure that:
    - huggingface_hub is installed:  pip install huggingface_hub
    - You have logged in or set HF_TOKEN in the environment with write
      permission to the target repository.
    """
    repo_id = "ShaysXIA/CodeInsightBench"
    folder_path = Path(__file__).resolve().parent

    api = HfApi()
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(folder_path),
    )


if __name__ == "__main__":
    main()

