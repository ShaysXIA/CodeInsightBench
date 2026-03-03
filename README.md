# CodeInsightBench

## Overview

CodeInsightBench is a benchmark for evaluating the code understanding and reasoning capabilities of Large Language Models (LLMs). It focuses on real-world programming tasks derived from Codeforces submissions, including:

- Bug fix identification  
- Submission order reasoning  
- Time complexity comparison

It is designed to challenge LLMs with practical, logic-heavy tasks that require true code insight.

---

## Directory Structure
```bash
├── data/                   # Task JSONL files and question_description.jsonl
├── prompt_templates/       # Prompt templates for each task
├── src/                    # Core scripts for inference and evaluation
├── scripts.sh              # Quick run script
├── requirements.txt        # Python dependencies
└── README.md               # Main documentation
```

## Tasks
| Task ID | Task Name                  | Description                                                 |
| ------- | -------------------------- | ----------------------------------------------------------- |
| 1       | Code Fix Identification    | Given two code snippets, decide which one is correct        |
| 2       | Submission Order Reasoning | Predict the correct logical order of multiple submissions   |
| 3       | Time Complexity Comparison | Compare two code snippets and choose the more efficient one |

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Inference
```bash 
CUDA_VISIBLE_DEVICES=1 python src/RunTask.py \
  --task_id 1 \
  --model_source hf \
  --model_name /data/models/Qwen2.5-7B-Instruct \
  --option
```


### Evaluation
```bash 
CUDA_VISIBLE_DEVICES=1 python src/RunEval.py \
  --task_id 1 \
  --model_list Qwen2.5-7B-Instruct gpt-4o \
  --option
```

### Arguments Explanation
| Argument         | Description                                                                                                                                                                                             |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--task_id`      | ID of the task to run. Available options:<br>• `1`: Code Fix Identification<br>• `2`: Submission Order Reasoning<br>• `3`: Time Complexity Comparison                                                   |
| `--model_source` | Source of the model. Supported values:<br>• `hf`: Local or HuggingFace model<br>• `vllm`: vLLM engine<br>• `api`: Closed-source API models like OpenAI, Claude                                          |
| `--model_name`   | Name or path of the model:<br>• For `hf`/`vllm`: Local path or HuggingFace repo name (e.g., `Qwen/Qwen2.5-7B-Instruct`)<br>• For `api`: Model alias (e.g., `gpt-4o`, `claude-3-5-haiku`)                |
| `--option`       | Prompting strategy to apply. Supported values:<br>• `cot`: Chain-of-Thought prompting<br>• `fewshot`: Few-shot examples<br>• `cod`: Code-first explanation prompt<br>• `tot`: Tree-of-Thought reasoning |
| `--model_list`   | A space-separated list of model identifiers (for evaluation). Each entry can be a HuggingFace model name, local directory, or API alias as defined in `src/api_config.json`.                            |



### API Configuration

If you want to use models from `--model_source api` (e.g., OpenAI, Claude, Gemini), you need to provide your API credentials and endpoint information in the configuration file `(src/api_config.json)`:

### Example format:

```json
{
  "claude-3-5-haiku": {
    "api_key": "your_api_key",
    "base_url": "your_base_url",
    "model_name": "claude-3-5-haiku-20241022"
  }
}
```

## Dataset & Data Layout

- All benchmark data (including `task1_data.jsonl`, `task2_data.jsonl`, `task3_data.jsonl` and `question_description.jsonl`) is hosted on HuggingFace under the dataset repository `ShaysXIA/CodeInsightBench`. **This GitHub repo does not contain the data itself.**
- To run locally:
  - Create a `data/` directory at the project root.
  - Download `task1_data.jsonl`, `task2_data.jsonl`, `task3_data.jsonl`, and `question_description.jsonl` from the HuggingFace dataset and place them directly under `data/`.
  - `src/RunTask.py` will load `data/question_description.jsonl` and the three task JSONL files from `data/`.

The root `.gitignore` ignores **all** files under `data/`, as well as all outputs under `output/`, so no data files are committed to GitHub; only the evaluation code and prompt templates are version‑controlled here.




