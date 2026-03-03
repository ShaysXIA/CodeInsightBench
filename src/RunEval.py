#%%
import re
import os
import json
import argparse
import pandas as pd
from ModelCaller import ModelCaller
from Evaluator import Task1Evaluator, Task2Evaluator, Task3Evaluator
from collections import defaultdict
from utils import extract_clean_model_name


#%%
def evaluate_by_language(all_lang_summaries):

    lang_df = pd.DataFrame(all_lang_summaries)
    # print(f"{lang_df=}")
    lang_df = lang_df[['Type', 'model_name', 'Language', 'Total', 'Correct', 'Accuracy']]
    lang_df = lang_df.sort_values(by=['Language', 'Type', 'Accuracy'], ascending=[True, True, False], ignore_index=True)    
    
    lang_overall = lang_df.groupby('Language').agg(
        Total=('Total', 'sum'),
        Correct=('Correct', 'sum')
    ).reset_index()
    lang_overall['Accuracy'] = (lang_overall['Correct'] / lang_overall['Total']).round(4)

    return lang_df,lang_overall
    


def run_single_evaluation(project_dir,task_id,model_name, eval_dir, model_call_output_dir,task_evaluator,option=None):
    
    # model output json
    if option is not None:
        file_name = os.path.join(model_call_output_dir, f"task{task_id}/{model_name}-{option}.json")
    else:
        file_name = os.path.join(model_call_output_dir, f"task{task_id}/{model_name}.json")
        
    # print(f"{file_name=}")
    # eval result json
    # save_dir = os.path.join(eval_dir,f"task{task_id}")
    
    try:
        with open(file_name, "r", encoding="utf-8") as f:
            task_predictions = json.load(f)
    except FileNotFoundError:
        print(f"[Warning] File not found: {file_name}")
        return {}

    # TaskEvaluator = {
    #     1: Task1Evaluator(project_dir,save_dir),
    #     2: Task2Evaluator(save_dir),
    #     3: Task3Evaluator(save_dir)
    # }
    # task_evaluator = TaskEvaluator[task_id]
    
    # save_path = os.path.join(eval_dir, f"task{task_id}")
    os.makedirs(os.path.join(eval_dir, f"task{task_id}"), exist_ok=True)
    
    if option:
        save_path = f"{model_name}-{option}.json"
    else:
        save_path = f"{model_name}.json"
        
    Task_metrics,Lang_summary = task_evaluator.evaluate(task_predictions, save_name = save_path)    
    del Task_metrics['results']
    
    return Task_metrics,Lang_summary


def run_all_evaluations(model_list, task_id,option=None):
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_call_output_dir = os.path.join(project_dir, "output/model_call_output")
    
    eval_dir = os.path.join(project_dir, "output/eval_result")
    os.makedirs(eval_dir, exist_ok=True)   
    
    csv_dir = os.path.join(eval_dir, "csv")    
    os.makedirs(csv_dir, exist_ok=True)    
    
    save_dir = os.path.join(eval_dir,f"task{task_id}")
    
    # model_type 
    model_type_path = os.path.join(project_dir, "model_type.csv")
    model_type_dict = {}
    type_df = pd.read_csv(model_type_path)
    model_type_dict = dict(zip(type_df['model_name'], type_df['Type']))
    model_name_dict = dict(zip(type_df['model_name'], type_df['model_name_norm']))
                
    all_results = []
    all_lang_summaries = []
    
    TaskEvaluator = {
        1: Task1Evaluator(project_dir,save_dir),
        2: Task2Evaluator(project_dir,save_dir),
        3: Task3Evaluator(project_dir,save_dir)
    }    
    task_evaluator = TaskEvaluator[task_id]
    # print(f"{task_id=},{task_evaluator=}")
    
    for model_name in model_list:
        # model = model_name.replace('/', '_')
        model = extract_clean_model_name(model_name)
        print(f"Evaluating model: {model} (task{task_id})")
        
        metrics, lang_summary = run_single_evaluation(project_dir,task_id, model, eval_dir, model_call_output_dir,task_evaluator,option=option)
        
        model_type = model_type_dict.get(model, "Unknown")
        
        # metrics["model_name"] = model_name_dict.get(normalized_name, "Unknown") ##
        metrics["model_name"] = model
        metrics["Type"] = model_type
        all_results.append(metrics)                
                
        for lang_item in lang_summary:
            # lang_item["model_name"] = model_name_dict.get(normalized_name, "Unknown")
            lang_item["model_name"] = model
            lang_item["Type"] = model_type
        all_lang_summaries.extend(lang_summary)        
        
    # Convert to DataFrame and save
    df = pd.DataFrame(all_results)
    cols = ['Type','model_name'] + [col for col in df.columns if col not in ['model_name', 'Type']]
    df = df[cols]
    # df = df.sort_values(by='accuracy',ascending=False)
    df = df.sort_values(by=['Type', 'accuracy'], ascending=[True, False],ignore_index=True)
    csv_name = os.path.join(csv_dir, f"task{task_id}_model_comparison.csv")
    
    df.to_csv(csv_name, index=False)
    
    print(f"\nComparison table saved to: {csv_name}")
    print(df)
    
    # lang_df = pd.DataFrame(all_lang_summaries)
    # lang_df = lang_df[['Type', 'model_name', 'Language', 'Total', 'Correct', 'Accuracy']]
    # lang_df = lang_df.sort_values(by=['Language', 'Type', 'Accuracy'], ascending=[True, True, False], ignore_index=True)    
    # lang_csv_name = os.path.join(csv_dir, f"task{task_id}_model_language_summary.csv")
    
    lang_df,lang_overall = evaluate_by_language(all_lang_summaries)
    lang_df = lang_df.sort_values(by=['Type', 'model_name', 'Accuracy'], ascending=[True, True, False], ignore_index=True)
    lang_overall = lang_overall.sort_values(by='Accuracy', ascending=False, ignore_index=True)
    
    lang_df.to_csv(os.path.join(csv_dir, f"task{task_id}_summary_language_model.csv"), index=False)
    lang_overall.to_csv(os.path.join(csv_dir, f"task{task_id}_summary_language.csv"), index=False)
    
    
    
def generate_model_problem_accuracy_table(model_list, task_id):
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    eval_result_dir = os.path.join(project_dir, f"output/eval_result/task{task_id}")

    all_entries = []

    for model_name in model_list:
        model = model_name.replace("/", "_")
        eval_file = os.path.join(eval_result_dir, f"task{task_id}_eval_results_{model}.json")
        if not os.path.exists(eval_file):
            print(f"[Skip] Missing eval file: {eval_file}")
            continue
        
        with open(eval_file, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
            for item in eval_data.get("results", []):
                all_entries.append({
                    "model": model_name,
                    "problem": item["Problem"],
                    "correct": item["correct"]
                })

    # 统计每个模型在每道题上的准确率
    stats = defaultdict(lambda: defaultdict(lambda: {"total": 0, "correct": 0}))
    for entry in all_entries:
        model = entry["model"]
        problem = entry["problem"]
        stats[model][problem]["total"] += 1
        if entry["correct"]:
            stats[model][problem]["correct"] += 1

    # 构造 DataFrame
    data = {}
    for model in stats:
        row = {}
        for problem in stats[model]:
            total = stats[model][problem]["total"]
            correct = stats[model][problem]["correct"]
            acc = round(correct / total, 4) if total > 0 else None
            row[problem] = acc
        data[model] = row

    df = pd.DataFrame.from_dict(data, orient="index").sort_index()
    df = df[sorted(df.columns)].T  # 题号排序
    save_path = os.path.join(eval_result_dir, "csv", f"task{task_id}_accuracy_by_problem.csv")
    df.to_csv(save_path)
    print(f"Saved model × problem accuracy table to {save_path}")
    print(df.round(2))
    


def evaluate_by_version_count(model_list, task_id):
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    eval_dir = os.path.join(project_dir, "output/eval_result")
    csv_dir = os.path.join(eval_dir, "csv")
    os.makedirs(csv_dir, exist_ok=True)
    
    type_df = pd.read_csv(os.path.join(project_dir,"model_type.csv"))
    model_name_dict = dict(zip(type_df['model_name'], type_df['model_name_norm']))
    
    all_version_stats = []

    for model_name in model_list:
        model = extract_clean_model_name(model_name)
        # model = model_name.replace('/', '_')
        # result_path = os.path.join(eval_dir, f"task{task_id}_eval_results_{model}.json")

        result_path = os.path.join(eval_dir, f"task{task_id}/{model}.json")
        if not os.path.exists(result_path):
            print(f"[Warning] Missing result file: {result_path}")
            continue

        with open(result_path, "r", encoding="utf-8") as f:
            result_data = json.load(f)

        version_stat = {}
        for item in result_data["results"]:
            input_order = item.get("input_random_order", [])
            version_count = len(input_order)  # 核心：用 list 长度作为版本数
            # if task_id == 2:
            #     correct = item["is_correct"]
            # else:
            correct = item["correct"]

            if version_count not in version_stat:
                version_stat[version_count] = {"correct": 0, "total": 0}
            version_stat[version_count]["total"] += 1
            version_stat[version_count]["correct"] += int(correct)

        for count, stat in version_stat.items():
            acc = stat["correct"] / stat["total"] if stat["total"] > 0 else 0.0
            all_version_stats.append({
                "model_name": model,
                "version_count": count,
                "accuracy": round(acc, 4),
                "total": stat["total"],
                "correct": stat["correct"]
            })

    # 转换为 DataFrame 并排序
    df = pd.DataFrame(all_version_stats)
    df = df.sort_values(by=["version_count", "accuracy"], ascending=[True, False])

    # 保存到 CSV
    out_path = os.path.join(csv_dir, f"task{task_id}_model_version_comparison.csv")
    df.to_csv(out_path, index=False)
    print(f"\n Version-level accuracy saved to: {out_path}")
    # print(df)

    return df

def task_summary():
    # Define paths
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_dir = os.path.join(project_dir, "output/eval_result/csv")
    
    # List of required files
    required_files = [
        "task1_model_comparison.csv",
        "task2_model_comparison.csv",
        "task3_model_comparison.csv"
    ]
    
    # Check if all files exist
    file_paths = [os.path.join(csv_dir, f) for f in required_files]
    if not all(os.path.exists(fp) for fp in file_paths):
        print("Warning: Not all required CSV files exist. Skipping task summary.")
        return
    
    try:
        # Read and process each dataframe
        dfs = {
            1: pd.read_csv(file_paths[0]),
            2: pd.read_csv(file_paths[1]),
            3: pd.read_csv(file_paths[2])
        }
        
        # Extract and preserve the 'Type' column from the first task
        type_column = dfs[1][['model_name', 'Type']].copy()
        
        # Rename columns for each task
        dfs[1] = dfs[1].rename(columns={
            'accuracy': 'task1_accuracy',
            'avg_cross_entropy': 'task1_avg_cross_entropy'
        }).drop(columns=['Type', 'total', 'correct'])
        
        dfs[2] = dfs[2].rename(columns={
            'accuracy': 'task2_accuracy',
            'avg_pairwise_accuracy': 'task2_avg_pairwise_accuracy'
        }).drop(columns=['Type', 'total', 'correct'])
        
        dfs[3] = dfs[3].rename(columns={
            'accuracy': 'task3_accuracy'
        }).drop(columns=['Type', 'total', 'correct'])
        
        # Merge dataframes sequentially
        merged_df = dfs[1].merge(dfs[2], on='model_name', how='outer') \
                         .merge(dfs[3], on='model_name', how='outer') \
                         .sort_values('task2_accuracy', ascending=False) \
                         .reset_index(drop=True)
        
        # Add the Type column back as the first column
        merged_df = type_column.merge(merged_df, on='model_name', how='right')
        merged_df = merged_df[['Type', 'model_name'] + [col for col in merged_df.columns if col not in ['Type', 'model_name']]]
        merged_df = merged_df.sort_values(by=['Type','model_name'],ascending=[True,False])
        # Print and save results
        # print(merged_df)
        merged_df.to_csv(os.path.join(csv_dir, 'tasks_summary.csv'), index=False)
        
    except Exception as e:
        print(f"Error processing task summary: {str(e)}")
    
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_list", nargs='+', default=[], help="List of models")
    parser.add_argument("--task_id", type=int, default=1, choices=[1,2,3], help="Task ID: 1, 2, or 3")
    parser.add_argument("--option", type=str, default=None, nargs="?",choices=["cot", "fewshot", "cod", "tot"])
    
    args = parser.parse_args()    
    run_all_evaluations(args.model_list,args.task_id,args.option)
    # evaluate_by_version_count(model_list, task_id)    
    task_summary()
    