import os
import json
import pandas as pd
import numpy as np
import re
from utils import extract_clean_model_name

def run_bias_analysis(eval_dir, model_name):
    # model eval json
    file_name = os.path.join(eval_dir, f"task3/{model_name}.json")
    print(f"{file_name=}")

    
    
    try:
        with open(file_name, "r", encoding="utf-8") as f:
            eval_result = json.load(f)
    except FileNotFoundError:
        print(f"[Warning] File not found: {file_name}")
        return {}


    results = eval_result["results"]

    # 初始化位置准确率统计
    pos_correct = {0: 0, 1: 0, 2: 0}
    pos_total = {0: 0, 1: 0, 2: 0}
    total_correct = 0
    total_count = 0    

    # 遍历每个样本统计每个 gold_answer 位置的准确率
    for item in results:
        gold = int(item["gold_answer"])
        correct = item["correct"]
        pos_total[gold] += 1
        if correct:
            pos_correct[gold] += 1
            total_correct += 1
        total_count += 1            

    # 计算准确率
    accs = []
    for pos in [0, 1, 2]:
        total = pos_total[pos]
        correct = pos_correct[pos]
        acc = correct / total if total > 0 else 0
        accs.append(acc)

    # 计算标准差（std）
    std = float(np.std(accs))
    overall_accuracy = total_correct / total_count if total_count > 0 else 0

    # 生成 DataFrame 并保存
    df = pd.DataFrame({
        "Answer Position": ["0", "1", "2"],
        "Accuracy": accs
    })
    df.loc[len(df)] = ["STD", std] 

    return {
        "model": model_name,
        "overall_accuracy": overall_accuracy,
        "accuracy_pos_0": accs[0],
        "accuracy_pos_1": accs[1],
        "accuracy_pos_2": accs[2],
        "std": std        
    }

if __name__ == "__main__":
    
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_call_output_dir = os.path.join(project_dir, "output/model_call_output")
    eval_dir = os.path.join(project_dir, "output/eval_result")
    csv_dir = os.path.join(eval_dir,"csv")

    # 读取 model_type 获取类型信息
    model_type_dict = {}
    type_df = pd.read_csv(os.path.join(project_dir, "model_type.csv"))
    model_type_dict = dict(zip(type_df['model_name'], type_df['Type']))
    model_name_dict = dict(zip(type_df['model_name'], type_df['model_name_norm']))
        
    # model_source="hf"
    # model_list=["Qwen/Qwen2.5-7B-Instruct"]
    
    # model_source="api"
    # model_name="claude-3-5-haiku"  
    model_list = [  
                    # "Qwen/Qwen2.5-7B-Instruct-1M","Qwen/Qwen2.5-7B-Instruct","Qwen/Qwen2.5-Coder-7B-Instruct","qwen2.5-14b-instruct-1m","qwen3-8b","Qwen3-14B",\
                    # "meta-llama/Llama-3.1-8B-Instruct",\
                    # "google/gemma-2-9b-it",\
                    # "microsoft/phi-4",\
                    # "deepseek-v3","deepseek-chat", \
                    # "claude-3-5-haiku","claude-3-7-sonnet",\
                    # "gpt-4o","gpt-3.5-turbo","gpt-4.1-mini","o4-mini-2025-04-16","o1-mini-2024-09-12",
                    # "gemini-2.0-flash-exp","GLM-4-Plus"   
                    "/data/models/Qwen2.5-7B-Instruct","deepseek-v3","gpt-4-turbo"
                ]
    
    all_results = []
    for model_name in model_list:
        # model = model_name.replace('/', '_')
        model = extract_clean_model_name(model_name)
        result = run_bias_analysis(eval_dir, model)
        result["Type"] = model_type_dict.get(model, "Unknown")
        if result:
            all_results.append(result)
        else:
            print(f"No valid results found for model: {model_name}")

    if all_results:
        print(f"{all_results=}")
        table_df = pd.DataFrame(all_results)
        print(f"{table_df=}")
        # table_df = table_df[["model", "acc_pos_0", "acc_pos_1", "acc_pos_2", "std"]]
        table_df.to_csv(os.path.join(csv_dir, "task3_bias_table.csv"), index=False)
        print("All model bias results saved to task3_bias_table.csv")
    else:
        print("No valid results found.")            