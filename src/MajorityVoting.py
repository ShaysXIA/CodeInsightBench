#%%
import json
from collections import Counter
from typing import List
import os
import pandas as pd
from utils import extract_clean_model_name
#%%
def load_json_files(file_list: List[str],path) -> List[List[dict]]:
    return [json.load(open(os.path.join(path,fname))) for fname in file_list]


# def find_language(task_id):
#     excel_path = os.path.join(project_dir, "codeforces_data/subset/codeforces_subset.xlsx")
#     id_to_lang  = pd.read_excel(excel_path, engine="openpyxl")
#     id_to_lang  = dict(zip(id_to_lang['submit_id'], id_to_lang['LangNorm']))            
#     return id_to_lang 
    
    
def compute_pass_at_k(vote_results: List[dict], k: int = 1, group_by: str = 'overall'):
    """
    group_by: one of 'overall', 'language', 'version_cnt'
    """
    from collections import defaultdict
    group_correct = defaultdict(int)
    group_total = defaultdict(int)

    for sample in vote_results:
        group_key = 'overall'
        if group_by == 'language':
            group_key = sample['language']
        # elif group_by == 'version_cnt':
        #     group_key = str(sample['version_cnt'])

        preds = sample['predictions']
        gold = sample['gold_answer']

        # Pass@k: if gold in top-k predictions
        topk = preds[:k]
        if gold in topk:
            group_correct[group_key] += 1
        group_total[group_key] += 1

    pass_at_k = {k: round(group_correct[k] / group_total[k], 4) for k in group_total}
    return pass_at_k


def vote_task1(file_list: List[str], model_call_output_dir):
    
    file_path = os.path.join(model_call_output_dir, f"task1")
    all_data = load_json_files(file_list, file_path)  # List[List[dict]]
    # id_to_lang = find_language(2)
    
    num_versions = len(all_data)
    num_samples = len(all_data[0])  # assume all versions have same sample ids

    merged_results = []
    
    for i in range(num_samples):
        
        sample_versions = [all_data[v][i] for v in range(num_versions)]
        sample_id = sample_versions[0]['id']
        submit_id = sample_versions[0]['submit_id']
        gold = sample_versions[0]['gold_answer']
        
        probs = [s['output'] for s in sample_versions ]
        predictions = ["1" if float(s['output']) > 0.5  else "2"  for s in sample_versions ]
        output = round(sum([ float(s['output']) for s in sample_versions]) / len(sample_versions),2)
        lang = sample_versions[0]['Lang']

        merged_results.append({
            'id': sample_id,
            'submit_id': submit_id,
            'language': lang,
            'gold_answer': gold,
            'probs':probs,
            'predictions': predictions,
            "output": str(output)
        })
        
    voting_file_name = os.path.join(model_call_output_dir, "task1_model_output_" + sample_versions[0]["model"][:-3] + "-voting.json")
    with open(voting_file_name, 'w') as f:
        json.dump(merged_results, f, indent=2)

    return merged_results


def vote_task3(file_list: List[str], model_call_output_dir):
    file_path = os.path.join(model_call_output_dir, f"task3")
    all_data = load_json_files(file_list, file_path)  # List[List[dict]]
    
    num_versions = len(all_data)
    num_samples = len(all_data[0])  # assume all versions have same sample ids

    merged_results = []

    for i in range(num_samples):
        sample_versions = [all_data[v][i] for v in range(num_versions)]
        sample_id = sample_versions[0]['id']
        submit_id = sample_versions[0]['submit_id']
        gold = sample_versions[0]['gold_answer']
        predictions = [s['output'] for s in sample_versions]
        lang = sample_versions[0]['Lang']

        merged_results.append({
            'id': sample_id,
            'submit_id': submit_id,
            'language': lang,
            'gold_answer': gold,
            'predictions': predictions
        })

    voting_file_name = os.path.join(model_call_output_dir, "task3_model_output_" + sample_versions[0]["model"][:-3] + "-voting.json")
    with open(voting_file_name, 'w') as f:
        json.dump(merged_results, f, indent=2)

    return merged_results

def summarize_pass_at_k_table(task1_merge, task3_merge, group_by='language', ks=[1,2,3]):
    from collections import defaultdict
    import pandas as pd

    def collect_pass_k_results(merge_data):
        result_by_k = {}
        for k in ks:
            pass_k = compute_pass_at_k(merge_data, k=k, group_by=group_by)
            result_by_k[k] = pass_k

        group_scores = defaultdict(dict)
        for k in ks:
            for group, score in result_by_k[k].items():
                group_scores[group][f'Pass@{k}'] = round(score, 4)

        df = pd.DataFrame.from_dict(group_scores, orient='index').reset_index().rename(columns={'index': group_by})
        
        # 添加 overall 行（修复 bug）
        overall_scores = {}
        for k in ks:
            overall_dict = compute_pass_at_k(merge_data, k=k, group_by=None)
            score = list(overall_dict.values())[0]  # 提取唯一值
            overall_scores[f'Pass@{k}'] = round(score, 4)
        overall_row = {group_by: 'Overall', **overall_scores}
        df = pd.concat([df, pd.DataFrame([overall_row])], ignore_index=True)

        return df

    def print_table(df, task_name):
        print(f"\n=== Pass@k Summary for {task_name} (grouped by {group_by}) ===")
        print(df.to_string(index=False))

    df_task1 = collect_pass_k_results(task1_merge)
    df_task3 = collect_pass_k_results(task3_merge)

    print_table(df_task1, "Task1")
    print_table(df_task3, "Task3")

    return df_task1, df_task3





if __name__ == "__main__":
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(project_dir,"output")    
    model_call_output_dir = os.path.join(output_dir,"model_call_output")
    csv_output_dir = os.path.join(output_dir,"eval_result/csv")

    
    model_name = "gpt-4-turbo"
    model = extract_clean_model_name(model_name)
    
    n = 3
    
    file_list = [f"{model}-V{i+1}.json" for i in range(n)]
    task1_merge = vote_task1(file_list,model_call_output_dir)
    
    # compute_pass_at_k(task1_merge, k = 1, group_by = 'overall')
    # compute_pass_at_k(task1_merge, k = 1, group_by = 'language')

    
    file_list = [f"{model}-V{i+1}.json" for i in range(n)]
    task3_merge = vote_task3(file_list,model_call_output_dir)
    # compute_pass_at_k(task3_merge, k = 1, group_by = 'overall')
    # compute_pass_at_k(task3_merge, k = 1, group_by = 'language')
    
    df_task1, df_task3 = summarize_pass_at_k_table(task1_merge, task3_merge, group_by='language', ks=[1,2,3])
    
    
    df_task1.to_csv(os.path.join(csv_output_dir,"pass_k_result_task1.csv"))
    df_task3.to_csv(os.path.join(csv_output_dir,"pass_k_result_task3.csv"))