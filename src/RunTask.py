#%%
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import pandas as pd
import json
from ModelCaller import ModelCaller
from Generator import Task1PromptGenerator, Task2PromptGenerator, Task3PromptGenerator
import argparse

#%%

def run_task(task_id: int, model_source: str, model_name: str, sample_size=None, option=None):
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_dir,"data")
    prompts_dir = os.path.join(project_dir,"prompt_templates")
    output_dir = os.path.join(project_dir,"output")
    
    # output_path = os.path.join(output_dir, "model_call_input")
    # os.makedirs(output_path, exist_ok=True)      
    
    # Raw data: question descriptions (JSONL only)
    question_jsonl_path = os.path.join(data_dir, "question_description.jsonl")
    if os.path.exists(question_jsonl_path):
        question_df = pd.read_json(question_jsonl_path, lines=True)
    else:
        raise FileNotFoundError(
            "question_description.jsonl not found. "
            "Please download question_description.jsonl from the HuggingFace dataset "
            f"and place it under {data_dir}."
        )
    
    # Initialize model
    model = ModelCaller(model_source=model_source, model_name=model_name,option=option)    
    
    if model_source=="hf" or model_source=="vllm":
        model_name = model_name.replace('/', '_')
    # Task1
    if task_id == 1:
        print(f"Task1 is running")
        task1_path = os.path.join(data_dir,"task1_data.jsonl")
        if not os.path.exists(task1_path):
            raise FileNotFoundError(
                f"{task1_path} not found. Please download task1_data.jsonl to the data/ directory."
            )
        task1_data = pd.read_json(task1_path, lines=True)
        task1_generator = Task1PromptGenerator(task1_data, question_df, prompts_dir,model_name,option)
        task1_inputs = task1_generator.generate(limit=sample_size)
      
        # with open(os.path.join(output_dir,"model_call_input", f"task1_inputs_{model_name}.json"), "w", encoding="utf-8") as f:
        #     json.dump(task1_inputs, f, indent=2, ensure_ascii=False)
        
        task1_predictions = model.batch_call_task1(task1_inputs, option)
        # task1_evaluator = Task1Evaluator(output_dir)
        # Task1_metrics = task1_evaluator.evaluate(task1_predictions, save_name=f"task1_eval_results_{model_name.replace('/','_')}.json")
        
    # Task2
    elif task_id == 2:
        print(f"Task2 is running")
        task2_path = os.path.join(data_dir,"task2_data.jsonl")
        if not os.path.exists(task2_path):
            raise FileNotFoundError(
                f"{task2_path} not found. Please download task2_data.jsonl to the data/ directory."
            )
        task2_data = pd.read_json(task2_path, lines=True)
        task2_generator = Task2PromptGenerator(task2_data, question_df, prompts_dir,model_name,option)
        task2_inputs = task2_generator.generate(limit=sample_size)
        # print(task2_inputs[0]['input'])
        # with open(os.path.join(output_dir,"model_call_input", f"task2_inputs_{model_name}.json"), "w", encoding="utf-8") as f:
        #     json.dump(task2_inputs, f, indent=4, ensure_ascii=False, separators=(',', ': '))
        
        task2_predictions = model.batch_call_task2(task2_inputs, option)
        # task2_evaluator = Task2Evaluator(output_dir)
        # Task2_metrics = task2_evaluator.evaluate(task2_predictions, save_name=f"task2_eval_results_{model_name.replace('/','_')}.json")
            
    # Task3
    elif task_id == 3:
        print(f"Task3 is running")
        task3_path = os.path.join(data_dir,"task3_data.jsonl")
        if not os.path.exists(task3_path):
            raise FileNotFoundError(
                f"{task3_path} not found. Please download task3_data.jsonl to the data/ directory."
            )
        task3_data = pd.read_json(task3_path, lines=True)
        task3_generator = Task3PromptGenerator(task3_data, question_df, prompts_dir,model_name,option)
        task3_inputs = task3_generator.generate(limit=sample_size)
        # print(task3_inputs[0]['input'])
        # with open(os.path.join(output_dir,"model_call_input", f"task3_inputs_{model_name}.json"), "w", encoding="utf-8") as f:
        #     json.dump(task3_inputs, f, indent=2, ensure_ascii=False)

        task3_predictions = model.batch_call_task3(task3_inputs, option)

        # task3_evaluator = Task3Evaluator(output_dir)
        # task3_metrics = task3_evaluator.evaluate(
        #     task3_predictions, 
        #     save_name=f"task3_eval_results_{model_name.replace('/', '_')}.json")
    else:
        raise ValueError(f"task_id {task_id} not found")
        
#%%
if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_id", type=int, default=1, choices=[1,2,3], help="Task ID: 1, 2, or 3")
    parser.add_argument("--model_source", type=str, default="hf", choices=["hf", "api", "vllm"], help="Model source: hf, api, or vllm")
    parser.add_argument("--model_name", type=str, default="/data/models/Llama-3.2-1B", help="Model name or path")
    parser.add_argument("--sample_size", type=int, default=None, nargs="?", help="Sample size to process (default: all)")
    parser.add_argument("--option", type=str, default=None, nargs="?", choices=["cot", "fewshot", "cod", "tot"])
    
    args = parser.parse_args()
    print(f"Running task with parameters: {args}")
    
    run_task(task_id=args.task_id, model_source=args.model_source, model_name=args.model_name, sample_size=args.sample_size, option=args.option)
    print(f"Task{args.task_id} finished! Parameters: {args}")    

    print("Done")

# %%
