import pandas as pd
import json
import os

class PromptTemplateLoader:
    @staticmethod
    def load(task_id, prompts_dir, model_name, option=None):
        # Define possible paths in order of priority
        possible_paths = []
        
        if option is not None:
            # Highest priority: task + model + option
            possible_paths.append(f"{prompts_dir}/prompt_task{task_id}_{model_name}_{option}.json")
            # Fallback: task + option (without model)
            possible_paths.append(f"{prompts_dir}/prompt_task{task_id}_{option}.json")
        
        # Next priority: task + model (without option)
        possible_paths.append(f"{prompts_dir}/prompt_task{task_id}_{model_name}.json")
        # Lowest priority: just task
        possible_paths.append(f"{prompts_dir}/prompt_task{task_id}.json")
        
        # Try each path in order
        for path in possible_paths:
            if os.path.exists(path):
                print(f"prompt_path = {path}")
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
        
        # If none of the paths exist, raise appropriate error
        error_msg = f"Prompt template for task {task_id}"
        if model_name:
            error_msg += f" with model '{model_name}'"
        if option:
            error_msg += f" with option '{option}'"
        error_msg += " not found."
        raise FileNotFoundError(error_msg)

    
    # def load( task_id, prompts_dir,model_name,option=None):
    #     specific_path = f"{prompts_dir}/prompt_task{task_id}_{model_name}.json"
    #     default_path = f"{prompts_dir}/prompt_task{task_id}.json"
        
    #     if os.path.exists(specific_path):
    #         if option is not None:
    #             path = f"{prompts_dir}/prompt_task{task_id}_{model_name}_{option}.json"
    #             if not os.path.exists(path):
    #                 raise FileNotFoundError(f"Prompt template for task {task_id} with option '{option}' not found.")
    #         else:
    #             path = f"{prompts_dir}/prompt_task{task_id}.json"
    #             if not os.path.exists(path):
    #                 raise FileNotFoundError(f"Prompt template for task {task_id}' not found.")
    #     else:
    #         if option is not None:
    #             path = f"{prompts_dir}/prompt_task{task_id}_{option}.json"
    #             if not os.path.exists(path):
    #                 raise FileNotFoundError(f"Prompt template for task {task_id} with option '{option}' not found.")       
    #         else:
    #             path = f"{prompts_dir}/prompt_task{task_id}.json"
    #             if not os.path.exists(path):
    #                 raise FileNotFoundError(f"Prompt template for task {task_id}' not found.")                

    #     print(f"prompt_path = {path}")
    #     with open(path, "r", encoding="utf-8") as f:
    #         return json.load(f)    
        
    # def load(task_id,prompts_dir):
    #     path = f"{prompts_dir}/prompt_task{task_id}.json"
    #     print(f"prompt_path = {path}")
    #     with open(path, "r", encoding="utf-8") as f:
    #         return json.load(f)

class Task1PromptGenerator:
    def __init__(self, task_df, question_df,prompts_dir,model_name,option=None):
        self.task_df = task_df
        self.question_df = question_df
        self.template = PromptTemplateLoader.load(1,prompts_dir,model_name,option)
        

    def generate(self, limit=None):
        merged = self.task_df.merge(self.question_df, left_on="Problem", right_on="question_id")
        prompts = []
        for idx, row in enumerate(merged.itertuples()):
            prompt = {
                "id": idx,
                "Problem": row.Problem,
                'Lang':row.LangNorm,
                "Who": row.Who,
                "submit_id": [row.submit_id_1, row.submit_id_2],
                "gold_answer": str(row.answer),
                "input": f"{self.template['instruction']}\n" +
                         self.template["format"].format(
                             question=row.question,
                             example=row.example,
                             code1=row.code1,
                             code2=row.code2
                         )
            }
            prompts.append(prompt)
            if limit is not None and len(prompts) >= limit:
                break
        return prompts

class Task2PromptGenerator:
    def __init__(self, task_df, question_df, prompts_dir,model_name,option=None):
        self.task_df = task_df
        self.question_df = question_df
        self.template = PromptTemplateLoader.load(2, prompts_dir,model_name,option)

    def generate(self, limit=None):
        merged = self.task_df.merge(self.question_df, left_on="Problem", right_on="question_id")
        prompts = []
        
        # 按照 "Who" 和 "Problem" 分组，确保每个问题和用户只生成一个提示
        grouped = merged.groupby(["Who", "Problem"])
        for (who, problem), group in grouped:
            # 获取同一用户同一问题的所有提交
            submissions = self.task_df[(self.task_df["Who"] == who) & (self.task_df["Problem"] == problem)]
            Lang = group.iloc[0].LangNorm
            if submissions.empty:
                print(f"Skipping empty submissions for {who} - {problem}")            
                
            # 动态构建 submission_list 和 random_order
            submission_list = []
            random_order = []
            for i, sub_row in enumerate(submissions.itertuples()):
                submission_list.append(f"[ID: {sub_row.random_order}]\n{sub_row.Code}")
                random_order.append(f"{sub_row.random_order}")
            
            # 根据 Submission_Order 对 random_order 排序
            sorted_submissions = sorted(submissions.itertuples(), key=lambda x: x.Submission_Order)
            sorted_random_order = [sub.random_order for sub in sorted_submissions]
            
            # 构建输入格式
            prompt_input = f"{self.template['instruction']}\n" + \
               self.template["format"].format(
                   question=group.iloc[0].question,
                #    example=group.iloc[0].example,
                   submission_list="\n".join(submission_list)
               )

            # 构建输出
            prompt = {
                "id": len(prompts),
                "Problem": problem,
                "Who": who,
                "Lang": Lang,
                "submit_id": submissions["submit_id"].tolist(),
                "input_random_order": random_order,  # 加入原始的 random_order 作为输入的一部分
                "gold_answer": sorted_random_order,  # 根据 Submission_Order 排序后的 random_order
                "input": prompt_input.replace("\n\n", " ").replace("\n", " ")
            }
            prompts.append(prompt)
            if limit is not None and len(prompts) >= limit:
                break
        return prompts




class Task3PromptGenerator:
    def __init__(self, task_df, question_df, prompts_dir,model_name,option=None):
        self.task_df = task_df
        self.question_df = question_df
        self.template = PromptTemplateLoader.load(3, prompts_dir,model_name,option)

    def generate(self, limit=None):
        merged = self.task_df.merge(self.question_df, left_on="Problem", right_on="question_id")
        prompts = []
        for idx, row in enumerate(merged.itertuples()):
            prompt = {
                "id": idx,
                "Problem": row.Problem,
                "Who": getattr(row, "Who", None),
                "Lang": getattr(row, "LangNorm", None),
                "submit_id": [row.Submit_id1, row.Submit_id2],
                "gold_answer": str(row.Winner),  # 0: 差异小；1: code1更快；2: code2更快
                "time1":row.Time1_ms,
                "time2":row.Time2_ms,
                "input": f"{self.template['instruction']}\n" +
                         self.template["format"].format(
                             question=row.question,
                             example=row.example,
                             code1=row.Code1,
                             code2=row.Code2,
                         )
            }
            prompts.append(prompt)
            if limit is not None and len(prompts) >= limit:
                break
        return prompts
