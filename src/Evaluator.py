import re
import json
import os
from collections import Counter
import math
from collections import defaultdict
import openpyxl
import pandas as pd

class TaskEvaluator:
    def __init__(self, project_dir,output_dir):
        self.output_dir = output_dir
        self.project_dir = project_dir
        
        if project_dir is None:
            print("[Warning] TaskEvaluator initialized without project_dir. Language/Version specific evaluations might fail.")


    # def _find_language(self, task_id):
    #     # if task_id == 2:
    #     #     excel_path = os.path.join(self.project_dir, "codeforces_data/subset/task2_data.xlsx")
    #     #     id_to_lang  = pd.read_excel(excel_path, engine="openpyxl")
    #     #     id_to_lang  = dict(zip(id_to_lang['random_order'], id_to_lang['LangNorm']))
    #     # else:
    #     excel_path = os.path.join(self.project_dir, "codeforces_data/subset/codeforces_subset.xlsx")
    #     id_to_lang  = pd.read_excel(excel_path, engine="openpyxl")
    #     id_to_lang  = dict(zip(id_to_lang['submit_id'], id_to_lang['LangNorm']))            
    #     return id_to_lang 

    def summary_by_language(self, results):
        """
        根据 Language 汇总准确率统计。
        """
        lang_stats = defaultdict(lambda: {"correct": 0, "total": 0})

        for item in results:
            lang = item.get("Language", "Unknown")
            if item.get("correct") is not None:
                lang_stats[lang]["total"] += 1
                if item["correct"]:
                    lang_stats[lang]["correct"] += 1
                    
        # print(f"TaskEvaluator:{results=}")
        # print(f"TaskEvaluator: {lang_stats=}")
        summary = []
        for lang, stat in lang_stats.items():
            total = stat["total"]
            correct = stat["correct"]
            accuracy = correct / total if total > 0 else 0.0
            summary.append({
                "Language": lang,
                "Total": total,
                "Correct": correct,
                "Accuracy": round(accuracy, 4)
            })

        summary = sorted(summary, key=lambda x: x["Accuracy"], reverse=True)
        
        return summary
    
        
class Task1Evaluator(TaskEvaluator):
    def __init__(self, project_dir,output_dir):
        # self.output_dir = output_dir
        super().__init__(project_dir,output_dir)
        # self.id_to_lang = self._find_language(task_id=1)




    def extract_answer(self, output):
        """
        提取 Code1 被认为是正确的概率值（0.0 ~ 1.0）。
        支持多种输出格式，包括 markdown、LaTeX、自然语言、代码块等。
        """
        text = output.strip().lower()

        def is_valid_prob(p):
            try:
                f = float(p)
                return 0.0 <= f <= 1.0
            except:
                return False

        regex_patterns = [
            # 1. 前缀为数字，如 "0.5Code2 is correct"
            r'^([01](?:\.\d+)?)(?!\d)',

            # 2. 自然语言描述
            r"probability\s+that\s+code1\s+is\s+correct\s*[:：]?\s*([01](?:\.\d+)?)(?=\D|$)",
            r"the\s+probability\s+that\s+code1\s+is\s+correct\s+is\s*[:：]?\s*([01](?:\.\d+)?)(?=\D|$)",
            r"so[,:\s]+the\s+probability\s+that\s+code1\s+is\s+correct\s+is\s*[:：]?\s*([01](?:\.\d+)?)(?=\D|$)",
            r"thus[,:\s]+the\s+probability\s+that\s+code1\s+is\s+correct\s+is\s*[:：]?\s*\\?\(?([01](?:\.\d+)?)\\?\)?",

            # 3. Markdown 强调数字
            r"\*\*([01](?:\.\d+)?)\*\*",

            # 4. Markdown 描述后数字
            r"\*\*probability\s+that\s+code1\s+is\s+correct\s*[:：]?\*\*\s*([01](?:\.\d+)?)",  # **desc**: number
            r"\*\*probability\s+that\s+code1\s+is\s+correct\s*[:：]?\s*([01](?:\.\d+)?)(?=\n|\s|\"|”|$)",  # **desc: number**
            r"\*\*probability\s+that\s+code1\s+is\s+correct\*\*\s*[:：]?\s*([01](?:\.\d+)?)",  # **desc**: number ← 新增规则1

            # 5. 代码块中的数字
            r"```(?:\w*\n)?([01](?:\.\d+)?)\n```",

            # 6. LaTeX 表达式
            r"\\text\{\s*probability\s+that\s+code1\s+is\s+correct[:：]?\s*\}\s*([01](?:\.\d+)?)",  # \text{} 后跟数字
            r"\\text\{\s*probability\s+that\s+code1\s+is\s+correct[:：]?\s*([01](?:\.\d+)?)\s*\}",   # \text{} 内含数字
            r"\\text\{\s*probability\s*\}\s*=\s*([01](?:\.\d+)?)",  # ← 新增规则2：\text{Probability} = 1.00
            r"\\\(?([01](?:\.\d+)?)\\\)?",  # inline math
            r"\\\[\s*\\text\{\s*probability\s+that\s+code1\s+is\s+correct[:：]?\s*\}\s*([01](?:\.\d+)?)\s*\\\]",
            r"\\\[\s*\\text\{\s*probability\s*\}\s*=\s*([01](?:\.\d+)?)\s*\\\]"  # block \text{Probability} = 1.00
            
            # 反引号中的概率值
            r"`([01](?:\.\d+)?)`",

            # LaTeX \text{...} = number
            r"\\text\{\s*probability\s+that\s+code1\s+is\s+correct\s*\}\s*=\s*([01](?:\.\d+)?)",

            # LaTeX \boxed{number}
            r"\\boxed\{\s*([01](?:\.\d+)?)\s*\}"            
        ]

        for pattern in regex_patterns:
            match = re.search(pattern, text)
            if match:
                prob_str = match.group(1)
                if is_valid_prob(prob_str):
                    return float(prob_str)

        # fallback：如果整个内容就是个合法数字
        try:
            prob = float(text)
            if 0.0 <= prob <= 1.0:
                return prob
        except:
            pass

        return None

        

    # def extract_answer(self, output):
    #     """
    #     提取 Code1 被认为是正确的概率值（0.0 ~ 1.0）。
    #     """
    #     text = output.strip().lower()

    #     # 规则 1：前缀即是概率值，例如 "0.5Code2 is correct"
    #     match = re.match(r'^([01](?:\.\d+)?)(?!\d)', text)
    #     if match:
    #         prob = float(match.group(1))
    #         if 0.0 <= prob <= 1.0:
    #             return prob

    #     # 规则 2：整个输出是一个数字（如 "0.50"）
    #     try:
    #         prob = float(text)
    #         if 0.0 <= prob <= 1.0:
    #             return prob
    #     except:
    #         pass

    #     # 规则 3："Probability that Code1 is correct: 0.50"
    #     match = re.search(r"probability\s+that\s+code1\s+is\s+correct\s*[:：]?\s*([01](?:\.\d+)?)", text)
    #     if match:
    #         prob = float(match.group(1))
    #         if 0.0 <= prob <= 1.0:
    #             return prob

    #     # 规则 4：markdown "**0.50**"
    #     match = re.search(r"\*\*([01](?:\.\d+)?)\*\*", text)
    #     if match:
    #         prob = float(match.group(1))
    #         if 0.0 <= prob <= 1.0:
    #             return prob

    #     # 规则 5：代码块中的概率值
    #     match = re.search(r"```(?:\w*\n)?([01](?:\.\d+)?)\n```", text)
    #     if match:
    #         prob = float(match.group(1))
    #         if 0.0 <= prob <= 1.0:
    #             return prob

    #     return None

    def evaluate(self, predictions, model_name=None, save_name=None):        
        results = []
        correct = 0
        total = 0
        xent_total = 0.0

        for item in predictions:
            prob = self.extract_answer(item["output"])
            gold = str(item.get("gold_answer"))

            # gold 是 "1" or "2"，我们关心 Code1 被认为正确的概率
            if prob is not None and gold in {"1", "2"}:
                # 二元交叉熵
                y = 1 if gold == "1" else 0
                p = min(max(prob, 1e-6), 1 - 1e-6)  # 避免 log(0)
                xent = - (y * math.log(p) + (1 - y) * math.log(1 - p))
                xent_total += xent

                # 概率大于0.5视为预测为 code1，否则 code2
                pred_ans = "1" if prob > 0.5 else "2"
                is_correct = (pred_ans == gold)
            else:
                pred_ans = None
                is_correct = False
                xent = None

            # print(f"{item=}")
            # print(f"{self.id_to_lang=}")
            results.append({
                "id": item["id"],
                "Problem": item["Problem"],
                "Who": item["Who"],
                # "Language":self.id_to_lang[item["submit_id"][0]],
                "Language":item["Lang"],
                "submit_id": item["submit_id"],
                "model": item["model"],
                "output": item["output"],
                "predicted_answer": pred_ans,
                "gold_answer": gold,
                "probability_code1": prob,
                "cross_entropy": xent,
                "correct": is_correct

            })
            
            if gold in {"1", "2"}:
                total += 1
                if is_correct:
                    correct += 1

        accuracy = correct / total if total > 0 else 0.0
        avg_xent = xent_total / total if total > 0 else None
        
        print(f"[Task1Evaluator] Accuracy: {accuracy:.2%} ({correct}/{total})")
        if avg_xent is not None:
            print(f"[Task1Evaluator] Avg Cross Entropy: {avg_xent:.4f}")

        result_dict = {
            "accuracy": round(accuracy, 4),
            "avg_cross_entropy": round(avg_xent, 4) if avg_xent is not None else None,
            "total": total,
            "correct": correct,
            "results": results
        }

        
        
        if save_name:
            save_path = os.path.join(self.output_dir, f"{save_name}")
            print(f"{save_path=}")
            
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(result_dict, f, indent=2, ensure_ascii=False)
            print(f"Saved results to {save_path}")

        Lang_summary = self.summary_by_language(results)
        

        return result_dict,Lang_summary
    

        
class Task2Evaluator(TaskEvaluator):
    def __init__(self, project_dir,output_dir: str):
        super().__init__(project_dir,output_dir)
        # self.id_to_lang = self._find_language(task_id=2)        
        # self.output_dir = output_dir

    def parse_output(self, output: str):
        """
        更健壮地解析模型输出中的 submission 顺序列表，格式应为 ['r1', 'r2', ...]
        支持多种格式：纯 json、markdown 中的 json、重复输出等。
        """
        try:
            # 预处理：去除 \n、\t 以及 markdown 代码块标记
            cleaned_output = output.replace("\\n", "\n").replace("\\t", "\t")
            cleaned_output = re.sub(r"```json|```", "", cleaned_output, flags=re.IGNORECASE)

            # 匹配所有 JSON 数组
            all_matches = re.findall(r"\[\s*(?:\"[^\"]*\"\s*,\s*)*(?:\"[^\"]*\"\s*)\]", cleaned_output)

            # 优先使用最后一个匹配（通常是最终答案）
            for json_str in reversed(all_matches):
                try:
                    parsed = json.loads(json_str)
                    if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
                        return [item.strip() for item in parsed]
                except json.JSONDecodeError:
                    continue
        except Exception as e:
            print(f"[Parse Error] {e}")
        return None

    
        
    def compute_pairwise_accuracy(self, pred, gold):
        try:
            if pred is None or gold is None or set(pred) != set(gold):
                return None
            pred_rank = {id_: i for i, id_ in enumerate(pred)}
            gold_rank = {id_: i for i, id_ in enumerate(gold)}
            correct = total = 0
            for i in range(len(pred)):
                for j in range(i + 1, len(pred)):
                    total += 1
                    if (gold_rank[pred[i]] < gold_rank[pred[j]]):
                        correct += 1
            return correct / total if total > 0 else 1.0
        except:
            return None

    def evaluate(self, predictions: list, save_name="task2_eval_results.json"):
        correct = 0
        total = 0
        pairwise_scores = []
        eval_results = []

        for item in predictions:
            pred_order = self.parse_output(item["output"])
            gold_order = item["gold_answer"]
            is_correct = pred_order == gold_order
            total += 1
            if is_correct:
                correct += 1

            pairwise_score = self.compute_pairwise_accuracy(pred_order, gold_order)
            if pairwise_score is not None:
                pairwise_scores.append(pairwise_score)

            eval_results.append({
                "id": item["id"],
                "Who": item["Who"],
                # "Language": self.id_to_lang.get(item["submit_id"][0], "Unknown"),
                "Language":item["Lang"],
                "Problem": item["Problem"],
                "input_random_order": item["input_random_order"],
                "gold_answer": gold_order,
                "pred_answer": pred_order,
                "correct": is_correct,
                "pairwise_accuracy": pairwise_score,
                "raw_output": item["output"]
            })

        accuracy = correct / total if total > 0 else 0.0
        avg_pairwise = sum(pairwise_scores) / len(pairwise_scores) if pairwise_scores else 0.0

        eval_result = {
            "accuracy": round(accuracy,4),
            "avg_pairwise_accuracy": round(avg_pairwise,4),
            "total": total,
            "correct": correct,
            "results": eval_results
        }

        save_path = os.path.join(self.output_dir, save_name)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(eval_result, f, indent=4, ensure_ascii=False)

        print(f"[Task2Evaluator] Accuracy: {accuracy:.2%} ({correct}/{total}),Avg Pairwise Accuracy = {avg_pairwise:.2%}")
        # print(f"Task2 Avg Pairwise Accuracy: {avg_pairwise:.4f}")
        
        lang_summary = self.summary_by_language(eval_results)
        
        return eval_result,lang_summary





class Task3Evaluator(TaskEvaluator):
    def __init__(self, project_dir,output_dir: str):
        super().__init__(project_dir,output_dir)
        # self.id_to_lang = self._find_language(task_id=3)   
        
    def evaluate(self, predictions: list, save_name: str = "task3_eval_results.json") -> dict:
        correct = 0
        total = 0
        results = []

        for item in predictions:
            if item["output"] is None: print(f"{item=}")
            pred_output = self.parse_output(item["output"])
            gold = str(item["gold_answer"]).strip()
            is_correct = str(pred_output) == gold

            results.append({
                "id": item["id"],
                "Problem": item["Problem"],
                # "Language":self.id_to_lang[item["submit_id"][0]],
                "Language":item["Lang"],
                "submit_id": item["submit_id"],
                "time1": item["time1"],
                "time2": item["time2"],
                "gold_answer": gold,
                "pred_answer": pred_output,
                "raw_output": item["output"],
                "correct": is_correct
            })

            total += 1
            if is_correct:
                correct += 1

        accuracy = correct / total if total > 0 else 0.0

        eval_result = {
            "accuracy": round(accuracy, 4),
            "total": total,
            "correct": correct,
            "results": results
        }

        save_path = os.path.join(self.output_dir, save_name)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(eval_result, f, indent=2, ensure_ascii=False)

        print(f"[Task3Evaluator] Accuracy: {accuracy:.2%} ({correct}/{total})")
        # print(f"Results saved to {save_path}")
        lang_summary = self.summary_by_language(results)

        return eval_result,lang_summary

    # def parse_output(self, output: str):
    #     """
    #     提取模型输出中的数字（只能是 0, 1 或 2）
    #     """
    #     output = output.strip()
    #     for line in output.splitlines():
    #         if "The answer is" in line:
    #             line = line.strip().lower().replace("the answer is", "").strip()
    #         if line in {"0", "1", "2"}:
    #             return line
    #     return None

    def parse_output(self, output: str):
        """
        提取模型输出中的数字（只能是 0, 1 或 2）
        如果存在 "Do not explain or output anything else."，只在其后查找；
        支持 "The answer is" 格式和星号格式（如 "** 1", "1**."）；
        """
        # print(f"{output=}")
        output = output.strip().lower()

        # 如果存在截断标志，只保留其后的部分
        marker = "do not explain or output anything else."
        if marker in output:
            output = output.split(marker, 1)[1].strip()

        for line in output.splitlines():
            line = line.strip()

            # 1. 检查 "the answer is"
            if "the answer is" in line:
                content = line.replace("the answer is", "").strip()
                if content in {"0", "1", "2"}:
                    return content

            # 2. 检查星号包围的数字格式，如 "** 1", "1**.", "**1**"
            match = re.match(r"[*\s]*([012])[*\s.]*$", line)
            if match:
                return match.group(1)

        return None