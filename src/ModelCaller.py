import os
import json
import requests
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import openai
from vllm import LLM, SamplingParams
from transformers import AutoConfig
import time
from utils import extract_clean_model_name

class ModelCaller:
    def __init__(self, model_source: str, model_name: str, option=None):
        """
        model_source: 'api' or 'hf'
        model_name: 对于 api 是配置名；对于 hf 是 HuggingFace 模型名
        """
        self.model_source = model_source
        self.model_name = model_name
        self.save_model_name = extract_clean_model_name(self.model_name)
        self.response_field = "answer"
        self.output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"output")
        self.model_call_input_dir = os.path.join(self.output_dir, "model_call_input")
        self.model_call_output_dir = os.path.join(self.output_dir, "model_call_output")
        self.max_tokens = 4096
        
        if self.model_source == "api":
            config_path = os.path.join(os.path.dirname(__file__), "api_config.json")
            with open(config_path, 'r') as f:
                api_config = json.load(f)
            if model_name not in api_config:
                raise ValueError(f"Model {model_name} not found in API config.")
            self.api_info = api_config[model_name]

        elif self.model_source == "hf":
            print(f"Loading HuggingFace model {self.model_name} ...")
    
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                # torch_dtype=torch.float16,
                torch_dtype="auto",
                device_map="auto",
            )
            
        elif self.model_source == "vllm":
            print(f"Connecting to vLLM model {self.model_name} ...")
            # self.vllm_client = openai.OpenAI(
            #     base_url="http://localhost:8000/v1",
            #     api_key="EMPTY"
            # )
            # self.model = self.model_name  
            
            # self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                        
            self.sampling_params = SamplingParams(temperature=0.7, max_tokens=self.max_tokens)
            self.llm = LLM(model=self.model_name)     
                 
        else:
            raise ValueError("Invalid model source. Must be 'api' or 'hf'.")

    def call(self, prompt: str, task_id: int) -> str:
        if self.model_source == "api":
            return self._call_api(prompt)
        elif self.model_source == "hf":
            return self._call_hf(prompt,task_id)
        elif self.model_source == "vllm": 
            return self._call_vllm(prompt)
        else:
            raise ValueError(f"Model {self.model_source} not found in model_source config.")

    def _call_api(self, prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_info['api_key']}",
            "Content-Type": "application/json"
        }

        data = {
            "model": self.api_info["model_name"],
            "messages": [
                {"role": "user", "content": prompt}]
        }
        # print(f"{data}")

        try:
            response = requests.post(self.api_info["base_url"], headers=headers, json=data)
            # response.raise_for_status()
            response_json = response.json()         
        except Exception as e:
            print("API request failed:", e)
            return None
        
        # print(f"{response_json=}")
        if "choices" in response_json:  # OpenAI / vLLM 风格
            try:
                return response_json['choices'][0]['message']['content']
            except KeyError:
                return response_json['choices'][0]['text']  # fallback for plain completion models

        elif "output" in response_json:  # 通义千问 Qwen 风格
            return response_json["output"]

        elif "completion" in response_json:  # Claude 风格
            return response_json["completion"]

        elif "text" in response_json:  # e.g. DeepSeek, or some LLaMA APIs
            return response_json["text"]

        print("Unexpected response format:", response_json)
        return ""        

            
    def _call_hf(self, prompt: str,task_id:int) -> str:
        messages = [ {"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        # conduct text completion
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=self.max_tokens,
            temperature=0.7,
            do_sample=True
        )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

        # parsing thinking content
        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        thinking_content = self.tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
        
        # print(self.tokenizer.decode(output_ids, skip_special_tokens=True))
        return content 



    def _call_vllm(self,prompt):
        # tokens = self.tokenizer.encode(prompt)
        # max_context_length = self.tokenizer.model_max_length
        # if len(tokens) > max_context_length:
        #     tokens = tokens[:max_context_length]
        #     prompt = self.tokenizer.decode(tokens)  
              
        # try:
        # response = self.vllm_client.chat.completions.create(
        #     model=self.model,
        #     messages=[{"role": "user", "content": prompt}],
        #     temperature=0.7,
        #     # max_tokens=512
        # )
        # print(f"{response=}")
        # content = response.choices[0].message.content.strip()
        # return content
      
        output = self.llm.generate(prompt, self.sampling_params)
        return output[0].outputs[0].text
              
        # except Exception as e:
        #     # print(f"[vLLM Error] {e}")
        #     return "ERROR: vLLM request failed"
           
    
    def batch_call_task1(self, prompts: list, option) -> list:
        results = []
        
        save_path = os.path.join(self.model_call_output_dir, "task1")
        os.makedirs(save_path, exist_ok=True)
        
        if option is not None:
            save_path = os.path.join(save_path, f"{self.save_model_name}-{option}.json")            
        else:
            save_path = os.path.join(save_path, f"{self.save_model_name}.json")

        print(f"Saving results to {save_path}")
        
        # 加载已有部分结果（如果存在）
        if os.path.exists(save_path):
            with open(save_path, "r", encoding="utf-8") as f:
                results = json.load(f)
            processed_ids = set(item["id"] for item in results)
        else:
            processed_ids = set()

        for item in prompts:
            if item["id"] in processed_ids:
                continue  # 跳过已处理
            print(f"Processing id={item['id']} / {len(prompts)}")

            # 可根据需要清洗 input，如处理 \n
            input_cleaned = item["input"].replace("\\n", "\n").replace("\\t", "\t")
            output = self.call(input_cleaned, 1)

            result = {
                "id": item["id"],
                "Who": item.get("Who"),
                "Lang": item["Lang"],
                "Problem": item.get("Problem"),
                "submit_id": item.get("submit_id"),
                "gold_answer": item.get("gold_answer"),
                "model": self.model_name,
                "input": input_cleaned.replace("\n", "\t"),
                "output": output.replace("\n", "\t")
            }
            results.append(result)

            # 实时保存中间结果
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"finish! {save_path=}")
        return results
    
    def batch_call_task2(self, prompts: list, option) -> list:
        results = []
        
        save_path = os.path.join(self.model_call_output_dir, "task2")
        os.makedirs(save_path, exist_ok=True)        
        
        if option is not None:
            save_path = os.path.join(save_path, f"{self.save_model_name}-{option}.json")    
        else:
            save_path = os.path.join(save_path, f"{self.save_model_name}.json")
            
        print(f"Saving results to {save_path}")
        # 如果已有部分结果，先加载它们
        if os.path.exists(save_path):
            with open(save_path, "r", encoding="utf-8") as f:
                results = json.load(f)
            processed_ids = set(item["id"] for item in results)
        else:
            processed_ids = set()

        for item in prompts:
            if item["id"] in processed_ids:
                continue  # 跳过已完成的
            print(f"Processing id={item['id']} / {len(prompts)}")
            input_cleaned = item["input"].replace("\\n", "\n").replace("\\t", "\t")
            # response = self.call(item["input"],2)
            response = self.call(input_cleaned,2)
            result = {
                "id": item["id"],
                "Who": item["Who"],
                "Lang": item["Lang"],
                "Problem": item["Problem"],
                "submit_id": item["submit_id"],
                "input_random_order": item["input_random_order"],
                "gold_answer": item["gold_answer"],
                "input":input_cleaned,
                "output": response
            }
            results.append(result)

            # 实时保存增量结果
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"finish! {save_path=}")
        return results

    def batch_call_task3(self, prompts: list, option) -> list:
        results = []
        save_path = os.path.join(self.model_call_output_dir, "task3")
        os.makedirs(save_path, exist_ok=True)
        
        if option is not None:
            save_path = os.path.join(save_path, f"{self.save_model_name}-{option}.json")
        else:
            save_path = os.path.join(save_path, f"{self.save_model_name}.json")
        print(f"Saving results to {save_path}")
        # 加载已有结果（如存在）
        if os.path.exists(save_path):
            with open(save_path, "r", encoding="utf-8") as f:
                results = json.load(f)
            processed_ids = set(item["id"] for item in results)
        else:
            processed_ids = set()

        for item in prompts:
            if item["id"] in processed_ids:
                continue  # 已完成则跳过

            print(f"Processing id={item['id']} / {len(prompts)}")
            input_cleaned = item["input"].replace("\\n", "\n").replace("\\t", "\t")
            output = self.call(input_cleaned, 3)

            result = {
                "id": item["id"],
                "Problem": item.get("Problem"),                
                "submit_id": item.get("submit_id"),
                "time1": item.get("time1"),
                "time2": item.get("time2"),
                "gold_answer": item.get("gold_answer"),
                "model": self.model_name,
                "Lang": item.get("Lang"),
                "input":input_cleaned,
                "output": output
            }
            results.append(result)

            # 实时保存增量结果
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
                
        print(f"finish! {save_path=}")
        return results