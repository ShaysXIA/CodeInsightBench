import os
import re

def extract_clean_model_name(model_input: str) -> str:

    name = os.path.basename(model_input.strip("/"))

    def smart_capitalize(part):
        if part.isupper(): 
            return part
        if re.fullmatch(r"\d+[bB]", part):  
            return part[:-1] + part[-1].upper()
        return part.capitalize() 

    name_parts = re.split(r"[-_]", name)
    clean_parts = [smart_capitalize(part) for part in name_parts]

    return "-".join(clean_parts)



if __name__ == "__main__":
    import pandas as pd
    data = pd.read_csv("/home/xyb/llm/CodeInsightBench/model_type.csv")
    data['model_name'] = data['model_name'].apply(extract_clean_model_name)
    data.to_csv("/home/xyb/llm/CodeInsightBench/model_type_clean.csv", index=False, encoding='utf-8-sig')
    print(data.head())