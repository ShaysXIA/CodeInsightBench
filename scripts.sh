# Inference
CUDA_VISIBLE_DEVICES=1 python src/RunTask.py \
--task_id 1 \
--model_source hf \
--model_name /data/models/Qwen2.5-7B-Instruct \
--option

# Evaluation
# CUDA_VISIBLE_DEVICES=1 python src/RunEval.py \
# --task_id 1 \
# --model_list Qwen2.5-7B-Instruct gpt-4o \
# --option \