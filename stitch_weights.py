# import torch
# import os
# from safetensors.torch import load_file, save_file

# # 路径设置
# dir_task6 = "checkpoints/0713camoeV1/6_InternVL2-2B-flickr30k"
# dir_task9 = "checkpoints/0713camoeV1/9_InternVL2-2B-pmcvqa"

# print("正在读取权重...")
# state_task6 = load_file(os.path.join(dir_task6, "model.safetensors"))
# state_task9 = load_file(os.path.join(dir_task9, "model.safetensors"))

# # 任务6对应的专家索引是 5 (因为代码里是从 0 开始的: task_id - 1)
# EXPERT_IDX = "5"

# replaced_count = 0
# for key in state_task9.keys():
#     # 1. 拷贝视觉全局原型 (expert_prototypes 形状是 [20, dim])
#     if "expert_prototypes" in key:
#         state_task9[key][5] = state_task6[key][5].clone()
#         replaced_count += 1
        
#     # 2. 拷贝 MoE 专家的 LoRA 权重
#     # MoE层的名字通常包含 lora_A.default.5.weight 或 lora_B.default.5.weight
#     elif f"lora_A.default.{EXPERT_IDX}" in key or f"lora_B.default.{EXPERT_IDX}" in key:
#         if key in state_task6:
#             state_task9[key] = state_task6[key].clone()
#             replaced_count += 1

# print(f"成功移植了 {replaced_count} 个张量 (专家 6 的权重与原型) 到 Task 9 中！")

# # 将缝合后的完美权重覆盖保存回 Task 9
# output_path = os.path.join(dir_task9, "model.safetensors")
# save_file(state_task9, output_path)
# print("终极完美 Checkpoint 已保存至 Task 9！")




import torch
import os
from safetensors.torch import load_file, save_file

# 基础路径
base_dir = "checkpoints/0713camoeV1"
dir_task6 = os.path.join(base_dir, "6_InternVL2-2B-flickr30k")

print("正在读取 Task 6 的独立权重...")
state_task6 = load_file(os.path.join(dir_task6, "model.safetensors"))

# 需要被修复的后续 Checkpoint 列表
target_tasks = [
    "7_InternVL2-2B-vizwiz",
    "8_InternVL2-2B-kvqa",
    "9_InternVL2-2B-pmcvqa"
]

EXPERT_IDX = "5" # flickr30k 对应的专家索引 (task_id - 1)

for target_task in target_tasks:
    target_dir = os.path.join(base_dir, target_task)
    target_path = os.path.join(target_dir, "model.safetensors")
    
    if not os.path.exists(target_path):
        print(f"⚠️ 找不到 {target_task} 的权重文件，跳过...")
        continue
        
    print(f"\n正在修复 {target_task} ...")
    state_target = load_file(target_path)
    replaced_count = 0
    
    for key in list(state_target.keys()):
        # 1. 缝合原型池
        if "expert_prototypes" in key:
            state_target[key][5] = state_task6[key][5].clone()
            replaced_count += 1
            
        # 2. 缝合 MoE 层中的 LoRA 专家
        elif f"lora_A.default.{EXPERT_IDX}" in key or f"lora_B.default.{EXPERT_IDX}" in key:
            if key in state_task6:
                state_target[key] = state_task6[key].clone()
                replaced_count += 1
                
    print(f"[{target_task}] 成功注入 {replaced_count} 个张量！正在保存...")
    save_file(state_target, target_path)
    
print("\n🎉 所有后续 Checkpoint 均已完成 Task 6 的知识缝合，数据完美闭环！")