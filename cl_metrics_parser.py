import os
import re
import glob
import numpy as np

# ================= 配置区 =================
EXPERIMENT_PREFIX = "0731SE01camoe"#=====0717camoe=========0713camoeV1=======
RESULTS_DIR = "results"#=====results=========0717esults=======
SUMMARY_DIR = os.path.join(RESULTS_DIR, "summary")

# 严格对应你的 9 个任务顺序
TASK_ORDER = [
    "vizwiz_caption", "skvg", "textcaps", "iconqa", 
    "ocrvqa", "flickr30k", "vizwiz", "kvqa", "pmcvqa"
]

# 用于在日志中模糊匹配任务的关键词
DATASET_KEYWORDS = {
    "vizwiz_caption": ["vizwiz-caption-val", "caption-vizwiz"],
    "skvg": ["skvg_test"],
    "textcaps": ["textcaps-val"],
    "iconqa": ["iconqa_test"],
    "ocrvqa": ["ocrvqa_val", "ocrvqa_test"],
    "flickr30k": ["', 'flickr30k'"],
    "vizwiz": ["vizwiz_val", "vqa-vizwiz-val"],
    "kvqa": ["kvqa_test"],
    "pmcvqa": ["pmcvqa_test_clean"]
}
# ==========================================

def extract_score_from_line(line, task_key):
    """根据任务类型，使用正则强力提取分数"""
    score = None
    
    # 1. 提取 Caption 任务的 CIDEr (例如 vizwiz_caption, textcaps, flickr30k)
    if task_key in ["vizwiz_caption", "textcaps", "flickr30k"]:
        # 匹配: ('CIDEr', np.float64(0.4839)) 或 ('CIDEr', 0.4839)
        match = re.search(r"\('CIDEr',\s*(?:np\.float64\()?([\d\.]+)\)?\)", line)
        if match:
            score = float(match.group(1))
            
    # 2. 提取 Grounding 任务的 Precision (例如 skvg)
    elif task_key == "skvg":
        # 匹配: 'Precision @ 1: 0.25 \n'
        match = re.search(r"Precision @ 1:\s*([\d\.]+)", line)
        if match:
            score = float(match.group(1))
            
    # 3. 提取 VQA 任务的 Accuracy (例如 ocrvqa, kvqa) -> 字典格式
    elif "{'accuracy':" in line:
        # 匹配: {'accuracy': 0.375}
        match = re.search(r"'accuracy':\s*([\d\.]+)", line)
        if match:
            score = float(match.group(1))
            
    # 4. 提取直接给出的 Float (例如 summary 文件夹下的 iconqa, pmcvqa, vizwiz_val)
    else:
        # 匹配列表最后一个元素是数字: ['...', 'iconqa_test', 0.4375]
        match = re.search(r"\['[^']+',\s*'[^']+',\s*([\d\.]+)\]", line)
        if match:
            score = float(match.group(1))
            
    # 转换为百分制，和论文表格对齐 (例如 0.4839 -> 48.39)
    if score is not None:
        return score * 100.0
    return None

def build_matrix():
    N = len(TASK_ORDER)
    matrix = np.full((N, N), np.nan)
    
    # 抓取 results/ 和 results/summary/ 下所有的 txt 文件
    txt_files = glob.glob(os.path.join(RESULTS_DIR, f"{EXPERIMENT_PREFIX}_*.txt")) + \
                glob.glob(os.path.join(SUMMARY_DIR, f"{EXPERIMENT_PREFIX}_*.txt"))
                
    for txt_file in txt_files:
        # 解析文件名前缀，获取当前是第几个任务的模型 (1 到 9)
        filename = os.path.basename(txt_file)
        match = re.search(rf"{EXPERIMENT_PREFIX}_(\d+)_", filename)
        if not match:
            continue
        t_index = int(match.group(1)) - 1 # 转换为 0-8 的行索引
        
        with open(txt_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line.startswith("['"):
                    continue
                
                # 确定当前行测的是哪个测试集
                i_index = -1
                current_task_key = None
                for idx, task_key in enumerate(TASK_ORDER):
                    if any(kw in line for kw in DATASET_KEYWORDS[task_key]):
                        i_index = idx
                        current_task_key = task_key
                        break
                
                if i_index == -1:
                    continue
                    
                # 提取分数
                score = extract_score_from_line(line, current_task_key)
                
                if score is not None:
                    # 如果日志中有重复输出，覆盖保留最后一次
                    matrix[t_index, i_index] = score

    return matrix

def print_paper_style_metrics(matrix):
    N = len(TASK_ORDER)
    
    print("\n" + "="*80)
    print(f"{'Performance Matrix (A_t,i)':^80}")
    print("="*80)
    
    # 打印表头
    header = "".join([f"{t[:7]:>8}" for t in TASK_ORDER])
    print(f"{'Stage':>8} | {header}")
    print("-" * (11 + 8 * N))
    
    # 打印 9x9 矩阵
    for i in range(N):
        row_str = "".join([f"{matrix[i, j]:>8.2f}" if not np.isnan(matrix[i,j]) else "     NaN" for j in range(N)])
        print(f"Model {i+1}  | {row_str}")
        
    print("\n" + "="*80)
    print(f"{'Paper Metrics (Multiplied by 100)':^80}")
    print("="*80)
    
    # 1. Last: 矩阵最后一行
    last_scores = matrix[-1, :]
    
    # 2. AVG: 矩阵每一列的均值
    avg_scores = np.nanmean(matrix, axis=0)
    
    # 3. BWT: 按照论文公式 (18) 计算
    bwt_scores = []
    for i in range(N):
        if i == N - 1:
            # 最后一个任务没有 BWT
            bwt_scores.append(np.nan)
        else:
            # 计算当前任务初始得分与其后所有阶段得分差值的平均
            if not np.isnan(matrix[i, i]):
                diffs = []
                for t in range(i + 1, N):
                    if not np.isnan(matrix[t, i]):
                        diffs.append(matrix[t, i] - matrix[i, i])
                bwt_scores.append(np.nanmean(diffs) if diffs else np.nan)
            else:
                bwt_scores.append(np.nan)

    # 打印最终对照表
    print(f"{'Metric':<5} | " + " | ".join([f"{t[:7]:>6}" for t in TASK_ORDER]) + f" | {'Average':>7}")
    print("-" * 100)
    
    # 打印 AVG 行
    avg_str = " | ".join([f"{s:>6.2f}" for s in avg_scores])
    print(f"{'AVG':<5} | {avg_str} | {np.nanmean(avg_scores):>7.2f}")
    
    # 打印 Last 行
    last_str = " | ".join([f"{s:>6.2f}" for s in last_scores])
    print(f"{'Last':<5} | {last_str} | {np.nanmean(last_scores):>7.2f}")
    
    # 打印 BWT 行
    bwt_str = " | ".join([f"{s:>6.2f}" if not np.isnan(s) else f"{'-':>6}" for s in bwt_scores])
    # 注意：整体 BWT 的平均不包含最后一个任务的 NaN
    print(f"{'BWT':<5} | {bwt_str} | {np.nanmean(bwt_scores[:-1]):>7.2f}")
    print("="*100 + "\n")

if __name__ == "__main__":
    A_matrix = build_matrix()
    print_paper_style_metrics(A_matrix)