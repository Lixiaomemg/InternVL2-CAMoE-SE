import os
import re
import glob
import numpy as np

# ================= 配置区（fast 探路版：4 任务） =================
EXPERIMENT_PREFIX = "fast4"          # 与 fast_val.sh 的 FAST_PREFIX 一致
RESULTS_DIR = "fast_results"         # fast_val.sh 输出的 summary txt 所在目录
SUMMARY_DIR = os.path.join(RESULTS_DIR, "summary")

# 严格对应 fast 实验的 4 个任务顺序（= fast_train.sh 训练顺序）
TASK_ORDER = [
    "vizwiz_caption", "skvg", "textcaps", "kvqa"
]

# 用于在日志中模糊匹配任务的关键词
DATASET_KEYWORDS = {
    "vizwiz_caption": ["vizwiz-caption-val"],
    "skvg": ["skvg_test"],
    "textcaps": ["textcaps-val"],
    "kvqa": ["kvqa_test"],
}
# ================================================================

def extract_score_from_line(line, task_key):
    """根据任务类型，使用正则强力提取分数"""
    score = None

    # 1. 提取 Caption 任务的 CIDEr (例如 vizwiz_caption, textcaps)
    if task_key in ["vizwiz_caption", "textcaps"]:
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

    # 3. 提取 VQA 任务的 Accuracy (例如 kvqa) -> 字典格式
    elif "{'accuracy':" in line:
        # 匹配: {'accuracy': 0.375}
        match = re.search(r"'accuracy':\s*([\d\.]+)", line)
        if match:
            score = float(match.group(1))

    # 转换为百分制，和论文表格对齐 (例如 0.4839 -> 48.39)
    if score is not None:
        return score * 100.0
    return None

def build_matrix():
    N = len(TASK_ORDER)
    matrix = np.full((N, N), np.nan)

    txt_files = glob.glob(os.path.join(RESULTS_DIR, f"{EXPERIMENT_PREFIX}_*.txt")) + \
                glob.glob(os.path.join(SUMMARY_DIR, f"{EXPERIMENT_PREFIX}_*.txt"))

    for txt_file in txt_files:
        filename = os.path.basename(txt_file)
        match = re.search(rf"{EXPERIMENT_PREFIX}_(\d+)_", filename)
        if not match:
            continue
        t_index = int(match.group(1)) - 1  # 转换为 0 起的行索引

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

                score = extract_score_from_line(line, current_task_key)
                if score is not None:
                    # 如果日志中有重复输出，覆盖保留最后一次
                    matrix[t_index, i_index] = score

    return matrix

def print_paper_style_metrics(matrix):
    N = len(TASK_ORDER)

    print("\n" + "="*80)
    print(f"{'Performance Matrix (A_t,i) — FAST (4 tasks)':^80}")
    print("="*80)

    header = "".join([f"{t[:7]:>8}" for t in TASK_ORDER])
    print(f"{'Stage':>8} | {header}")
    print("-" * (11 + 8 * N))

    for i in range(N):
        row_str = "".join([f"{matrix[i, j]:>8.2f}" if not np.isnan(matrix[i,j]) else "     NaN" for j in range(N)])
        print(f"Model {i+1}  | {row_str}")

    print("\n" + "="*80)
    print(f"{'Paper Metrics (Multiplied by 100)':^80}")
    print("="*80)

    last_scores = matrix[-1, :]
    avg_scores = np.nanmean(matrix, axis=0)

    bwt_scores = []
    for i in range(N):
        if i == N - 1:
            bwt_scores.append(np.nan)
        else:
            if not np.isnan(matrix[i, i]):
                diffs = []
                for t in range(i + 1, N):
                    if not np.isnan(matrix[t, i]):
                        diffs.append(matrix[t, i] - matrix[i, i])
                bwt_scores.append(np.nanmean(diffs) if diffs else np.nan)
            else:
                bwt_scores.append(np.nan)

    print(f"{'Metric':<5} | " + " | ".join([f"{t[:7]:>6}" for t in TASK_ORDER]) + f" | {'Average':>7}")
    print("-" * 100)

    avg_str = " | ".join([f"{s:>6.2f}" for s in avg_scores])
    print(f"{'AVG':<5} | {avg_str} | {np.nanmean(avg_scores):>7.2f}")

    last_str = " | ".join([f"{s:>6.2f}" for s in last_scores])
    print(f"{'Last':<5} | {last_str} | {np.nanmean(last_scores):>7.2f}")

    bwt_str = " | ".join([f"{s:>6.2f}" if not np.isnan(s) else f"{'-':>6}" for s in bwt_scores])
    print(f"{'BWT':<5} | {bwt_str} | {np.nanmean(bwt_scores[:-1]):>7.2f}")
    print("="*100 + "\n")

if __name__ == "__main__":
    A_matrix = build_matrix()
    print_paper_style_metrics(A_matrix)
