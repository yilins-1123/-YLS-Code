import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

# -------------------------- 核心配置与初始化 --------------------------
INPUT_CSV = "./数据汇总.csv"
OUTPUT_DIR = "./pearson"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 定义六组感知维度（与列名后缀一致）
DIMENSIONS = ["beautiful", "lively", "safety", "wealthy", "depressing", "boring"]
# 定义固定的打分来源顺序（确保6×6矩阵行列一致）
SOURCES = ["global", "local", "GPT", "GEMINI", "QWEN", "DOUBAO"]
# 构建完整列名（如 global_beautiful, local_beautiful...）
COLUMNS = [f"{src}_{dim}" for dim in DIMENSIONS for src in SOURCES]

# -------------------------- 字体与绘图风格设置 --------------------------
# 全局设置Arial字体（解决跨平台字体问题）
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False  # 确保负号正常显示
plt.rcParams["svg.fonttype"] = "none"  # 导出SVG为可编辑矢量字体

# Seaborn风格配置（学术简洁风）
sns.set_style("white", {"axes.facecolor": "white", "grid.color": "#e0e0e0"})

# -------------------------- 数据读取与校验 --------------------------
df = pd.read_csv(INPUT_CSV)

# 校验必要列是否存在
missing_cols = [col for col in COLUMNS if col not in df.columns]
if missing_cols:
    raise ValueError(f"数据文件缺少必要列：{missing_cols}")

# 去除含缺失值的行（保证相关性计算有效性）
df_clean = df[COLUMNS].dropna()
print(f"数据清洗完成：原始{len(df)}行 → 有效{len(df_clean)}行")

# -------------------------- 批量分析与可视化 --------------------------
for dim in DIMENSIONS:
    # 1. 提取当前维度的6个打分列
    current_cols = [f"{src}_{dim}" for src in SOURCES]
    data_subset = df_clean[current_cols]
    
    # 2. 计算皮尔逊相关系数矩阵（保留4位小数）
    corr_matrix = data_subset.corr(method="pearson").round(4)
    
    # 3. 保存相关性矩阵到CSV
    csv_path = os.path.join(OUTPUT_DIR, f"{dim}.csv")
    corr_matrix.to_csv(csv_path, index=True)
    print(f"✅ 已保存 {dim} 相关性矩阵：{csv_path}")
    
    # 4. 绘制6×6下半三角热图
    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
    
    # ======================================
    # ✅ 已修复：加上 k=1 保留对角线！
    # ======================================
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    
    # 绘制热图
    sns.heatmap(
        corr_matrix,
        mask=mask,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={
            "label": "Pearson Correlation Coefficient",
            "shrink": 0.8,
            "pad": 0.05
        },
        annot_kws={
            "fontsize": 8,
            "fontfamily": "Arial"
        }
    )
    
    # 5. 图表美化
    ax.set_title(f"Correlation Matrix of {dim.capitalize()} Scores", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("")
    ax.set_ylabel("")
    
    tick_labels = [label.replace("_", "\n") for label in SOURCES]
    ax.set_xticklabels(tick_labels, fontsize=10, fontfamily="Arial", rotation=0)
    ax.set_yticklabels(tick_labels, fontsize=10, fontfamily="Arial", rotation=0)
    
    plt.tight_layout()
    
    # 6. 保存图片
    svg_path = os.path.join(OUTPUT_DIR, f"{dim}.svg")
    plt.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"✅ 已保存 {dim} 热图：{svg_path}")

print("\n🎉 所有维度的皮尔逊相关分析已完成！")