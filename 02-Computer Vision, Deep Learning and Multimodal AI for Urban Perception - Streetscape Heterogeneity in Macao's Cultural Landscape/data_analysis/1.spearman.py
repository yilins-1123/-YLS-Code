import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

# -------------------------- 核心配置与初始化 --------------------------
INPUT_CSV = "./分区数据汇总.csv"  # 修改：读取指定文件
OUTPUT_DIR = "./spearman"         # 修改：输出目录改为spearman
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 定义核心列组（修改：适配新的分析逻辑）
# X轴：GVI、SVI、BVI、RVI、CC、CH、HEI、MCEI（8个）
X_COLUMNS = ["GVI", "SVI", "BVI", "RVI", "CC", "CH", "HEI", "MCEI"]
# 三组Y轴：global系列、local_系列、AI系列（各6个）
Y_GROUPS = {
    "global": ["global_beautiful", "global_lively", "global_safety", "global_wealthy", "global_depressing", "global_boring"],
    "local_": ["local_beautiful", "local_lively", "local_safety", "local_wealthy", "local_depressing", "local_boring"],
    "AI": ["LLM_beautiful", "LLM_lively", "LLM_safety", "LLM_wealthy", "LLM_depressing", "LLM_boring"]
}

# -------------------------- 字体与绘图风格设置 --------------------------
# 全局设置Arial字体（解决跨平台字体问题）
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False  # 确保负号正常显示
plt.rcParams["svg.fonttype"] = "none"  # 导出SVG为可编辑矢量字体

# Seaborn风格配置（学术简洁风）
sns.set_style("white", {"axes.facecolor": "white", "grid.color": "#e0e0e0"})

# -------------------------- 数据读取与校验 --------------------------
df = pd.read_csv(INPUT_CSV, encoding='utf-8-sig')  # 增加编码兼容，避免中文乱码

# 校验所有必要列是否存在
all_required_cols = X_COLUMNS + sum(Y_GROUPS.values(), [])
missing_cols = [col for col in all_required_cols if col not in df.columns]
if missing_cols:
    raise ValueError(f"数据文件缺少必要列：{missing_cols}")

# 去除含缺失值的行（保证相关性计算有效性）
df_clean = df[all_required_cols].dropna()
print(f"数据清洗完成：原始{len(df)}行 → 有效{len(df_clean)}行")

# -------------------------- 批量分析与可视化 --------------------------
for group_name, y_cols in Y_GROUPS.items():
    # 1. 组合X和当前组的Y列，提取数据子集
    current_cols = X_COLUMNS + y_cols
    data_subset = df_clean[current_cols]
    
    # 2. 计算Spearman相关系数矩阵（核心修改：替换为spearman）
    corr_matrix = data_subset.corr(method="spearman").round(4)
    
    # 3. 仅保留X与Y的交叉相关部分（8×6矩阵，更聚焦核心分析）
    corr_matrix_filtered = corr_matrix.loc[X_COLUMNS, y_cols]
    
    # 4. 保存相关性矩阵到CSV
    csv_path = os.path.join(OUTPUT_DIR, f"{group_name}_spearman_corr.csv")
    corr_matrix_filtered.to_csv(csv_path, index=True)
    print(f"✅ 已保存 {group_name} 相关性矩阵：{csv_path}")
    
    # 5. 绘制8×6热图（适配新的矩阵维度）
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)  # 调整画布尺寸适配8×6矩阵
    
    # 绘制热图（使用发散色卡，中心值0，适配相关性[-1,1]）
    sns.heatmap(
        corr_matrix_filtered,
        ax=ax,
        annot=True,  # 显示相关系数数值
        fmt=".2f",  # 数值保留2位小数
        cmap="coolwarm",  # 学术常用红蓝发散色
        center=0,
        vmin=-1,
        vmax=1,
        square=False,  # 非正方形，适配8×6矩阵
        linewidths=0.5,  # 单元格边框宽度
        cbar_kws={
            "label": "Spearman Correlation Coefficient",  # 修改：标注为Spearman
            "shrink": 0.8,  # 缩小色条适配画布
            "pad": 0.05
        },
        annot_kws={
            "fontsize": 8,
            "fontfamily": "Arial"
        }
    )
    
    # 6. 图表美化（严格遵循学术出版要求）
    ax.set_title(f"Spearman Correlation: GVI-MCEI vs {group_name.capitalize()} Scores", 
                 fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("")
    ax.set_ylabel("")
    
    # 设置坐标轴标签（换行显示长名称）
    x_tick_labels = [label.replace("_", "\n") for label in y_cols]
    y_tick_labels = X_COLUMNS
    ax.set_xticklabels(x_tick_labels, fontsize=8, fontfamily="Arial", rotation=45, ha="right")
    ax.set_yticklabels(y_tick_labels, fontsize=8, fontfamily="Arial", rotation=0)
    
    # 调整布局（避免标签被截断）
    plt.tight_layout()
    
    # ========== 核心修改：弹出预览窗口 ==========
    plt.show()  # 显示热图预览窗口，关闭窗口后才会执行后续保存操作
    # ===========================================
    
    # 7. 保存SVG矢量图（学术出版首选格式）
    svg_path = os.path.join(OUTPUT_DIR, f"{group_name}_spearman_corr.svg")
    plt.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close(fig)  # 关闭画布释放内存
    print(f"✅ 已保存 {group_name} 热图：{svg_path}")

print("\n🎉 所有组的Spearman相关分析已完成！")