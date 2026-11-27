import os
import cv2
import numpy as np
import pandas as pd
from skimage import color

# ==============================================
# 配置（完全按你的要求）
# ==============================================
folders = [
    "./cotai_new",
    "./macau_new"
]
output_dir = "./colorcomplexity"
bins = 8                   # 论文要求
L_min = 50                 # 亮度过滤阈值（L > 50）

# ==============================================
# 确保输出文件夹存在
# ==============================================
os.makedirs(output_dir, exist_ok=True)

# ==============================================
# 色彩复杂度 CC 计算（100% 贴合论文 + 亮度过滤）
# ==============================================
def calculate_color_complexity(img_path, bins=8, L_min=0):
    # 读取图片
    img = cv2.imread(img_path)
    if img is None:
        return np.nan, 0

    # BGR → RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 转标准 LAB 空间（0~100, -128~127, -128~127）
    lab = color.rgb2lab(img_rgb)

    # ===================== 亮度过滤 =====================
    # 只保留亮度 L > L_min 的像素
    mask = lab[..., 0] > L_min
    pixels = lab[mask]

    if len(pixels) == 0:
        return 0.0, 0

    # ===================== 3D 颜色直方图 =====================
    hist, _ = np.histogramdd(
        pixels,
        bins=bins,
        range=[[0, 100], [-128, 127], [-128, 127]]
    )

    # 归一化概率 p_i
    hist = hist.flatten()
    p = hist / hist.sum()
    p = p[p > 0]

    # ===================== 香农熵（CC） =====================
    cc = -np.sum(p * np.log(p))
    num_colors = len(p)

    return cc, num_colors

# ==============================================
# 批量处理
# ==============================================
all_results = []

for folder in folders:
    if not os.path.exists(folder):
        print(f"⚠️  文件夹不存在：{folder}")
        continue

    print(f"\n📂 正在处理：{folder}")

    for filename in os.listdir(folder):
        if not filename.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        path = os.path.join(folder, filename)
        cc, num_colors = calculate_color_complexity(path, bins, L_min)

        print(f"✅ {filename} | 主色数={num_colors:3d} | CC={cc:.4f}")
        all_results.append({
            "image": filename,
            "folder": os.path.basename(folder),
            "color_complexity_CC": round(cc, 6),
            "main_colors": num_colors
        })

# ==============================================
# 保存 CSV
# ==============================================
df = pd.DataFrame(all_results)
output_csv = os.path.join(output_dir, "color_complexity_results.csv")
df.to_csv(output_csv, index=False, encoding="utf-8-sig")

print("\n🎉 全部完成！")
print(f"📄 结果已保存到：{output_csv}")