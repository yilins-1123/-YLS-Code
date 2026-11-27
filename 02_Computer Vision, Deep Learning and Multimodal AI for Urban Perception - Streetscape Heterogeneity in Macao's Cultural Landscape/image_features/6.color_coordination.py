import os
import cv2
import numpy as np
import pandas as pd
from itertools import combinations
from skimage import color

# ==============================
# 输入与输出路径
# ==============================

folders = [
    r"E:\SchoolWork\Grade 3\Landscape Ecological Planning\streetview_2025\cotai_new",
    r"E:\SchoolWork\Grade 3\Landscape Ecological Planning\streetview_2025\macau_new"
]

output_csv = r"E:\SchoolWork\Grade 3\Landscape Ecological Planning\streetview_2025\color_harmony.csv"

# ==============================
# 参数设置
# ==============================

bins = 8   # 每个维度颜色分箱数量（8x8x8）

# LAB理论最大色差
deltaE_max = np.sqrt((100)**2 + (255)**2 + (255)**2)

results = []

# ==============================
# 遍历图片
# ==============================

for folder in folders:
    print(f"\n正在处理文件夹：{folder}")  # 打印当前处理的文件夹
    for file in os.listdir(folder):

        if not file.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        path = os.path.join(folder, file)

        # 读取图片
        img = cv2.imread(path)

        if img is None:
            print(f"⚠️  读取失败：{file}")
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 转LAB
        lab = color.rgb2lab(img)

        pixels = lab.reshape(-1, 3)

        # ==============================
        # 构建3D颜色直方图
        # ==============================

        hist, edges = np.histogramdd(
            pixels,
            bins=(bins, bins, bins)
        )

        hist = hist.flatten()
        hist = hist / hist.sum()

        # 仅保留非零颜色
        valid = hist > 0
        S = hist[valid]

        # 获取对应颜色中心
        centers = []

        for i in range(len(hist)):
            if valid[i]:
                idx = np.unravel_index(i, (bins, bins, bins))

                L = (edges[0][idx[0]] + edges[0][idx[0]+1]) / 2
                a = (edges[1][idx[1]] + edges[1][idx[1]+1]) / 2
                b = (edges[2][idx[2]] + edges[2][idx[2]+1]) / 2

                centers.append([L, a, b])

        centers = np.array(centers)

        # ==============================
        # 计算CH
        # ==============================

        numerator = 0
        denominator = 0

        for (i, j) in combinations(range(len(S)), 2):

            Si = S[i]
            Sj = S[j]

            deltaE = np.linalg.norm(centers[i] - centers[j])

            numerator += Si * Sj * deltaE
            denominator += Si * Sj * deltaE_max

        if denominator == 0:
            CH = 0
        else:
            CH = 1 - numerator / denominator

        # ==============================
        # 核心修改：每处理一张就打印结果
        # ==============================
        print(f"✅ 已处理：{file} | 色彩和谐度 CH = {CH:.6f}")

        results.append([file, CH])

# ==============================
# 保存CSV
# ==============================

df = pd.DataFrame(results, columns=["image_name", "CH"])
df.to_csv(output_csv, index=False, encoding="utf-8-sig")

print("\n🎉 全部处理完成！CSV 已保存至：")
print(output_csv)