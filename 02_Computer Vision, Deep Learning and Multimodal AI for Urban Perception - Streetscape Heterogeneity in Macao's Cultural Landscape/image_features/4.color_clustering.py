import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from sklearn.cluster import KMeans


def convert_rgb_to_hsv(rgb_colors):
    """将 RGB 颜色转换为 HSV 颜色空间"""
    rgb_colors = rgb_colors.reshape((-1, 1, 3)).astype(np.uint8)  # 确保数据类型正确
    hsv_colors = cv2.cvtColor(rgb_colors, cv2.COLOR_RGB2HSV)
    return hsv_colors.reshape((-1, 3))


def sort_colors_by_hue(colors):
    """将颜色按 HSV 色相排序"""
    hsv_colors = convert_rgb_to_hsv(colors)
    # 根据 HSV 中的色相（H值）排序，色相范围通常是0-180或0-360
    sorted_indices = np.argsort(hsv_colors[:, 0])
    return colors[sorted_indices]


def extract_dominant_colors(image, k=20):
    """使用K-Means聚类提取图像的主要颜色"""
    pixels = np.float32(image.reshape(-1, 3))
    kmeans = KMeans(n_clusters=k, random_state=42)  # 固定随机种子保证结果可复现
    labels = kmeans.fit_predict(pixels)
    palette = kmeans.cluster_centers_
    return palette


def recluster_colors(colors, k):
    """使用K-Means聚类将颜色数量减少到k"""
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(colors)
    new_palette = kmeans.cluster_centers_
    return new_palette


def analyze_folder(folder_path, brightness_threshold=80):
    """分析文件夹中的所有图像并提取主要颜色，排除黑色像素点。
    
    参数:
    folder_path -- 要分析的文件夹路径。
    brightness_threshold -- 亮度阈值，用于排除黑色像素点。
    """
    all_dominant_colors = []
    # 遍历文件夹内所有jpg图片（可根据需要添加jpeg/png等格式）
    img_files = list(Path(folder_path).glob('*.jpg'))
    if not img_files:
        print("警告：文件夹中未找到jpg格式图片！")
        return np.array(all_dominant_colors)
    
    for img_file in img_files:
        img = cv2.imread(str(img_file))
        if img is None:
            print(f"跳过无法读取的图片：{img_file}")
            continue
        
        # 移除图片缩放步骤，保留原始400x300尺寸
        # 将图像从BGR转换为RGB，因为OpenCV默认使用BGR
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 将RGB图像转换为灰度图像，然后检查亮度
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        
        # 找到所有亮度高于阈值的像素点
        mask = img_gray > brightness_threshold
        bright_pixels = img_rgb[mask]
        
        # 如果图像中有亮度足够的像素点，则进行聚类
        if bright_pixels.size > 0:
            dominant_colors = extract_dominant_colors(bright_pixels)
            all_dominant_colors.append(dominant_colors)
        else:
            # 如果没有足够亮的像素点，则跳过这张图片
            print(f"图片{img_file}无足够亮的像素点，已跳过")
            continue

    return np.array(all_dominant_colors)


def plot_color_spectrum(colors, title, output_folder):
    """绘制单行颜色谱图"""
    # 确保颜色数组形状正确并且归一化
    colors = colors.reshape((1, -1, 3)) / 255
    plt.figure(figsize=(12, 2))  # 图片宽度为12英寸，高度为2英寸
    plt.imshow(colors, aspect='auto')  # aspect='auto'表示不保持纵横比
    plt.axis('off')  # 关闭坐标轴
    plt.title(title, fontsize=12)
    plt.tight_layout()  # 调整布局
    
    # 确保输出文件夹存在
    os.makedirs(output_folder, exist_ok=True)
    output_path = os.path.join(output_folder, f"{title}.png")
    plt.savefig(output_path, dpi=300, transparent=True, bbox_inches='tight')  # 去除多余空白
    plt.close()  # 关闭画布释放内存
    print(f"颜色谱图已保存至：{output_path}")


# -------------------------- 核心配置（根据需要调整） --------------------------
INPUT_FOLDER = r".\macau_split"  # 输入图片文件夹
OUTPUT_FOLDER = "macau_color_analysis"  # 输出结果文件夹（会自动创建）
TARGET_COLOR_NUM = 20  # 最终要提取的主色数量
BRIGHTNESS_THRESHOLD = 80  # 亮度阈值（过滤暗像素）

# -------------------------- 执行分析流程 --------------------------
if __name__ == "__main__":
    # 1. 分析文件夹内所有图片，提取主色
    print(f"开始分析文件夹：{INPUT_FOLDER}")
    all_colors = analyze_folder(INPUT_FOLDER, BRIGHTNESS_THRESHOLD)
    
    if all_colors.size == 0:
        print("错误：未提取到任何有效颜色，请检查图片路径或亮度阈值！")
    else:
        # 2. 聚合所有图片的主色并重新聚类为目标数量
        aggregated_colors = np.vstack(all_colors)
        print(f"聚合后总颜色数量：{len(aggregated_colors)}，开始重新聚类为{TARGET_COLOR_NUM}种主色...")
        final_colors = recluster_colors(aggregated_colors, TARGET_COLOR_NUM)
        
        # 3. 按色相排序颜色
        sorted_final_colors = sort_colors_by_hue(final_colors)
        
        # 4. 绘制并保存颜色谱图
        plot_color_spectrum(
            sorted_final_colors,
            title="macau_streetview_color_spectrum",
            output_folder=OUTPUT_FOLDER
        )
        
        # 5. 可选：保存主色数值到文本文件
        color_txt_path = os.path.join(OUTPUT_FOLDER, "dominant_colors.txt")
        np.savetxt(color_txt_path, sorted_final_colors, fmt='%.0f', header='RGB颜色值（按色相排序）')
        print(f"主色数值已保存至：{color_txt_path}")
        
        print("\n==================== 分析完成 ====================")