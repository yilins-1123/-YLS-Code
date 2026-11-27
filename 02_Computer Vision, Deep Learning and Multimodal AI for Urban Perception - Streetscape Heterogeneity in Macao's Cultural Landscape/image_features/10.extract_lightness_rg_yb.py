import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

def calculate_cielab(image_path):
    """
    计算单张图片的CIELAB颜色空间均值（L, a, b）
    :param image_path: 图片文件路径
    :return: (L_mean, a_mean, b_mean) 或 None（读取失败时）
    """
    try:
        # 读取图片（OpenCV默认读取为BGR格式）
        img = cv2.imread(image_path)
        if img is None:
            print(f"警告：无法读取图片 {image_path}")
            return None
        
        # 转换颜色空间：BGR -> LAB（OpenCV的LAB对应CIELAB，范围：L[0,255], a[0,255], b[0,255]）
        # 注意：OpenCV的LAB需要转换为标准CIELAB范围（L[0,100], a[-128,127], b[-128,127]）
        lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        
        # 分离通道并计算均值
        L = lab_img[:, :, 0] / 2.55  # 转换为标准L范围 [0,100]
        a = lab_img[:, :, 1] - 128   # 转换为标准a范围 [-128,127]
        b = lab_img[:, :, 2] - 128   # 转换为标准b范围 [-128,127]
        
        L_mean = np.mean(L)
        a_mean = np.mean(a)
        b_mean = np.mean(b)
        
        return (float(L_mean), float(a_mean), float(b_mean))
    
    except Exception as e:
        print(f"错误：处理图片 {image_path} 时出错 - {str(e)}")
        return None

def min_max_normalize(data_list):
    """
    Min-Max归一化：将数据缩放到 [0,1] 区间
    :param data_list: 待归一化的数值列表
    :return: 归一化后的列表
    """
    if len(data_list) == 0:
        return []
    min_val = min(data_list)
    max_val = max(data_list)
    if max_val == min_val:  # 避免除以0
        return [0.0] * len(data_list)
    return [(x - min_val) / (max_val - min_val) for x in data_list]

def process_folders(folder1, folder2, output_csv):
    """
    处理两个文件夹的图片，计算CIELAB并分别归一化，保存到CSV
    :param folder1: 第一个文件夹路径（macau_new）
    :param folder2: 第二个文件夹路径（cotai_new）
    :param output_csv: 输出CSV文件路径
    """
    # 定义支持的图片格式
    IMG_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    # 存储两个文件夹的原始数据和文件信息
    data_macau = []  # 格式：[(文件名, L, a, b), ...]
    data_cotai = []   # 格式：[(文件名, L, a, b), ...]
    
    # ---------------------- 第一步：处理macau_new文件夹 ----------------------
    print(f"开始处理文件夹：{folder1}")
    macau_path = Path(folder1)
    if not macau_path.exists():
        print(f"警告：文件夹 {folder1} 不存在！")
    else:
        for img_file in macau_path.iterdir():
            if img_file.suffix.lower() in IMG_EXTENSIONS:
                cielab_vals = calculate_cielab(str(img_file))
                if cielab_vals is not None:
                    data_macau.append((img_file.name, cielab_vals[0], cielab_vals[1], cielab_vals[2]))
    
    # ---------------------- 第二步：处理cotai_new文件夹 ----------------------
    print(f"开始处理文件夹：{folder2}")
    cotai_path = Path(folder2)
    if not cotai_path.exists():
        print(f"警告：文件夹 {folder2} 不存在！")
    else:
        for img_file in cotai_path.iterdir():
            if img_file.suffix.lower() in IMG_EXTENSIONS:
                cielab_vals = calculate_cielab(str(img_file))
                if cielab_vals is not None:
                    data_cotai.append((img_file.name, cielab_vals[0], cielab_vals[1], cielab_vals[2]))
    
    # ---------------------- 第三步：分别归一化 ----------------------
    # 处理macau_new的归一化
    macau_L = [x[1] for x in data_macau]
    macau_a = [x[2] for x in data_macau]
    macau_b = [x[3] for x in data_macau]
    
    macau_L_norm = min_max_normalize(macau_L)
    macau_a_norm = min_max_normalize(macau_a)
    macau_b_norm = min_max_normalize(macau_b)
    
    # 处理cotai_new的归一化
    cotai_L = [x[1] for x in data_cotai]
    cotai_a = [x[2] for x in data_cotai]
    cotai_b = [x[3] for x in data_cotai]
    
    cotai_L_norm = min_max_normalize(cotai_L)
    cotai_a_norm = min_max_normalize(cotai_a)
    cotai_b_norm = min_max_normalize(cotai_b)
    
    # ---------------------- 第四步：构建DataFrame并保存 ----------------------
    # 整理macau数据
    macau_df_rows = []
    for i, (filename, L, a, b) in enumerate(data_macau):
        macau_df_rows.append({
            'folder': 'macau_new',
            'filename': filename,
            'L_original': L,
            'a_original': a,
            'b_original': b,
            'L_normalized': macau_L_norm[i],
            'a_normalized': macau_a_norm[i],
            'b_normalized': macau_b_norm[i]
        })
    
    # 整理cotai数据
    cotai_df_rows = []
    for i, (filename, L, a, b) in enumerate(data_cotai):
        cotai_df_rows.append({
            'folder': 'cotai_new',
            'filename': filename,
            'L_original': L,
            'a_original': a,
            'b_original': b,
            'L_normalized': cotai_L_norm[i],
            'a_normalized': cotai_a_norm[i],
            'b_normalized': cotai_b_norm[i]
        })
    
    # 合并并保存
    all_df = pd.DataFrame(macau_df_rows + cotai_df_rows)
    all_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"处理完成！结果已保存到：{output_csv}")
    print(f"macau_new处理图片数：{len(data_macau)}")
    print(f"cotai_new处理图片数：{len(data_cotai)}")

if __name__ == "__main__":
    # 配置文件夹路径和输出文件路径（根据你的实际路径修改！）
    FOLDER_MACAU = "./macau_new"    # macau_new文件夹路径
    FOLDER_COTAI = "./cotai_new"    # cotai_new文件夹路径
    OUTPUT_CSV = "cielab.csv"       # 输出CSV文件名
    
    # 执行主函数
    process_folders(FOLDER_MACAU, FOLDER_COTAI, OUTPUT_CSV)