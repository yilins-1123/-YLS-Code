import cv2
import numpy as np
import os
import glob

# 修复路径问题：使用原始字符串（r''）避免转义字符解析错误
# 或者将反斜杠替换为正斜杠 /
image_folder = r'.\cotai_trimed'
image_folder_save = r'.\cotai_new'

# 确保保存文件夹存在，如果不存在则创建
os.makedirs(image_folder_save, exist_ok=True)

# 获取文件夹中所有jpg图片
image_paths = glob.glob(os.path.join(image_folder, '*.jpg'))

# 检查是否找到图片
if not image_paths:
    print(f"警告：在 {image_folder} 中未找到任何jpg图片，请检查路径是否正确！")


# 对LAB色彩空间的L通道进行直方图均衡化
def equalize_histogram_l_channel(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)  # 转换为LAB色彩空间
    l, a, b = cv2.split(lab)                    # 分离通道
    l_hist = cv2.equalizeHist(l)                # 对L通道进行直方图均衡化
    lab_hist = cv2.merge((l_hist, a, b))        # 合并通道
    img_hist = cv2.cvtColor(lab_hist, cv2.COLOR_LAB2BGR)  # 转换回BGR色彩空间
    return img_hist


# 使用OpenCV xphoto模块进行白平衡
def apply_white_balance(img):
    # 兼容不同OpenCV版本的写法，避免xphoto模块缺失报错
    try:
        wb = cv2.xphoto.createSimpleWB()  # 创建白平衡对象
        balanced_img = wb.balanceWhite(img)  # 应用白平衡
    except AttributeError:
        # 如果xphoto模块不可用，返回原图像并提示
        print("警告：cv2.xphoto模块不可用，跳过白平衡处理")
        balanced_img = img
    return balanced_img


# 预处理单张图片（增加异常处理）
def preprocess_image(image_path):
    # 读取图片（增加异常处理）
    img = cv2.imread(image_path)
    if img is None:
        print(f"错误：无法读取图片 {image_path}，请检查文件是否存在或路径是否正确")
        return
    
    try:
        # 应用直方图均衡化
        #img_eq = equalize_histogram_l_channel(img)
        # 应用白平衡
        img_balanced = apply_white_balance(img)
        # 构建保存路径
        save_filename = os.path.basename(image_path)
        save_path = os.path.join(image_folder_save, save_filename)
        # 保存处理后的图片
        cv2.imwrite(save_path, img_balanced)
        print(f"成功处理并保存：{save_path}")
    except Exception as e:
        print(f"处理图片 {image_path} 时出错：{str(e)}")


# 批量预处理所有图片
def batch_preprocess_images(image_paths):
    total = len(image_paths)
    print(f"开始处理 {total} 张图片...")
    for idx, path in enumerate(image_paths):
        print(f"正在处理第 {idx+1}/{total} 张：{path}")
        preprocess_image(path)
    print("批量处理完成！")


# 主程序入口
if __name__ == '__main__':
    batch_preprocess_images(image_paths)