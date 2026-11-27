import os
from PIL import Image
from tqdm import tqdm

def crop_images(input_dir, output_dir, crop_height=360):
    """
    从指定目录读取图片，裁剪出上部指定高度的像素区域，然后保存到输出目录
    
    参数:
    input_dir (str): 输入图片目录
    output_dir (str): 输出图片目录
    crop_height (int): 需要保留的上部像素高度，默认为360
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有JPG文件
    jpg_files = [f for f in os.listdir(input_dir) 
                if f.lower().endswith('.jpg') or f.lower().endswith('.jpeg')]
    
    if not jpg_files:
        print(f"在目录 {input_dir} 中未找到JPG图片")
        return
    
    print(f"找到 {len(jpg_files)} 张JPG图片，开始处理...")
    
    # 使用tqdm显示进度条
    for filename in tqdm(jpg_files, desc="裁剪进度"):
        try:
            # 打开图片
            img_path = os.path.join(input_dir, filename)
            with Image.open(img_path) as img:
                # 获取图片尺寸
                width, height = img.size
                
                # 计算裁剪区域 (左, 上, 右, 下)
                left = 0
                top = 0                # 从顶部开始
                right = width
                bottom = crop_height   # 保留到第360像素
                
                # 裁剪图片
                cropped_img = img.crop((left, top, right, bottom))
                
                # 保存裁剪后的图片
                output_path = os.path.join(output_dir, filename)
                cropped_img.save(output_path)
                
        except Exception as e:
            print(f"处理图片 {filename} 时出错: {e}")
    
    print(f"所有图片处理完成！裁剪后的图片保存在: {output_dir}")

if __name__ == "__main__":
    # 输入和输出目录路径
    input_directory = r"E:\SchoolWork\三年级\景观生态规划\streetview_2025\cotai"
    output_directory = r"E:\SchoolWork\三年级\景观生态规划\streetview_2025\cotai_trimed"
    
    # 执行图片裁剪
    crop_images(input_directory, output_directory)