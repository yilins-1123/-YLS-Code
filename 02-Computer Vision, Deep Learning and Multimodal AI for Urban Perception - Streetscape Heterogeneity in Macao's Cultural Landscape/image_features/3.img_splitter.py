import os
from PIL import Image
import glob

# 输入和输出目录
input_dir = r'.\cotai_new'
output_dir = r'.\cotai_split'

# 确保输出目录存在
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 支持的图片格式
image_extensions = '*.jpg'

# 获取所有图片文件
image_files = []
image_files.extend(glob.glob(os.path.join(input_dir, image_extensions)))

print(f"找到 {len(image_files)} 张图片")

# 处理每张图片
for image_path in image_files:
    try:
        # 获取文件名（不包括扩展名）
        file_name = os.path.splitext(os.path.basename(image_path))[0]
        
        # 打开图片
        img = Image.open(image_path)
        
        # 获取原始尺寸
        width, height = img.size
        
        # 计算等比例放大后的尺寸，使长边为1600像素
        if width >= height:
            new_width = 1600
            new_height = int(height * (1600 / width))
        else:
            new_height = 1600
            new_width = int(width * (1600 / height))
        
        # 调整图片大小
        img = img.resize((new_width, new_height), Image.LANCZOS)
        
        # 计算裁剪区域（从下往上的第50-350像素）
        bottom = new_height - 50  # 底部边界（从下往上50像素）
        top = new_height - 350    # 顶部边界（从下往上350像素）
        
        # 裁剪图片
        cropped_img = img.crop((0, top, new_width, bottom))
        
        # 切分为4张图片
        for i in range(4):
            left = i * 400
            right = (i + 1) * 400
            
            # 如果超出图片宽度，使用图片实际宽度
            if right > new_width:
                # 处理图片宽度不足的情况
                if new_width < 1600:
                    # 创建一个新的400x300的白色背景图片
                    small_img = Image.new('RGB', (400, 300), (255, 255, 255))
                    # 计算有效区域宽度
                    valid_width = new_width - left
                    if valid_width > 0:
                        # 裁剪有效区域
                        valid_img = cropped_img.crop((left, 0, new_width, 300))
                        # 将有效区域粘贴到新图片上
                        small_img.paste(valid_img, (0, 0))
                else:
                    # 正常情况，使用实际宽度
                    small_img = cropped_img.crop((left, 0, new_width, 300))
                    # 创建一个新的400x300的白色背景图片
                    new_img = Image.new('RGB', (400, 300), (255, 255, 255))
                    # 将裁剪的图片粘贴到新图片上
                    new_img.paste(small_img, (0, 0))
                    small_img = new_img
            else:
                # 正常情况，直接裁剪
                small_img = cropped_img.crop((left, 0, right, 300))
            
            # 检查裁剪后的图片是否为空
            if small_img.getbbox() is None:
                print(f"警告: 图片 {file_name}_{i+1} 裁剪后为空，跳过保存")
                continue
            
            # 保存小图
            output_path = os.path.join(output_dir, f"{file_name}_{i+1}.jpg")
            small_img.save(output_path, quality=95)
        
        print(f"已处理: {file_name}")
    
    except Exception as e:
        print(f"处理图片 {image_path} 时出错: {e}")

print("所有图片处理完成!")
