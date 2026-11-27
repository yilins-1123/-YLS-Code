import torch
import numpy as np
torch.serialization.add_safe_globals([
    np.core.multiarray.scalar,
    np.ndarray,
    np.dtype,
    np.float32,
    np.float64,
    np.int64,
])

from torch.utils.data import dataset
from tqdm import tqdm
import network
import utils
import os
import random
import argparse
from torch.utils import data
from datasets import VOCSegmentation, Cityscapes, cityscapes
from torchvision import transforms as T
from metrics import StreamSegMetrics

import torch
import torch.nn as nn
from PIL import Image
from glob import glob

def get_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="图片路径或目录")
    parser.add_argument("--dataset", type=str, default='cityscapes', choices=['voc', 'cityscapes'])
    parser.add_argument("--model", type=str, default='deeplabv3plus_mobilenet', help="模型类型")
    parser.add_argument("--ckpt", type=str, default="checkpoints/best_deeplabv3plus_mobilenet_cityscapes_os16.pth", help="权重路径")
    parser.add_argument("--save_val_results_to", type=str, required=True, help="结果保存目录")
    parser.add_argument("--crop_size", type=int, default=360, help="等比缩放的短边尺寸（保持纵横比）")
    parser.add_argument("--gpu_id", type=str, default='0', help="GPU ID")
    return parser

def main():
    opts = get_argparser().parse_args()
    print(f"参数: {opts}")

    # 数据集配置
    if opts.dataset.lower() == 'cityscapes':
        opts.num_classes = 19
        decode_fn = Cityscapes.decode_target
    else:
        opts.num_classes = 21
        decode_fn = VOCSegmentation.decode_target

    # 设备配置
    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载图片路径
    image_files = []
    if os.path.isdir(opts.input):
        for ext in ['png', 'jpg', 'jpeg']:
            image_files.extend(glob(os.path.join(opts.input, f"**/*.{ext}"), recursive=True))
    else:
        image_files.append(opts.input)
    
    print(f"找到 {len(image_files)} 张图片")
    if not image_files:
        print("错误: 未找到图片文件")
        return

    # 初始化模型
    model = network.modeling.__dict__[opts.model](
        num_classes=opts.num_classes,
        output_stride=16
    )
    if opts.model.endswith('plus') and opts.separable_conv:
        network.convert_to_separable_conv(model.classifier)
    utils.set_bn_momentum(model.backbone, momentum=0.01)

    # 加载权重（允许不安全加载以兼容旧模型）
    if os.path.isfile(opts.ckpt):
        checkpoint = torch.load(opts.ckpt, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        model = nn.DataParallel(model).to(device)
        print("模型权重加载成功")
    else:
        print(f"错误: 权重文件不存在 - {opts.ckpt}")
        return

    # 保持纵横比的预处理（仅缩放短边，不裁剪）
    transform = T.Compose([
        T.Resize(opts.crop_size),  # 等比缩放短边到crop_size，长边自动适配
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 创建输出目录
    os.makedirs(opts.save_val_results_to, exist_ok=True)
    print(f"结果将保存到: {opts.save_val_results_to}")

    # 推理过程
    model.eval()
    progress_bar = tqdm(image_files, desc="处理中", unit="张")
    
    with torch.no_grad():
        for img_path in progress_bar:
            try:
                img = Image.open(img_path).convert("RGB")
                original_size = img.size  # 保存原始尺寸
                
                # 等比缩放 + 归一化
                img_tensor = transform(img).unsqueeze(0).to(device)
                
                # 模型推理
                output = model(img_tensor)
                pred = output.max(1)[1].cpu().numpy()[0]
                
                # 转换为彩色分割图
                colorized = decode_fn(pred).astype("uint8")
                colorized_img = Image.fromarray(colorized)
                
                # 保存结果（可选：恢复原始尺寸，需模型支持任意尺寸输出）
                # 如果模型输出尺寸与输入不一致，需取消注释以下代码
                # colorized_img = colorized_img.resize(original_size, Image.NEAREST)
                
                save_path = os.path.join(opts.save_val_results_to, os.path.basename(img_path))
                colorized_img.save(save_path)
                progress_bar.set_postfix({"保存路径": save_path})
                
            except Exception as e:
                print(f"处理失败 - {img_path}: {str(e)}")
                continue

if __name__ == "__main__":
    main()