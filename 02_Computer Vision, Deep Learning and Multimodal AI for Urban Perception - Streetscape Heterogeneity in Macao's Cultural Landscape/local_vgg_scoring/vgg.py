import os
# 解决OpenMP库冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import VGG16_Weights
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import multiprocessing

# 配置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 自定义数据集类
class PlacePulseDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.image_dir = os.path.join(data_dir, "images")
        self.label_path = os.path.join(data_dir, "labels.csv")
        self.transform = transform
        
        # 读取标签数据
        try:
            self.labels_df = pd.read_csv(self.label_path)
        except Exception as e:
            raise FileNotFoundError(f"标签文件不存在或无法读取: {self.label_path}, 错误: {e}")
        
        # 提取唯一图片ID
        self.unique_image_ids = self.labels_df['image_id'].unique()
        print(f"加载数据集: {data_dir}，包含 {len(self.unique_image_ids)} 张图片")
        
        # 整理6个维度的评分
        self.score_dict = {}
        for img_id in self.unique_image_ids:
            img_scores = self.labels_df[self.labels_df['image_id'] == img_id]
            img_scores = img_scores.sort_values(by='dimension')  # 按维度1-6排序
            scores = img_scores['score'].values.astype(np.float32)
            
            # 验证评分维度完整性
            if len(scores) != 6:
                raise ValueError(f"图片 {img_id} 评分维度不完整，预期6个，实际{len(scores)}个")
            self.score_dict[img_id] = scores

    def __len__(self):
        return len(self.unique_image_ids)

    def __getitem__(self, idx):
        img_id = self.unique_image_ids[idx]
        img_path = os.path.join(self.image_dir, f"{img_id}.jpg")
        
        # 读取图片
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            raise FileNotFoundError(f"图片文件不存在或无法读取: {img_path}, 错误: {e}")
        
        # 应用数据变换
        if self.transform:
            image = self.transform(image)
            
        # 获取评分
        scores = self.score_dict[img_id]
        scores = torch.from_numpy(scores)
        
        return image, scores, img_id

# 定义VGG模型
class VGGScoreModel(nn.Module):
    def __init__(self, num_outputs=6):
        super(VGGScoreModel, self).__init__()
        # 使用最新API加载预训练权重
        self.vgg = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        
        # 冻结部分卷积层（只微调最后20层）
        for param in list(self.vgg.features.parameters())[:-20]:
            param.requires_grad = False
            
        # 替换输出层为6个维度
        in_features = self.vgg.classifier[6].in_features
        self.vgg.classifier[6] = nn.Linear(in_features, num_outputs)
        
    def forward(self, x):
        return self.vgg(x)

# 训练函数
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    
    for images, scores, _ in tqdm(loader, desc="训练"):
        images = images.to(device)
        scores = scores.to(device)
        
        # 清零梯度
        optimizer.zero_grad()
        
        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, scores)
        
        # 反向传播与优化
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * images.size(0)
    
    return total_loss / len(loader.dataset)

# 验证/测试函数
def evaluate(model, loader, criterion, device, is_test=False):
    model.eval()
    total_loss = 0.0
    all_outputs = []
    all_scores = []
    all_img_ids = []
    
    with torch.no_grad():  # 关闭梯度计算
        for images, scores, img_ids in tqdm(loader, desc="验证" if not is_test else "测试"):
            images = images.to(device)
            scores = scores.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, scores)
            
            total_loss += loss.item() * images.size(0)
            all_outputs.append(outputs.cpu().numpy())
            all_scores.append(scores.cpu().numpy())
            all_img_ids.extend(img_ids)
    
    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, np.vstack(all_outputs), np.vstack(all_scores), all_img_ids

# 主函数
def main():
    # 路径设置（根据实际情况修改）
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "labelled_img")
    train_dir = os.path.join(base_dir, "train")
    test_dir = os.path.join(base_dir, "test")
    val_dir = os.path.join(base_dir, "val")

    # 超参数
    batch_size = 8
    epochs = 30
    lr = 1e-4
    img_size = (224, 224)  # 适配1024×360输入

    # 数据预处理
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomHorizontalFlip(p=0.5),  # 数据增强
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet均值
            std=[0.229, 0.224, 0.225]    # ImageNet标准差
        )
    ])

    # 创建数据集和数据加载器（Windows下num_workers=0）
    try:
        train_dataset = PlacePulseDataset(train_dir, transform)
        test_dataset = PlacePulseDataset(test_dir, transform)
        val_dataset = PlacePulseDataset(val_dir, transform)

        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=0,  # 解决Windows多进程问题
            pin_memory=True if device.type == 'cuda' else False
        )
        test_loader = DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=0,
            pin_memory=True if device.type == 'cuda' else False
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=0,
            pin_memory=True if device.type == 'cuda' else False
        )
    except Exception as e:
        print(f"数据集初始化失败: {e}")
        return

    # 初始化模型、损失函数和优化器
    model = VGGScoreModel(num_outputs=6).to(device)
    criterion = nn.MSELoss()  # 多维度回归损失
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=1e-5  # 正则化减轻过拟合
    )

    # 学习率调度器（无verbose参数，兼容旧版本PyTorch）
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=3
    )

    # 训练过程
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    model_save_path = os.path.join(base_dir, "vgg_placepulse_model.pth")

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 30)
        
        # 训练
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)
        print(f"训练损失: {train_loss:.4f}")
        
        # 验证
        val_loss, _, _, _ = evaluate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        print(f"验证损失: {val_loss:.4f}")
        
        # 学习率调整
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        if new_lr != old_lr:
            print(f"学习率调整: {old_lr:.6f} -> {new_lr:.6f}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_save_path)
            print(f"保存最佳模型 (验证损失: {best_val_loss:.4f})")

    # 绘制损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='训练损失')
    plt.plot(val_losses, label='验证损失')
    plt.title('训练和验证损失曲线')
    plt.xlabel('Epoch')
    plt.ylabel('MSE损失')
    plt.legend()
    plt.grid(linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(base_dir, 'loss_curve.png'))
    plt.close()
    print(f"损失曲线已保存至 {os.path.join(base_dir, 'loss_curve.png')}")

    # 测试最佳模型
    print("\n使用最佳模型测试...")
    model.load_state_dict(torch.load(model_save_path))
    test_loss, test_outputs, test_scores, test_img_ids = evaluate(
        model, test_loader, criterion, device, is_test=True
    )
    print(f"测试集平均损失: {test_loss:.4f}")

    # 各维度MSE计算
    dim_names = ['魅力感', '活力感', '安全感', '富裕感', '压抑感', '无聊感']
    dim_mse = [np.mean((test_outputs[:, i] - test_scores[:, i])**2) for i in range(6)]
    
    for name, mse in zip(dim_names, dim_mse):
        print(f"{name} MSE: {mse:.4f}")

    # 保存结果
    pd.DataFrame({
        '维度': dim_names,
        'MSE': dim_mse
    }).to_csv(os.path.join(base_dir, 'dimension_mse.csv'), index=False)
    
    # 保存预测结果
    result_df = pd.DataFrame({'图片ID': test_img_ids})
    for i, name in enumerate(dim_names):
        result_df[f'预测_{name}'] = test_outputs[:, i]
        result_df[f'真实_{name}'] = test_scores[:, i]
    result_df.to_csv(os.path.join(base_dir, 'test_predictions.csv'), index=False)

    print("\n训练完成！模型保存路径:")
    print(model_save_path)

# Windows兼容性处理
if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
    