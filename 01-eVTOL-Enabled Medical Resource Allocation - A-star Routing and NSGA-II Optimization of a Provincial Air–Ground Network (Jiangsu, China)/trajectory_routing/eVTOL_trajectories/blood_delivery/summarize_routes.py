import pandas as pd
import os

# 1. 定义文件路径
input_file = "疫苗分发航线汇总.csv"
output_file = "信息统计.csv"

# 2. 读取CSV文件（兼容编码）
try:
    df = pd.read_csv(input_file, encoding='utf-8')
except UnicodeDecodeError:
    df = pd.read_csv(input_file, encoding='gbk')
except FileNotFoundError:
    print(f"错误：未找到文件 {input_file}，请检查文件路径是否正确")
    exit()

# 3. 检查必要列是否存在
required_columns = ["起点名称", "航线距离_km", "分发类型"]  # 新增检查"分发类型"列
missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    print(f"错误：文件中缺少必要列：{missing_columns}")
    exit()

# 4. 定义分发类型权重映射
distribution_weight = {
    "省中心配送": 3,
    "市中心配送": 2,
    "医院配送": 1
}

# 5. 新增权重列和like字段（加权概率）
# 匹配权重（处理可能的未知分发类型，默认权重0）
df["权重"] = df["分发类型"].map(distribution_weight).fillna(0)

# 计算加权概率（like字段）：
# 方式1：单个起点的权重占所有起点总权重的比例（全局占比）
total_weight = df["权重"].sum()
if total_weight == 0:
    df["like"] = 0.0
else:
    df["like"] = df["权重"] / total_weight  # 单个记录的加权概率

# 6. 按"起点名称"分组统计（新增权重和like字段的汇总）
summary_df = df.groupby("起点名称").agg(
    记录行数=("起点名称", "count"),  # 统计每个起点的行数
    规划总距离平均值_公里=("航线距离_km", "mean"),
    总权重=("权重", "sum"),  # 新增：每个起点的总权重
    加权概率总和=("like", "sum"),  # 新增：每个起点的like字段总和
    平均权重=("权重", "mean"),  # 新增：每个起点的平均权重
    平均加权概率=("like", "mean")  # 新增：每个起点的平均加权概率
).reset_index()

# 7. 保存统计结果（utf-8-sig确保Excel中文无乱码）
try:
    summary_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"统计完成！结果已保存至：{os.path.abspath(output_file)}")
    # 打印统计概况
    print(f"\n统计概况：")
    print(f"- 唯一来源医院数量：{len(summary_df)}")
    print(f"- 原始数据总行数：{len(df)}")
    print(f"- 整体规划总距离平均值：{df['航线距离_km'].mean():.2f} 公里")
    print(f"- 所有记录总权重：{total_weight:.2f}")
    print(f"- 所有记录加权概率总和：{df['like'].sum():.2f}")  # 理论上应为1.0（无未知分发类型时）
except Exception as e:
    print(f"保存文件失败：{e}")

# 打印前10行统计结果预览（方便查看行数列）
print("\n统计结果预览（前10行）：")
print(summary_df.head(10))

# 可选：打印原始数据前5行（含新增字段），验证计算结果
print("\n原始数据预览（含权重和like字段，前5行）：")
print(df[["起点名称", "分发类型", "权重", "like"]].head())