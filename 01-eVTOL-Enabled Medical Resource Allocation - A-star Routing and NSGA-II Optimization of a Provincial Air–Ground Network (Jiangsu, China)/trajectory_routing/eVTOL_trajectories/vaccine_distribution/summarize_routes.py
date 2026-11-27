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

# 3. 检查必要列是否存在（新增检查"分发类型"列）
required_columns = ["起点名称", "航线距离_km", "分发类型"]
missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    print(f"错误：文件中缺少必要列：{missing_columns}")
    exit()

# 4. 定义分发类型对应的weight映射
distribution_weight = {
    "省疾控分发": 3,
    "市疾控分发": 2,
    "区疾控分发": 1
}

# 5. 为每条航线添加weight列（未知分发类型默认weight为0）
df["weight"] = df["分发类型"].map(distribution_weight).fillna(0)

# 6. 按"起点名称"分组统计（新增like字段：各航线weight的求和值）
summary_df = df.groupby("起点名称").agg(
    记录行数=("起点名称", "count"),  # 原有：统计每个起点的行数
    规划总距离平均值_公里=("航线距离_km", "mean"),  # 原有：距离平均值
    like=("weight", "sum")  # 新增：各航线weight的求和值
).reset_index()

# 7. 保存统计结果（utf-8-sig确保Excel中文无乱码）
try:
    summary_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"统计完成！结果已保存至：{os.path.abspath(output_file)}")
    # 打印统计概况（新增like相关统计）
    print(f"\n统计概况：")
    print(f"- 唯一来源医院数量：{len(summary_df)}")
    print(f"- 原始数据总行数：{len(df)}")
    print(f"- 整体规划总距离平均值：{df['航线距离_km'].mean():.2f} 公里")
    print(f"- 所有起点的like总和（总weight）：{summary_df['like'].sum():.0f}")
except Exception as e:
    print(f"保存文件失败：{e}")

# 打印前10行统计结果预览（方便查看行数列和like字段）
print("\n统计结果预览（前10行）：")
print(summary_df.head(10))