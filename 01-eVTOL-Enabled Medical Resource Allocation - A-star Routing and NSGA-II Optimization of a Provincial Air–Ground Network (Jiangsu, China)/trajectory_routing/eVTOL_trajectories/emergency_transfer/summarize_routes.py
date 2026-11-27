import pandas as pd
import os

# 1. 定义文件路径
input_file = "all_od_routes_summary.csv"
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
required_columns = ["来源医院名称", "转院偏好", "规划总距离_公里"]
missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    print(f"错误：文件中缺少必要列：{missing_columns}")
    exit()

# 4. 按"来源医院名称"分组统计（新增行数统计）
summary_df = df.groupby("来源医院名称").agg(
    记录行数=("来源医院名称", "count"),  # 新增：统计每个医院的行数
    转院偏好平均值=("转院偏好", "mean"),
    规划总距离平均值_公里=("规划总距离_公里", "mean")
).reset_index()

# 5. 保存统计结果（utf-8-sig确保Excel中文无乱码）
try:
    summary_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"统计完成！结果已保存至：{os.path.abspath(output_file)}")
    # 打印统计概况
    print(f"\n统计概况：")
    print(f"- 唯一来源医院数量：{len(summary_df)}")
    print(f"- 原始数据总行数：{len(df)}")
    print(f"- 整体转院偏好平均值：{df['转院偏好'].mean():.2f}")
    print(f"- 整体规划总距离平均值：{df['规划总距离_公里'].mean():.2f} 公里")
except Exception as e:
    print(f"保存文件失败：{e}")

# 打印前10行统计结果预览（方便查看行数列）
print("\n统计结果预览（前10行）：")
print(summary_df.head(10))