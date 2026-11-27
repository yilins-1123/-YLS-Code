import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# 1. 读取原始数据
# 若文件编码为 gbk，将 encoding 改为 'gbk'
df = pd.read_csv('原始数据汇总.csv', encoding='utf-8')

# 2. 校验列数，避免索引越界
total_cols = df.shape[1]
if total_cols < 43:
    raise ValueError(f"数据文件仅包含 {total_cols} 列，不足 43 列，请检查文件！")

# 3. 选取第 2-43 列（索引 1 到 42）
cols_to_normalize = df.iloc[:, 1:43].copy()
print(f"待归一化的列数：{cols_to_normalize.shape[1]} 列（第2-43列）")

# 4. 初始化归一化器（MinMaxScaler 默认按列独立计算 min/max）
scaler = MinMaxScaler()

# 5. 按列独立归一化：每列使用自己的 min 和 max 计算
# fit_transform 会对每一列分别计算最小值和最大值，再进行归一化
normalized_data = scaler.fit_transform(cols_to_normalize)

# 6. 转换为 DataFrame，保留原列名
normalized_df = pd.DataFrame(normalized_data, columns=cols_to_normalize.columns)

# 7. 保留第1列（未归一化），合并后保存
final_df = pd.concat([df.iloc[:, 0], normalized_df], axis=1)

# 8. 保存结果（utf-8-sig 确保Excel打开中文无乱码）
final_df.to_csv('数据汇总.csv', index=False, encoding='utf-8-sig')

# 验证：打印前3列的原始最值和归一化后最值，证明按列独立处理
print("\n=== 按列归一化验证（前3列示例）===")
for col in cols_to_normalize.columns[:3]:
    original_min = cols_to_normalize[col].min()
    original_max = cols_to_normalize[col].max()
    norm_min = normalized_df[col].min()
    norm_max = normalized_df[col].max()
    print(f"列 {col}：原始最值 [{original_min:.2f}, {original_max:.2f}] → 归一化后 [{norm_min:.2f}, {norm_max:.2f}]")

print("\n归一化完成！结果已保存为 '数据汇总.csv'")