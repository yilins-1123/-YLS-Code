import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# ===================== 核心函数：纯手动计算VIF =====================
def calculate_vif_manual(df, target_cols):
    # 数据清洗：删除缺失值
    df_vif = df[target_cols].copy().dropna()
    # 检查数值类型
    if not np.issubdtype(df_vif.dtypes.values[0], np.number):
        raise ValueError("所有目标字段必须是数值型！")
    
    vif_results = []
    for col in df_vif.columns:
        # 构建自变量（除当前列外的所有列）
        X = df_vif.drop(columns=[col])
        # 因变量（当前列）
        y = df_vif[col]
        
        # 添加常数项
        X = np.hstack([np.ones((len(X), 1)), X.values])
        
        # 计算回归系数（最小二乘法）
        try:
            beta = np.linalg.inv(X.T @ X) @ X.T @ y
            # 计算预测值
            y_pred = X @ beta
            # 计算R²
            ss_total = np.sum((y - y.mean()) **2)
            ss_resid = np.sum((y - y_pred)** 2)
            r_squared = 1 - (ss_resid / ss_total)
            
            # 计算VIF（处理R²=1的极端情况）
            if r_squared >= 1:
                vif = np.inf
            else:
                vif = 1 / (1 - r_squared)
            vif_results.append({"变量名": col, "VIF值": round(vif, 4)})
        except np.linalg.LinAlgError:
            vif_results.append({"变量名": col, "VIF值": np.inf})
    
    return pd.DataFrame(vif_results)

# ===================== 相关系数筛选 + VIF迭代删除 =====================
def get_var_no_colinear_by_corr(df, corr_cutoff=0.8):
    """基于相关系数筛选变量"""
    corr_matrix = df.corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = []
    for col in upper_tri.columns:
        if col in to_drop:
            continue
        high_corr_vars = upper_tri[col][upper_tri[col] > corr_cutoff].index.tolist()
        if high_corr_vars:
            high_corr_vars.append(col)
            to_drop.extend(high_corr_vars[1:])
    to_drop = list(set(to_drop))
    remain_cols = [col for col in df.columns if col not in to_drop]
    
    print(f"\n=== 相关系数筛选结果 ===")
    print(f"相关系数阈值：{corr_cutoff}")
    print(f"删除的高相关变量：{to_drop}")
    print(f"保留的变量：{remain_cols}")
    return remain_cols

def vif_iterative_drop_manual(X, vif_thres=10.0):
    """迭代删除高VIF变量（纯手动计算）"""
    X_copy = X.copy()
    dropped = True
    
    print(f"\n=== VIF迭代删除结果 ===")
    print(f"VIF阈值：{vif_thres}")
    
    while dropped:
        vif_df = calculate_vif_manual(X_copy, X_copy.columns)
        vif_sorted = vif_df.sort_values("VIF值", ascending=False)
        max_vif = vif_sorted["VIF值"].iloc[0] if len(vif_sorted) > 0 else 0
        
        if max_vif > vif_thres and not np.isinf(max_vif):
            drop_var = vif_sorted["变量名"].iloc[0]
            print(f"删除变量：{drop_var} | VIF值：{max_vif}")
            X_copy = X_copy.drop(columns=[drop_var])
        else:
            dropped = False
    
    # 打印最终VIF
    if not X_copy.empty:
        final_vif = calculate_vif_manual(X_copy, X_copy.columns)
        print(f"\n最终保留变量及VIF值：")
        print(final_vif.to_string(index=False))
    else:
        print("⚠️  所有变量均被删除！")
    return X_copy.columns.tolist()

# ===================== 主函数 =====================
def main():
    # 配置参数
    file_path = "./分区数据汇总.csv"
    target_cols = ["GVI", "SVI", "BVI", "RVI", "CC", "CH", "heritage_poi", "casino_poi"]
    corr_cutoff = 0.8
    vif_thres = 10.0

    # 读取数据
    try:
        df = pd.read_csv(file_path, encoding="utf-8-sig")
        print(f"✅ 成功读取数据，共 {len(df)} 行")
    except FileNotFoundError:
        print(f"❌ 错误：文件 {file_path} 未找到")
        return
    except Exception as e:
        print(f"❌ 读取数据失败：{str(e)}")
        return

    # 检查字段
    missing_cols = [col for col in target_cols if col not in df.columns]
    if missing_cols:
        print(f"❌ 错误：缺少字段 {missing_cols}")
        return

    # 数据清洗
    df_target = df[target_cols].copy().dropna()
    print(f"\n✅ 数据清洗完成，有效样本数：{len(df_target)}")

    # 第一步：相关系数筛选
    corr_remain = get_var_no_colinear_by_corr(df_target, corr_cutoff)
    if not corr_remain:
        return

    # 第二步：VIF迭代删除
    final_remain = vif_iterative_drop_manual(df_target[corr_remain], vif_thres)

    # 最终结果
    print(f"\n=== 最终筛选结果 ===")
    print(f"初始变量：{target_cols}")
    print(f"最终保留变量：{final_remain}")

if __name__ == "__main__":
    main()