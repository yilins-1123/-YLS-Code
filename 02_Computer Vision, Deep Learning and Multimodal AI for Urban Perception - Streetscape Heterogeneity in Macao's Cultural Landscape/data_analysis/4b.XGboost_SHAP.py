import numpy as np   
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings
from itertools import combinations
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings('ignore')

# ========================= 全局配置 =========================
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['svg.fonttype'] = 'path'

plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['axes.linewidth'] = 4.0

sns.set(style="whitegrid")

FEATURE_COLS = ['GVI', 'SVI', 'BVI', 'RVI', 'CC', 'CH', 'HEI','MCEI']
PERCEPTION_DIMS = ['beautiful', 'lively', 'safety', 'wealthy', 'depressing', 'boring']
SERIES = ['global', 'local', 'LLM']
TARGET_COLS = [f"{series}_{dim}" for series in SERIES for dim in PERCEPTION_DIMS]

# 保存目录配置
BASE_SAVE_DIR = './xgboost_shap_interaction'
INTERACTION_PLOT_DIR = os.path.join(BASE_SAVE_DIR, 'interaction_plots')
os.makedirs(INTERACTION_PLOT_DIR, exist_ok=True)

# 交互图配置
INTERACTION_FIG_SIZE = (10, 8)
INTERACTION_DPI = 300
FONT_SIZE = {
    'label': 18,
    'tick': 14,
    'title': 20
}

# ========================= 工具函数 =========================
def load_and_preprocess_data(data_path='./分区数据汇总.csv'):
    """加载并预处理数据"""
    df = pd.read_csv(data_path, encoding='utf-8-sig')
    all_cols = FEATURE_COLS + TARGET_COLS
    missing_cols = [col for col in all_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"缺失列：{missing_cols}")
    df_clean = df[all_cols].dropna()
    print(f"数据清洗完成：原始{len(df)}行 → 有效{len(df_clean)}行")
    return df_clean

def train_xgboost_model(X, y, random_state=42):
    """训练XGBoost模型并返回模型、测试集和评估指标"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=random_state, shuffle=True
    )
    # 确保X_test是DataFrame且列名正确
    X_test = pd.DataFrame(X_test, columns=FEATURE_COLS)
    
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=FEATURE_COLS)
    dtest = xgb.DMatrix(X_test, label=y_test, feature_names=FEATURE_COLS)

    params = {
        'objective': 'reg:squarederror',
        'max_depth': 5,
        'eta': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'eval_metric': 'rmse',
        'seed': random_state
    }

    bst = xgb.train(params, dtrain, num_boost_round=100,
                    evals=[(dtrain, 'train'), (dtest, 'test')],
                    early_stopping_rounds=10, verbose_eval=0)

    y_pred = bst.predict(dtest)
    metrics = {
        'MSE': mean_squared_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'MAE': mean_absolute_error(y_test, y_pred),
        'R2': r2_score(y_test, y_pred)
    }
    return bst, X_test, metrics

def calculate_interaction_strength(shap_interaction_values, feat1_idx, feat2_idx):
    """
    计算两个特征的交互强度
    交互强度 = 交互SHAP值的绝对值均值（值越大交互越强）
    """
    # 提取指定特征对的交互SHAP值
    interaction_vals = shap_interaction_values[:, feat1_idx, feat2_idx]
    
    # 计算交互强度（绝对值的均值，避免正负抵消）
    interaction_strength = np.mean(np.abs(interaction_vals))
    
    return interaction_strength

def plot_shap_interaction(target_col, model, X_test, feature_pair, save_path):
    """
    按照官方文档标准绘制SHAP交互作用图
    """
    feat1, feat2 = feature_pair
    feat1_idx = FEATURE_COLS.index(feat1)
    feat2_idx = FEATURE_COLS.index(feat2)
    
    # 1. 创建SHAP解释器（必须用TreeExplainer，支持交互值计算）
    explainer = shap.TreeExplainer(model)
    
    # 2. 计算交互SHAP值（官方要求的核心步骤）
    print(f"  计算 {feat1} & {feat2} 的交互SHAP值...")
    shap_interaction_values = explainer.shap_interaction_values(X_test)
    
    # 3. 绘制特征交互作用图（严格按官方格式）
    plt.figure(figsize=INTERACTION_FIG_SIZE, dpi=INTERACTION_DPI)
    shap.dependence_plot(
        (feat1_idx, feat2_idx),  # 官方格式：(特征1索引, 特征2索引)
        shap_interaction_values,
        X_test,
        feature_names=FEATURE_COLS,
        show=False,
        alpha=0.6,
        dot_size=50,
        x_jitter=0.1
    )
    
    # 美化图表
    plt.title(f'SHAP Interaction: {target_col} - {feat1} & {feat2}',
              fontsize=FONT_SIZE['title'], fontweight='bold', fontfamily='Arial')
    plt.xlabel(feat1, fontsize=FONT_SIZE['label'], fontweight='bold', fontfamily='Arial')
    plt.ylabel('SHAP Interaction Value', fontsize=FONT_SIZE['label'], fontweight='bold', fontfamily='Arial')
    plt.xticks(fontsize=FONT_SIZE['tick'], fontfamily='Arial')
    plt.yticks(fontsize=FONT_SIZE['tick'], fontfamily='Arial')
    
    # 保存图表
    plt.tight_layout()
    plt.savefig(save_path, format='svg', bbox_inches='tight', dpi=INTERACTION_DPI)
    plt.close()
    
    # 计算交互强度
    interaction_strength = calculate_interaction_strength(shap_interaction_values, feat1_idx, feat2_idx)
    
    return interaction_strength, shap_interaction_values

# ========================= 主函数 =========================
def main():
    # 1. 加载数据
    df = load_and_preprocess_data()
    
    # 2. 训练所有模型
    model_dict = {}
    X_test_dict = {}
    print("\n===== 模型训练 =====")
    for target_col in TARGET_COLS:
        print(f"\n训练 {target_col}...")
        X = df[FEATURE_COLS]
        y = df[target_col]
        bst, X_test, metrics = train_xgboost_model(X, y)
        model_dict[target_col] = bst
        X_test_dict[target_col] = X_test
        print(f"RMSE: {metrics['RMSE']:.3f}  R²: {metrics['R2']:.3f}")
    
    # 3. 生成所有特征两两组合
    feature_pairs = list(combinations(FEATURE_COLS, 2))
    print(f"\n===== 开始绘制SHAP交互图 =====")
    print(f"总共有 {len(feature_pairs)} 个特征组合需要绘制")
    
    # 4. 存储所有交互强度结果
    interaction_results = []
    
    # 5. 遍历每个目标变量和特征组合绘制交互图
    for target_col in TARGET_COLS:
        print(f"\n===== 处理 {target_col} =====")
        model = model_dict[target_col]
        X_test = X_test_dict[target_col]
        
        # 创建目标变量专属目录
        target_dir = os.path.join(INTERACTION_PLOT_DIR, target_col)
        os.makedirs(target_dir, exist_ok=True)
        
        # 遍历所有特征组合
        for i, feature_pair in enumerate(feature_pairs):
            feat1, feat2 = feature_pair
            try:
                save_path = os.path.join(target_dir, f"{feat1}_{feat2}_interaction.svg")
                
                # 绘制交互图并计算强度（严格按官方流程）
                strength, _ = plot_shap_interaction(target_col, model, X_test, feature_pair, save_path)
                
                # 存储结果
                interaction_results.append({
                    'target': target_col,
                    'feature1': feat1,
                    'feature2': feat2,
                    'interaction_strength': strength
                })
                
                print(f"  ✅ 完成 {i+1}/{len(feature_pairs)}: {feat1} & {feat2} (强度: {strength:.6f})")
                
            except Exception as e:
                print(f"  ❌ 处理 {feat1} & {feat2} 时出错: {str(e)}")
                continue
    
    # 6. 分析并输出最强交互对
    if interaction_results:
        results_df = pd.DataFrame(interaction_results)
        
        # 按数据集类型分组（global/local/LLM）
        results_df['series'] = results_df['target'].str.split('_').str[0]
        results_df['dimension'] = results_df['target'].str.split('_').str[1]
        
        # 输出最强交互对
        print("\n" + "="*60)
        print("交互强度分析结果（值越大交互越强）")
        print("="*60)
        
        # 按数据集类型输出TOP5
        for series in SERIES:
            series_results = results_df[results_df['series'] == series]
            if not series_results.empty:
                top_pairs = series_results.sort_values('interaction_strength', ascending=False).head(5)
                print(f"\n【{series.upper()} 数据集 - 交互强度TOP5】")
                print(f"{'感知维度':<12} {'特征1':<6} {'特征2':<6} {'交互强度':<10}")
                print("-" * 40)
                for idx, row in top_pairs.iterrows():
                    print(f"{row['dimension']:<12} {row['feature1']:<6} {row['feature2']:<6} {row['interaction_strength']:<10.6f}")
        
        # 输出全局TOP10
        global_top = results_df.sort_values('interaction_strength', ascending=False).head(10)
        print(f"\n【全局最强交互对TOP10】")
        print(f"{'目标变量':<18} {'特征1':<6} {'特征2':<6} {'交互强度':<10}")
        print("-" * 45)
        for idx, row in global_top.iterrows():
            print(f"{row['target']:<18} {row['feature1']:<6} {row['feature2']:<6} {row['interaction_strength']:<10.6f}")
        
        # 保存结果到CSV
        results_df.to_csv(os.path.join(BASE_SAVE_DIR, 'interaction_strength_results.csv'), 
                          index=False, encoding='utf-8-sig')
        print(f"\n📊 交互强度结果已保存至: {os.path.join(BASE_SAVE_DIR, 'interaction_strength_results.csv')}")
    else:
        print("\n⚠️  没有生成任何交互强度结果")
    
    print(f"\n🎉 所有SHAP交互图已生成完成！")
    print(f"📁 交互图保存路径: {INTERACTION_PLOT_DIR}")

if __name__ == "__main__":
    main()