import numpy as np   
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
import math
from matplotlib.colorbar import Colorbar  # 导入Colorbar类型

# 全局字体和显示设置
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'Arial'

# 定义颜色配置
HIGHLIGHT_COLOR = '#FF0052'  # 玫红色
DEFAULT_COLOR = '#008BFB'     # 蓝色
HIGHLIGHT_FEATURES = ['HEI', 'MCEI']  # 需要高亮的特征

# 创建保存目录
save_dir = './xgboost_shap'
os.makedirs(save_dir, exist_ok=True)

# 数据加载与预处理
data_path = './分区数据汇总.csv'
df = pd.read_csv(data_path)

feature_cols = ['GVI', 'SVI', 'BVI', 'RVI', 'CC','CH', 'HEI','MCEI']
target_cols = [
    'local_beautiful', 'local_lively', 'local_safety', 
    'local_wealthy', 'local_depressing', 'local_boring'
]

print("缺失值统计：")
print(df[feature_cols + target_cols].isnull().sum())

# =========================
# 重写SHAP依赖图函数（修复Colorbar判断+优化颜色）
# =========================
def shap_dependence_plots(bst, X_test, feature_cols, target_col, save_dir):
    """
    使用shap官方dependence_plot绘制依赖图（自带拟合线、置信区间）
    布局为4x2，每个子图是shap原生依赖图
    """
    explainer = shap.TreeExplainer(bst)
    shap_values = explainer.shap_values(X_test)
    
    n_features = len(feature_cols)
    n_cols = 4
    n_rows = math.ceil(n_features / n_cols)
    
    # 创建大图布局
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = axes.flatten()
    
    for i, feature in enumerate(feature_cols):
        ax = axes[i]
        # 获取特征索引
        feature_idx = X_test.columns.get_loc(feature)
        
        # 为高亮特征设置专属颜色
        plot_color = HIGHLIGHT_COLOR if feature in HIGHLIGHT_FEATURES else DEFAULT_COLOR
        
        # 使用shap.dependence_plot绘制到指定子图（关闭交互特征避免colorbar）
        shap.dependence_plot(
            feature_idx,  # 特征索引
            shap_values,   # SHAP值矩阵
            X_test,        # 特征数据
            feature_names=X_test.columns,  # 特征名
            ax=ax,         # 指定子图
            show=False,    # 不单独显示
            alpha=1,       # 点的透明度
            dot_size=10,   # 点的大小
            color=plot_color,  # 按特征动态设置颜色
            interaction_index=None,  # 关闭交互特征，避免自动生成colorbar
            x_jitter=0.1   # 轻微抖动点，避免重叠
        )
        
        # 自定义标题和标签（覆盖默认样式，高亮特征标题加粗+改色）
        title_fontsize = 20
        title_color = HIGHLIGHT_COLOR if feature in HIGHLIGHT_FEATURES else 'black'
        ax.set_title(feature, fontsize=title_fontsize, pad=20, color=title_color, fontweight='bold' if feature in HIGHLIGHT_FEATURES else 'normal')
        ax.set_xlabel(feature, fontsize=20)
        ax.set_ylabel("SHAP value", fontsize=20)
        ax.grid(alpha=0.3)
        
        # 修复：正确判断Colorbar类型并移除（核心修复点）
        # 遍历子图的子元素，找到Colorbar并删除
        for c in ax.get_children():
            if isinstance(c, Colorbar):  # 使用导入的Colorbar类型
                c.remove()
            # 额外处理shap可能生成的colorbar轴对象
            elif 'colorbar' in str(c).lower():
                try:
                    c.remove()
                except:
                    pass

    # 删除多余子图
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])

    # 总标题
    fig.suptitle(f"{target_col} - SHAP Dependence (all features)", fontsize=14, y=0.98)
    plt.tight_layout(rect=[0,0,1,0.96])
    
    # 保存图片
    save_path = os.path.join(save_dir, f"{target_col}_SHAP_Dependence_Panel.svg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight', format='svg')
    plt.close()


# =========================
# 单个因变量训练与可视化函数（修复XGBoost警告+颜色定制）
# =========================
def train_and_visualize(target_col):
    print(f"\n========== Training {target_col} ==========")
    
    # 数据划分
    X = df[feature_cols]
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, shuffle=True
    )
    
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_cols)
    dtest = xgb.DMatrix(X_test, label=y_test, feature_names=feature_cols)
    
    # XGBoost参数
    params = {
        'objective': 'reg:squarederror',
        'max_depth': 5,
        'eta': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'eval_metric': 'rmse',
        'seed': 42
    }
    
    num_rounds = 100
    # 修复FutureWarning：使用关键字参数传递evals
    bst = xgb.train(
        params, 
        dtrain, 
        num_boost_round=num_rounds,
        evals=[(dtrain, 'train'), (dtest, 'test')],  # 关键字参数形式
        early_stopping_rounds=10, 
        verbose_eval=0
    )
    
    # 预测与评估
    y_pred = bst.predict(dtest)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n===== {target_col} Evaluation =====")
    print(f"MSE: {mse:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
    
    # =========================
    # 1. True vs Predicted Scatter
    # =========================
    plt.figure(figsize=(10,6))
    plt.scatter(y_test, y_pred, alpha=0.6, color='steelblue')
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.xlabel('True Value', fontsize=12)
    plt.ylabel('Predicted Value', fontsize=12)
    plt.title(f'{target_col} - True vs Predicted', fontsize=14)
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(save_dir, f'{target_col}_True_vs_Predicted.svg'), dpi=300, bbox_inches='tight', format='svg')
    plt.close()
    
    # =========================
    # 2. Residual Distribution
    # =========================
    residuals = y_test - y_pred
    plt.figure(figsize=(10,6))
    plt.hist(residuals, bins=30, color='green', alpha=0.6)
    plt.axvline(0, color='red', linestyle='--')
    plt.xlabel('Residuals', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(f'{target_col} - Residuals', fontsize=14)
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(save_dir, f'{target_col}_Residual_Distribution.svg'), dpi=300, bbox_inches='tight', format='svg')
    plt.close()
    
    # =========================
    # 3. XGBoost Feature Importance（定制颜色）
    # =========================
    plt.figure(figsize=(10,6))
    importance = bst.get_score(importance_type='weight')
    importance_df = pd.DataFrame({
        'feature': list(importance.keys()),
        'weight': list(importance.values())
    }).sort_values(by='weight', ascending=True)
    
    colors = [HIGHLIGHT_COLOR if feat in HIGHLIGHT_FEATURES else DEFAULT_COLOR for feat in importance_df['feature']]
    
    ax = plt.gca()
    ax.barh(importance_df['feature'], importance_df['weight'], color=colors)
    ax.set_xlabel('Weight', fontsize=12)
    ax.set_ylabel('Features', fontsize=12)
    ax.set_title(f'{target_col} - Feature Importance', fontsize=14)
    ax.grid(alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{target_col}_Feature_Importance.svg'), dpi=300, bbox_inches='tight', format='svg')
    plt.close()
    
    # =========================
    # 4. SHAP Global + Beeswarm（定制条形图颜色）
    # =========================
    explainer = shap.TreeExplainer(bst)
    shap_values = explainer.shap_values(X_test)
    
    shap_importance = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({'feature': feature_cols, 'shap_mean': shap_importance}).sort_values(by='shap_mean', ascending=True)
    ordered_features = shap_df['feature'].tolist()
    
    ordered_indices = [feature_cols.index(f) for f in ordered_features]
    shap_values_ordered = shap_values[:, ordered_indices]
    X_test_ordered = X_test[ordered_features]
    
    fig, (ax_bar, ax_bee) = plt.subplots(1, 2, figsize=(15,8), gridspec_kw={'width_ratios':[1,2]})
    
    bar_colors = [HIGHLIGHT_COLOR if feat in HIGHLIGHT_FEATURES else DEFAULT_COLOR for feat in shap_df['feature']]
    ax_bar.barh(shap_df['feature'], shap_df['shap_mean'], color=bar_colors)
    ax_bar.set_xlabel('Mean(|SHAP value|)', fontsize=12)
    ax_bar.set_title('Global SHAP Importance', fontsize=14)
    ax_bar.grid(alpha=0.3, axis='x')
    
    plt.sca(ax_bee)
    shap.summary_plot(shap_values_ordered, X_test_ordered, feature_names=ordered_features, plot_type="dot", show=False, color_bar=True)
    ax_bee.set_title('SHAP Summary Plot', fontsize=14)
    ax_bee.set_xlabel('SHAP value (impact on model output)', fontsize=12)
    ax_bee.set_yticklabels([])
    ax_bee.set_ylabel("")
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{target_col}_SHAP_Combined.svg'), dpi=300, bbox_inches='tight', format='svg')
    plt.close()
    
    # =========================
    # 5. SHAP Dependence (使用shap.dependence_plot)
    # =========================
    shap_dependence_plots(bst, X_test_ordered, ordered_features, target_col, save_dir)
    
    return {'RMSE': round(rmse,4), 'MAE': round(mae,4), 'R²': round(r2,4)}


# =========================
# 训练所有因变量
# =========================
eval_results = {}
for target in target_cols:
    eval_results[target] = train_and_visualize(target)

eval_df = pd.DataFrame(eval_results).T
eval_df.to_csv(os.path.join(save_dir, 'local_.csv'), encoding='utf-8-sig')
print("\n===== All evaluation results =====")
print(eval_df.round(4))
print(f"\nAll SVG plots and evaluation data are saved in {save_dir}")