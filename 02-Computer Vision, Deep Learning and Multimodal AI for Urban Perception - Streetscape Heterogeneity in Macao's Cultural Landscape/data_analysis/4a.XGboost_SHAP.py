import numpy as np   
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
from scipy.optimize import curve_fit
from matplotlib.ticker import MultipleLocator

# ========================= 全局配置 =========================
# 优先指定Arial，确保字体生效
# 全局设置刻度线宽度
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['svg.fonttype'] = 'path'  # 确保SVG字体可编辑

# 全局设置坐标轴边框默认颜色（可选，双重保障）
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['axes.linewidth'] = 4.0

sns.set(style="whitegrid")

COLOR_MAP = {
    'global': '#FF0052',
    'local': '#008BFB',
    'LLM': '#00C853'
}

LINE_STYLE = {
    'global': '-',
    'local': '-',
    'LLM': '-'
}

FEATURE_COLS = ['GVI', 'SVI', 'BVI', 'RVI', 'CC', 'CH', 'HEI','MCEI']
PERCEPTION_DIMS = ['beautiful', 'lively', 'safety', 'wealthy', 'depressing', 'boring']
SERIES = ['global', 'local', 'LLM']
TARGET_COLS = [f"{series}_{dim}" for series in SERIES for dim in PERCEPTION_DIMS]

BASE_SAVE_DIR = './xgboost_shap_pdp'
CURVE_SAVE_DIR = os.path.join(BASE_SAVE_DIR, 'curve_plots')
os.makedirs(CURVE_SAVE_DIR, exist_ok=True)

# ========================= 画布 & 子图 =========================
SUBPLOT_SIZE = 5
WSPACE = -0.0
HSPACE = -0.50

COMBINED_FIG_WIDTH = 8 * SUBPLOT_SIZE + 7 * WSPACE
COMBINED_FIG_HEIGHT = 1 * SUBPLOT_SIZE
COMBINED_FIG_SIZE = (COMBINED_FIG_WIDTH, COMBINED_FIG_HEIGHT)
COMBINED_DPI = 300

FONT_SIZE = {
    'label': 25,
    'tick': 25,
    'suptitle': 25
}

CURVE_LINE_WIDTH = 5

# ========================= 固定坐标轴范围 =========================
X_LIMIT = (0, 1)
Y_LIMIT = (-0.25, 0.25)

# ========================= 工具函数 =========================
def load_and_preprocess_data(data_path='./分区数据汇总.csv'):
    df = pd.read_csv(data_path, encoding='utf-8-sig')
    all_cols = FEATURE_COLS + TARGET_COLS
    missing_cols = [col for col in all_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"缺失列：{missing_cols}")
    df_clean = df[all_cols].dropna()
    print(f"数据清洗完成：原始{len(df)}行 → 有效{len(df_clean)}行")
    return df_clean

def fit_smooth_curve(x, y, func_type='poly', degree=3):
    if len(x) < degree + 1:
        degree = len(x) - 1 if len(x) > 1 else 1
    if func_type == 'poly':
        coeffs = np.polyfit(x, y, degree)
        poly_func = np.poly1d(coeffs)
        x_smooth = np.linspace(x.min(), x.max(), 100)
        y_smooth = poly_func(x_smooth)
    else:
        x_smooth = np.linspace(x.min(), x.max(), 100)
        y_smooth = np.convolve(y, np.ones(5)/5, mode='same')
    return x_smooth, y_smooth

def shap_calculate_pdp(model, X_data, feature_idx, n_bins=30):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_data)
    feature_values = X_data.iloc[:, feature_idx].values
    feature_shap = shap_values[:, feature_idx]

    valid_mask = ~(np.isnan(feature_values) | np.isnan(feature_shap))
    feature_values = feature_values[valid_mask]
    feature_shap = feature_shap[valid_mask]

    bins = np.linspace(feature_values.min(), feature_values.max(), n_bins)
    bin_indices = np.digitize(feature_values, bins)

    feature_bins = []
    pdp_values = []
    for bin_idx in range(1, len(bins)):
        bin_mask = bin_indices == bin_idx
        if bin_mask.sum() > 0:
            feature_bins.append(feature_values[bin_mask].mean())
            pdp_values.append(feature_shap[bin_mask].mean())
    return np.array(feature_bins), np.array(pdp_values)

def train_xgboost_model(X, y, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=random_state, shuffle=True
    )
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

# ========================= 核心绘图 =========================
def plot_combined_2x4_square(perception_dim, model_dict, X_test_dict, save_path):
    fig, axes = plt.subplots(1, 8, figsize=COMBINED_FIG_SIZE, dpi=COMBINED_DPI)
    axes = axes.flatten()
    plt.subplots_adjust(wspace=WSPACE, hspace=HSPACE)

    for i, feat in enumerate(FEATURE_COLS):
        ax = axes[i]
        ax.set_box_aspect(1)  # 强制正方形

        # 核心修改：设置子图边框为黑色并调整宽度
        # 设置所有坐标轴边框颜色和宽度
        for spine in ax.spines.values():
            spine.set_color('black')    # 边框改为黑色
            spine.set_linewidth(2.0)    # 边框宽度（可选，增强视觉效果）

        # 固定坐标轴
        ax.set_xlim(X_LIMIT)
        ax.set_ylim(Y_LIMIT)

        # 固定刻度间隔
        ax.xaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_locator(MultipleLocator(0.1))

        for series in SERIES:
            target_col = f"{series}_{perception_dim}"
            bst = model_dict[target_col]
            X_test = X_test_dict[target_col]
            feat_idx = FEATURE_COLS.index(feat)
            x_bins, y_pdp = shap_calculate_pdp(bst, X_test, feat_idx)

            if len(x_bins) >= 2:
                x_s, y_s = fit_smooth_curve(x_bins, y_pdp)
            else:
                x_s, y_s = x_bins, y_pdp

            ax.plot(x_s, y_s, color=COLOR_MAP[series], lw=CURVE_LINE_WIDTH, linestyle=LINE_STYLE[series])

        # 设置坐标轴标签为Arial Bold
        ax.set_xlabel(feat, 
                     fontsize=FONT_SIZE['label'], 
                     fontweight='bold',  
                     fontfamily='Arial')  
        ax.set_ylabel('SHAP Value', 
                     fontsize=FONT_SIZE['label'], 
                     fontweight='bold',  
                     fontfamily='Arial')  
        ax.tick_params(labelsize=FONT_SIZE['tick'])
        ax.grid(alpha=1)

    # 设置总标题为粗体
    fig.suptitle(f'PDP - {perception_dim.capitalize()}', 
                fontsize=FONT_SIZE['suptitle'], 
                fontweight='bold', 
                fontfamily='Arial',
                y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # 明确指定保存为SVG格式，排除html格式
    plt.savefig(save_path, 
                format='svg',       # 强制保存为SVG
                bbox_inches='tight',
                dpi=COMBINED_DPI,
                transparent=False)  # 可选：背景不透明
    plt.close()
    print(f"✅ 已保存SVG文件: {save_path}")

# ========================= 主函数 =========================
def main():
    df = load_and_preprocess_data()
    model_dict = {}
    X_test_dict = {}

    for target_col in TARGET_COLS:
        print(f"\n===== {target_col} =====")
        X = df[FEATURE_COLS]
        y = df[target_col]
        bst, X_test, metrics = train_xgboost_model(X, y)
        model_dict[target_col] = bst
        X_test_dict[target_col] = X_test
        print(f"RMSE: {metrics['RMSE']:.3f}  R²: {metrics['R2']:.3f}")

    for dim in PERCEPTION_DIMS:
        out_path = os.path.join(CURVE_SAVE_DIR, f"{dim}_2x4_square.svg")
        plot_combined_2x4_square(dim, model_dict, X_test_dict, out_path)

    print("\n🎉 全部完成！所有图片均保存为SVG格式，子图边框已改为黑色")

if __name__ == "__main__":
    main()