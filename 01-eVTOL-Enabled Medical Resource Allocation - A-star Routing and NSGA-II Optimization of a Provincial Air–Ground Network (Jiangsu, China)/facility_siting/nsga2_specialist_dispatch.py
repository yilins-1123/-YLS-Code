import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms
import random
import os
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.font_manager as fm
from math import sqrt

# 创建输出文件夹
current_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(current_dir, 'S3 专家派遣')
os.makedirs(output_dir, exist_ok=True)
print(f"输出文件夹路径: {output_dir}")

# 设置中文字体
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 检查系统中可用的中文字体
chinese_fonts = [f.name for f in fm.fontManager.ttflist if any(char in f.name for char in ['黑体', '宋体', '微软', 'Microsoft', 'SimHei', 'YaHei'])]
if chinese_fonts:
    print(f"可用的中文字体: {chinese_fonts[:5]}")
else:
    print("未找到中文字体，使用默认字体")

# 全局变量
df_combined = None  # 所有候选点数据
distance_matrix = None  # 候选点间距离矩阵
o_prob_matrix = None  # 机库-候选点概率关联矩阵
gaussian_weight_matrix = None  # 高斯距离衰减权重矩阵（用于目标1）
coverage_weight_matrix = None  # 覆盖范围高斯权重矩阵（用于目标2）

# 约束条件
MIN_HELIPORT_DISTANCE = 40  # 机库间最小距离（公里）
COVER_RADIUS = 40  # 覆盖半径（公里）
EPSILON = 1e-6  # 数值稳定性参数

# 高斯函数参数（更接近实际的衰减曲线）
GAUSSIAN_SIGMA_O = 10  # 目标1的O概率高斯标准差（更陡峭，强调近距离）
GAUSSIAN_SIGMA_COVERAGE = 12  # 目标2的设施充足度高斯标准差（稍平缓）

# 飞机数量相关参数 - 专家派遣情景通常需要更多飞机
AIRCRAFT_LIMITS = {
    'city': (1, 5),      # 城市医院：1-5架飞机（专家派遣需要更多飞机）
}

# 高斯函数参数（修改为更平缓的衰减，40km处权重为0.2）
GAUSSIAN_SIGMA_O = 34.17  # 目标1的O概率高斯标准差（更平缓）
GAUSSIAN_SIGMA_COVERAGE = 34.17  # 目标2的设施充足度高斯标准差（同样平缓）

# 高斯距离衰减函数 - 更接近实际的衰减曲线
def gaussian_decay(distance, sigma, max_distance=COVER_RADIUS):
    """计算高斯距离衰减权重，距离越近权重越高"""
    # 将输入转换为numpy数组（如果还不是数组的话）
    distance_array = np.asarray(distance)
    
    # 创建权重数组
    weights = np.zeros_like(distance_array, dtype=float)
    
    # 只对距离小于等于最大距离的点计算权重
    valid_mask = distance_array <= max_distance
    
    # 使用向量化计算高斯权重
    # 标准高斯函数: weight = exp(-0.5 * (distance / sigma)^2)
    if np.any(valid_mask):
        # 对有效距离计算高斯衰减
        valid_distances = distance_array[valid_mask]
        weights[valid_mask] = np.exp(-0.5 * (valid_distances / sigma) ** 2)
    
    # 如果输入是单个值，返回单个值；如果是数组，返回数组
    if isinstance(distance, (int, float)):
        return float(weights)
    return weights


# 目标1专用高斯衰减函数（概率视角）
def gaussian_decay_for_prob(distance):
    """目标1的高斯衰减：更平缓，40km处权重为0.2"""
    return gaussian_decay(distance, GAUSSIAN_SIGMA_O)


# 目标2专用高斯衰减函数（设施充足度）
def gaussian_decay_for_coverage(distance):
    """目标2的高斯衰减：同样平缓，40km处权重为0.2"""
    return gaussian_decay(distance, GAUSSIAN_SIGMA_COVERAGE)

# 机库建设成本函数（边际成本递减）
def heliport_cost(aircraft_count):
    if aircraft_count <= 0:
        return 0.0
    
    z = float(aircraft_count)
    a = 3 / (sqrt(5) - 1)
    b = 1 - a
    
    return a * sqrt(z) + b


# 1. 修复函数（确保解满足约束：机库间距、全覆盖）
def repair_individual(individual, probs_combined):
    """
    修复个体，确保满足约束条件
    个体表示：每个元素为0-N的整数，0表示不是机库，1-N表示机库中的飞机数
    """
    if df_combined is None or distance_matrix is None or o_prob_matrix is None:
        print("错误：全局变量未初始化，无法执行修复操作")
        return individual
    
    n_total_candidates = len(individual)  # 总候选点数量
    
    # 获取机库索引和飞机数
    heliport_info = [(i, aircraft) for i, aircraft in enumerate(individual) if aircraft > 0]
    heliport_indices = [i for i, _ in heliport_info]
    
    # 第一步：补全"未被机库覆盖的候选点"
    uncovered = []
    for cand_idx in range(n_total_candidates):
        if not any(distance_matrix[cand_idx, h] <= COVER_RADIUS for h in heliport_indices):
            uncovered.append(cand_idx)
    
    for cand in uncovered:
        # 筛选候选机库：能覆盖当前候选点 + 与已有机库间距≥40km
        candidates = [
            i for i in range(n_total_candidates) 
            if distance_matrix[cand, i] <= COVER_RADIUS
            and all(distance_matrix[i, h] >= MIN_HELIPORT_DISTANCE for h in heliport_indices)
        ]
        
        # 候选为空时，直接选当前候选点作为机库
        if not candidates:
            candidates = [cand]
        
        # 优先选已有机库（若存在），否则选"覆盖概率总和最高"的候选
        if any(i in heliport_indices for i in candidates):
            best_heliport = max([i for i in candidates if i in heliport_indices],
                               key=lambda x: sum(o_prob_matrix[x][j] for j in range(n_total_candidates) if distance_matrix[x][j] <= COVER_RADIUS))
        else:
            best_heliport = max(candidates,
                               key=lambda x: sum(o_prob_matrix[x][j] for j in range(n_total_candidates) if distance_matrix[x][j] <= COVER_RADIUS))
        
        # 添加新的机库，根据医院类型随机分配飞机数
        if best_heliport not in heliport_indices:
            heliport_type = df_combined.iloc[best_heliport]['候选点类型']
            min_aircraft, max_aircraft = AIRCRAFT_LIMITS[heliport_type]
            individual[best_heliport] = random.randint(min_aircraft, max_aircraft)
            heliport_indices.append(best_heliport)
    
    # 第二步：处理机库间距违规（删除得分较低的机库）
    while True:
        violating_pairs = []
        for i in range(len(heliport_indices)):
            for j in range(i+1, len(heliport_indices)):
                h1 = heliport_indices[i]
                h2 = heliport_indices[j]
                if distance_matrix[h1, h2] < MIN_HELIPORT_DISTANCE:
                    violating_pairs.append((h1, h2))
        
        if not violating_pairs:
            break
        
        # 计算所有机库的得分
        heliport_scores = {}
        for h in heliport_indices:
            heliport_scores[h] = sum(o_prob_matrix[h][j] for j in range(n_total_candidates) if distance_matrix[h, j] <= COVER_RADIUS)
        
        # 对违规对进行排序，优先处理最严重的违规（距离最小的）
        violating_pairs.sort(key=lambda x: distance_matrix[x[0], x[1]])
        
        # 处理前几个违规对（避免无限循环）
        for h1, h2 in violating_pairs[:min(5, len(violating_pairs))]:
            if h1 not in heliport_indices or h2 not in heliport_indices:
                continue
            
            # 删除得分较低的机库
            if heliport_scores.get(h1, 0) >= heliport_scores.get(h2, 0):
                individual[h2] = 0
                heliport_indices.remove(h2)
            else:
                individual[h1] = 0
                heliport_indices.remove(h1)
    
    # 第三步：删除冗余机库（移除后仍满足所有约束）
    redundant = []
    for h in heliport_indices:
        temp_helis = [x for x in heliport_indices if x != h]
        # 检查1：所有候选点仍被覆盖
        still_covered = all(any(distance_matrix[cand, x] <= COVER_RADIUS for x in temp_helis) 
                           for cand in range(n_total_candidates))
        # 检查2：剩余机库间距≥40km
        distance_ok = all(distance_matrix[temp_helis[i], temp_helis[j]] >= MIN_HELIPORT_DISTANCE 
                         for i in range(len(temp_helis)) for j in range(i+1, len(temp_helis)))
        
        if still_covered and distance_ok:
            redundant.append(h)
    
    # 最多删除20%冗余机库（确保至少保留1个）
    if redundant and len(heliport_indices) > 1:
        max_remove = max(1, int(len(redundant) * 0.2))
        max_remove = min(max_remove, len(redundant))
        max_remove = min(max_remove, len(heliport_indices) - 1)
        
        # 按覆盖价值排序，优先删除覆盖价值低的
        redundant_scores = [(h, sum(o_prob_matrix[h][j] for j in range(n_total_candidates) if distance_matrix[h, j] <= COVER_RADIUS)) for h in redundant]
        redundant_scores.sort(key=lambda x: x[1])  # 升序，覆盖价值低的在前
        
        for h, _ in redundant_scores[:max_remove]:
            if h in heliport_indices:
                individual[h] = 0
                heliport_indices.remove(h)
    
    # 第四步：二次验证（确保无遗漏约束）
    final_helis = heliport_indices.copy()
    # 补全未覆盖候选点
    for cand_idx in range(n_total_candidates):
        if not any(distance_matrix[cand_idx, h] <= COVER_RADIUS for h in final_helis):
            heliport_type = df_combined.iloc[cand_idx]['候选点类型']
            min_aircraft, max_aircraft = AIRCRAFT_LIMITS[heliport_type]
            individual[cand_idx] = random.randint(min_aircraft, max_aircraft)
            final_helis.append(cand_idx)
            heliport_indices.append(cand_idx)
    
    # 再次修复机库间距
    while True:
        violating_pairs = []
        for i in range(len(final_helis)):
            for j in range(i+1, len(final_helis)):
                h1 = final_helis[i]
                h2 = final_helis[j]
                if distance_matrix[h1, h2] < MIN_HELIPORT_DISTANCE:
                    violating_pairs.append((h1, h2))
        
        if not violating_pairs:
            break
        
        # 计算两个机库的得分
        score1 = sum(o_prob_matrix[h1][j] for j in range(n_total_candidates) if distance_matrix[h1][j] <= COVER_RADIUS)
        score2 = sum(o_prob_matrix[h2][j] for j in range(n_total_candidates) if distance_matrix[h2][j] <= COVER_RADIUS)
        
        # 删除得分较低的机库
        if score1 >= score2 and h2 in heliport_indices:
            individual[h2] = 0
            heliport_indices.remove(h2)
            final_helis.remove(h2)
        elif h1 in heliport_indices:
            individual[h1] = 0
            heliport_indices.remove(h1)
            final_helis.remove(h1)
    
    # 第五步：随机调整飞机数量（保持多样性）
    for h in heliport_indices:
        if random.random() < 0.1:  # 10%概率调整飞机数
            heliport_type = df_combined.iloc[h]['候选点类型']
            min_aircraft, max_aircraft = AIRCRAFT_LIMITS[heliport_type]
            individual[h] = random.randint(min_aircraft, max_aircraft)
    
    return individual


# 2. 数据加载（专家派遣情景）
def load_expert_data(city_file_path):
    """
    加载专家派遣数据，从城市医院.csv文件读取
    like字段作为概率，移除distance相关逻辑
    """
    global df_combined
    try:
        print(f"正在加载专家派遣数据: {city_file_path}")
        df_city = pd.read_csv(city_file_path)
        print(f"城市医院原始数据: {len(df_city)}行, {len(df_city.columns)}列")
        print(f"字段: {list(df_city.columns)}")
        
        # 查找经纬度字段
        lon_field = None
        lat_field = None
        for col in df_city.columns:
            col_lower = col.lower()
            if col_lower == 'lon' in col_lower:
                lon_field = col
            elif col_lower == 'lat' in col_lower:
                lat_field = col
        
        if not lon_field or not lat_field:
            # 如果没找到标准字段，尝试查找包含lon/lat的字段
            for col in df_city.columns:
                col_lower = col.lower()
                if 'lon' in col_lower or 'lng' in col_lower or 'long' in col_lower:
                    lon_field = col
                elif 'lat' in col_lower:
                    lat_field = col
        
        if not lon_field or not lat_field:
            # 如果还是没找到，使用前两列
            if len(df_city.columns) >= 2:
                lon_field = df_city.columns[0]
                lat_field = df_city.columns[1]
                print(f"使用前两列作为经纬度: {lon_field}, {lat_field}")
            else:
                raise ValueError(f"文件中未找到经纬度字段！现有字段: {list(df_city.columns)}")
        
        # 查找概率字段（like字段）
        prob_field = None
        for col in df_city.columns:
            col_lower = col.lower()
            if 'like' in col_lower or 'prob' in col_lower or '概率' in col_lower:
                prob_field = col
                break
        
        if not prob_field:
            # 如果没找到like字段，尝试使用第三列
            if len(df_city.columns) >= 3:
                prob_field = df_city.columns[2]
                print(f"使用第三列作为概率字段: {prob_field}")
            else:
                raise ValueError(f"文件中未找到概率字段！现有字段: {list(df_city.columns)}")
        
        print(f"使用字段 - 名称: name, 概率: {prob_field}, 经度: {lon_field}, 纬度: {lat_field}")
        
        # 清理数据：删除概率为空的记录
        df_city_clean = df_city.copy()
        initial_count = len(df_city_clean)
        
        # 确保概率字段是数值类型
        df_city_clean[prob_field] = pd.to_numeric(df_city_clean[prob_field], errors='coerce')
        
        df_city_clean = df_city_clean.dropna(subset=[prob_field, lon_field, lat_field])
        print(f"删除{initial_count - len(df_city_clean)}个数据缺失的记录，剩余{len(df_city_clean)}个")
        
        # 重命名字段
        df_city_clean = df_city_clean.rename(columns={
            'name': '候选点名称',
            lon_field: 'WGS84_Longitude',
            lat_field: 'WGS84_Latitude',
            prob_field: '专家派遣概率'
        })
        
        # 确保有名称字段
        if '候选点名称' not in df_city_clean.columns:
            if 'name' in df_city_clean.columns:
                df_city_clean = df_city_clean.rename(columns={'name': '候选点名称'})
            else:
                df_city_clean['候选点名称'] = [f'城市医院_{i+1}' for i in range(len(df_city_clean))]
        
        df_city_clean['候选点类型'] = 'city'
        
        # 设置为合并数据（实际上只有一个文件）
        df_combined = df_city_clean
        
        # 打印数据统计信息
        print(f"\n专家派遣数据处理完成，总候选点数量：{len(df_combined)}")
        print(f"经纬度范围: [{df_combined['WGS84_Longitude'].min():.4f}, {df_combined['WGS84_Longitude'].max():.4f}]")
        print(f"纬度范围: [{df_combined['WGS84_Latitude'].min():.4f}, {df_combined['WGS84_Latitude'].max():.4f}]")
        print(f"专家派遣概率统计：")
        print(f"  最小值={df_combined['专家派遣概率'].min():.6f}, 最大值={df_combined['专家派遣概率'].max():.6f}, 平均值={df_combined['专家派遣概率'].mean():.6f}")
        
        # 提取关键数组
        coords_combined = df_combined[['WGS84_Longitude', 'WGS84_Latitude']].values
        probs_combined = df_combined['专家派遣概率'].values
        
        return df_combined, coords_combined, probs_combined
    except Exception as e:
        print(f"数据加载错误: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


# 3. 计算核心矩阵
def haversine_distance(lon1, lat1, lon2, lat2):
    """计算两点间哈氏距离（公里），适配WGS84坐标系"""
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    r = 6371  # 地球平均半径（公里）
    return c * r


def compute_combined_core_matrices(coords_combined, probs_combined):
    """基于数据，计算距离矩阵、概率关联矩阵和高斯权重矩阵"""
    global distance_matrix, o_prob_matrix, gaussian_weight_matrix, coverage_weight_matrix
    n_combined = len(coords_combined)
    
    print(f"计算{n_combined}个候选点的核心矩阵...")
    
    # 1. 距离矩阵
    print("正在计算距离矩阵...")
    distance_matrix = np.zeros((n_combined, n_combined))
    
    # 使用向量化计算提高速度
    # 将经纬度转换为弧度
    lat_rad = np.radians(coords_combined[:, 1])  # 纬度
    lon_rad = np.radians(coords_combined[:, 0])  # 经度
    
    # 使用Haversine公式的向量化版本
    dlat = lat_rad[:, np.newaxis] - lat_rad
    dlon = lon_rad[:, np.newaxis] - lon_rad
    
    a = np.sin(dlat/2)**2 + np.cos(lat_rad[:, np.newaxis]) * np.cos(lat_rad) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    distance_matrix = 6371 * c  # 地球半径6371km
    
    print(f"距离矩阵计算完成，维度: {distance_matrix.shape}")
    print(f"候选点间距离统计: 最小值={distance_matrix[distance_matrix > 0].min():.2f}km, 最大值={distance_matrix.max():.2f}km, 平均值={distance_matrix.mean():.2f}km")
    
    # 2. 概率关联矩阵
    print("正在计算概率关联矩阵...")
    o_prob_matrix = np.zeros((n_combined, n_combined))
    
    # 创建覆盖掩码
    cover_mask = distance_matrix <= COVER_RADIUS
    
    # 向量化赋值
    for i in range(n_combined):
        mask = cover_mask[i]
        o_prob_matrix[i, mask] = probs_combined[mask]
    
    print(f"概率关联矩阵计算完成，维度: {o_prob_matrix.shape}")
    
    # 3. 高斯距离衰减权重矩阵（目标1专用，概率视角）
    print("正在计算高斯距离衰减权重矩阵（目标1专用）...")
    gaussian_weight_matrix = np.zeros((n_combined, n_combined))
    gaussian_weight_matrix[cover_mask] = gaussian_decay_for_prob(distance_matrix[cover_mask])
    
    print(f"目标1高斯权重矩阵计算完成，维度: {gaussian_weight_matrix.shape}")
    print(f"目标1高斯权重统计: 最小值={gaussian_weight_matrix[gaussian_weight_matrix>0].min():.4f}, 最大值={gaussian_weight_matrix.max():.4f}, 平均值={gaussian_weight_matrix[gaussian_weight_matrix>0].mean():.4f}")
    
    # 4. 覆盖范围高斯权重矩阵（目标2专用，设施充足度）
    print("正在计算覆盖范围高斯权重矩阵（目标2专用）...")
    coverage_weight_matrix = np.zeros((n_combined, n_combined))
    coverage_weight_matrix[cover_mask] = gaussian_decay_for_coverage(distance_matrix[cover_mask])
    
    print(f"目标2覆盖权重矩阵计算完成，维度: {coverage_weight_matrix.shape}")
    print(f"目标2覆盖权重统计: 最小值={coverage_weight_matrix[coverage_weight_matrix>0].min():.4f}, 最大值={coverage_weight_matrix.max():.4f}, 平均值={coverage_weight_matrix[coverage_weight_matrix>0].mean():.4f}")
    
    # 绘制高斯衰减曲线对比图
    distances = np.linspace(0, COVER_RADIUS, 100)
    weights_o = [gaussian_decay_for_prob(d) for d in distances]
    weights_cov = [gaussian_decay_for_coverage(d) for d in distances]
    
    plt.figure(figsize=(10, 6))
    plt.plot(distances, weights_o, 'b-', linewidth=3, label=f'目标1: 专家派遣概率视角 (σ={GAUSSIAN_SIGMA_O})')
    plt.plot(distances, weights_cov, 'r-', linewidth=3, label=f'目标2: 设施充足度 (σ={GAUSSIAN_SIGMA_COVERAGE})')
    plt.xlabel('距离 (km)', fontsize=12)
    plt.ylabel('高斯衰减权重', fontsize=12)
    plt.title('专家派遣情景：目标1和目标2的高斯衰减曲线对比（0-40km）', fontsize=14)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(fontsize=12)
    plt.tight_layout()
    curve_path = os.path.join(output_dir, 'expert_gaussian_decay_curves_comparison.png')
    plt.savefig(curve_path, dpi=300, bbox_inches='tight')
    print(f"高斯衰减曲线对比图已保存至: {curve_path}")
    plt.show()
    
    # 统计最大覆盖能力
    max_coverage = np.max(np.sum(o_prob_matrix, axis=1)) if n_combined > 0 else 0
    print(f"单机库最大覆盖专家派遣概率总和: {max_coverage:.6f}")
    
    return distance_matrix, o_prob_matrix, gaussian_weight_matrix, coverage_weight_matrix


# 4. 生成初始可行解
def generate_combined_feasible_solution(n_combined, probs_combined):
    """生成初始可行解，考虑飞机数量"""
    if df_combined is None or distance_matrix is None or o_prob_matrix is None or gaussian_weight_matrix is None:
        print("错误：全局变量未初始化，无法生成初始解")
        return [0] * n_combined
    
    solution = [0] * n_combined  # 0=非机库，1-N=机库中的飞机数
    heliport_indices = []
    
    # 随机选择一定数量的机库（根据候选点数量调整）
    target_heliport_count = random.randint(max(5, n_combined // 20), max(10, n_combined // 10))
    
    # 创建候选点列表，按概率排序
    candidate_indices = list(range(n_combined))
    # 按概率降序排序
    candidate_indices.sort(key=lambda x: probs_combined[x], reverse=True)
    
    # 选择机库位置
    for idx in candidate_indices:
        if len(heliport_indices) >= target_heliport_count:
            break
            
        # 检查与已有机库的间距
        if all(distance_matrix[idx, h] >= MIN_HELIPORT_DISTANCE for h in heliport_indices):
            # 根据医院类型分配飞机数
            heliport_type = df_combined.iloc[idx]['候选点类型']
            min_aircraft, max_aircraft = AIRCRAFT_LIMITS[heliport_type]
            solution[idx] = random.randint(min_aircraft, max_aircraft)
            heliport_indices.append(idx)
    
    print(f"选择了{len(heliport_indices)}个机库作为初始解")
    
    # 使用修复函数确保满足全覆盖约束
    solution = repair_individual(solution, probs_combined)
    
    # 重新统计修复后的机库信息
    heliport_info = [(i, aircraft) for i, aircraft in enumerate(solution) if aircraft > 0]
    heliport_indices = [i for i, _ in heliport_info]
    total_aircraft = sum(aircraft for _, aircraft in heliport_info)
    
    # 检查未覆盖候选点数量
    uncovered = []
    for cand_idx in range(n_combined):
        if not any(distance_matrix[cand_idx, h] <= COVER_RADIUS for h in heliport_indices):
            uncovered.append(cand_idx)
    
    print(f"初始可行解生成完成：")
    print(f"  总机库数量: {len(heliport_indices)}")
    print(f"  总飞机数: {total_aircraft}")
    print(f"  未覆盖候选点数量: {len(uncovered)}")
    
    return solution


# 评估函数（直接使用原始目标值）
def evaluate(individual):
    # 获取机库信息（飞机数>0的点）
    heliport_info = [(i, aircraft) for i, aircraft in enumerate(individual) if aircraft > 0]
    heliport_indices = [i for i, _ in heliport_info]
    n_heliports = len(heliport_indices)
    n_total_candidates = len(individual)
    
    # 无任何机库 - 返回极差值（确保返回3个值）
    if n_heliports == 0:
        return (-1000.0, -1000.0, 1000.0)
    
    # 计算违规次数
    distance_violation = 0
    for i in range(len(heliport_indices)):
        for j in range(i+1, len(heliport_indices)):
            if distance_matrix[heliport_indices[i], heliport_indices[j]] < MIN_HELIPORT_DISTANCE:
                distance_violation += 1
    
    coverage_violation = 0
    for cand_idx in range(n_total_candidates):
        if not any(distance_matrix[cand_idx, h] <= COVER_RADIUS for h in heliport_indices):
            coverage_violation += 1
    total_violations = coverage_violation + distance_violation
    
    # 如果存在严重违规，返回极差值（确保返回3个值）
    if total_violations > 10:
        return (-1000.0, -1000.0, 1000.0)
    
    try:
        # 计算原始三目标值
        # 目标1：飞机视角 - 每架飞机40km内专家派遣概率之和的平均值（考虑高斯衰减）
        aircraft_prob_scores = []
        for h, aircraft_count in heliport_info:
            weighted_prob_sum = np.sum(
                o_prob_matrix[h] * gaussian_weight_matrix[h]
            )
            if aircraft_count > 0:
                aircraft_prob_scores.append(weighted_prob_sum / aircraft_count)

        # 修复：处理空列表的情况
        raw_obj1 = np.mean(aircraft_prob_scores) if aircraft_prob_scores else 0.0
        
        # 目标2：设施充足度
        facility_adequacy_scores = []
        for cand_idx in range(n_total_candidates):
            # 找到能覆盖该医院的机库
            covering_heliports = []
            covering_weights = []
            
            for h, aircraft_count in heliport_info:
                if distance_matrix[cand_idx, h] <= COVER_RADIUS:
                    covering_heliports.append(h)
                    weight = coverage_weight_matrix[cand_idx, h]
                    covering_weights.append(weight)
            
            if covering_heliports:
                # 计算加权飞机总数
                weighted_aircraft_sum = 0
                for h, weight in zip(covering_heliports, covering_weights):
                    weighted_aircraft_sum += individual[h] * weight
                
                # 设施充足度：加权飞机总数 × 该医院的专家派遣概率
                facility_score = weighted_aircraft_sum * (o_prob_matrix[cand_idx, cand_idx] + EPSILON)
                facility_adequacy_scores.append(facility_score)

        # 目标2：平均每个医院的设施充足度（最大化）
        raw_obj2 = np.mean(facility_adequacy_scores) if facility_adequacy_scores else 0.0
        
        # 目标3：总建设成本（最小化）- 使用log成本函数
        raw_obj3 = sum(heliport_cost(aircraft_count) for _, aircraft_count in heliport_info)
        
        # 确保返回浮点数（避免numpy类型问题）
        return (float(raw_obj1), float(raw_obj2), float(raw_obj3))
    
    except Exception as e:
        # 任何异常都返回兜底值（确保返回3个值）
        print(f"Evaluate函数异常: {e}")
        return (-1000.0, -1000.0, 1000.0)


# 5. 定义NSGA-II算法（三目标优化，考虑飞机数量）
def setup_combined_evolutionary_algorithm(n_combined, probs_combined):
    # DEAP Creator重复定义处理
    try:
        del creator.FitnessMulti
        del creator.Individual
    except AttributeError:
        pass  # 如果不存在，则忽略
    
    # 三目标优化方向：(目标1最大化, 目标2最大化, 目标3最小化)
    # 注意：目标2现在是设施充足度，需要最大化
    creator.create("FitnessMulti", base.Fitness, weights=(1.0, 1.0, -1.0))
    creator.create("Individual", list, fitness=creator.FitnessMulti)
    
    toolbox = base.Toolbox()
    
    # 整数编码：每个基因代表1个候选点的飞机数
    max_aircraft_all = max(max_aircraft for _, max_aircraft in AIRCRAFT_LIMITS.values())
    toolbox.register("attr_int", random.randint, 0, max_aircraft_all)
    toolbox.register("individual", tools.initRepeat, creator.Individual, 
                    toolbox.attr_int, n=n_combined)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    
    toolbox.register("evaluate", evaluate)
    
    # 遗传操作（带修复）
    def mutate_with_repair(individual, indpb):
        adjusted_indpb = min(0.01, indpb)
        for i in range(len(individual)):
            if random.random() < adjusted_indpb:
                if individual[i] > 0:
                    if random.random() < 0.5:
                        heliport_type = df_combined.iloc[i]['候选点类型']
                        min_aircraft, max_aircraft = AIRCRAFT_LIMITS[heliport_type]
                        individual[i] = random.randint(min_aircraft, max_aircraft)
                    else:
                        individual[i] = 0
                else:
                    if random.random() < 0.2:
                        heliport_type = df_combined.iloc[i]['候选点类型']
                        min_aircraft, max_aircraft = AIRCRAFT_LIMITS[heliport_type]
                        individual[i] = random.randint(min_aircraft, max_aircraft)
        return (repair_individual(individual, probs_combined),)
    
    def mate_with_repair(ind1, ind2):
        tools.cxTwoPoint(ind1, ind2)
        ind1 = repair_individual(ind1, probs_combined)
        ind2 = repair_individual(ind2, probs_combined)
        return ind1, ind2
    
    toolbox.register("mate", mate_with_repair)
    toolbox.register("mutate", mutate_with_repair, indpb=0.05)
    toolbox.register("select", tools.selNSGA2)
    
    return toolbox


# 6. 运行NSGA-II算法
def run_combined_nsga2(toolbox, n_population, n_generations, n_combined, probs_combined):
    # 初始化种群：70%贪心可行解 + 30%随机可行解
    pop = toolbox.population(n=n_population)
    n_feasible = min(30, n_population // 2)
    
    print(f"生成初始可行解（{n_feasible}个）...")
    for i in range(n_feasible):
        if random.random() < 0.7:
            feasible_sol = generate_combined_feasible_solution(n_combined, probs_combined)
        else:
            max_aircraft_all = max(max_aircraft for _, max_aircraft in AIRCRAFT_LIMITS.values())
            random_sol = [random.randint(0, max_aircraft_all) for _ in range(n_combined)]
            feasible_sol = repair_individual(random_sol, probs_combined)
        pop[i] = creator.Individual(feasible_sol)
        # 强制计算初始fitness（关键修复）
        pop[i].fitness.values = toolbox.evaluate(pop[i])
    
    # 对剩余种群个体也强制计算fitness
    for i in range(n_feasible, n_population):
        pop[i].fitness.values = toolbox.evaluate(pop[i])
        if random.random() < 0.7:
            feasible_sol = generate_combined_feasible_solution(n_combined, probs_combined)
        else:
            max_aircraft_all = max(max_aircraft for _, max_aircraft in AIRCRAFT_LIMITS.values())
            random_sol = [random.randint(0, max_aircraft_all) for _ in range(n_combined)]
            feasible_sol = repair_individual(random_sol, probs_combined)
        pop[i] = creator.Individual(feasible_sol)
    
    # 统计器
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean, axis=0)
    stats.register("std", np.std, axis=0)
    stats.register("min", np.min, axis=0)
    stats.register("max", np.max, axis=0)
    
    # 记录帕累托前沿进化过程
    all_fronts = []
    pareto_counts = []
    
    # 日志记录
    logbook = tools.Logbook()
    logbook.header = ['gen', 'nevals'] + stats.fields
    print(f"\n开始专家派遣NSGA-II优化（考虑飞机数量）:")
    print(f"种群大小={n_population}, 迭代次数={n_generations}, 总候选点数量={n_combined}")
    print(f"约束条件：机库间距≥{MIN_HELIPORT_DISTANCE}km, 覆盖半径≤{COVER_RADIUS}km")
    print(f"飞机数量限制：")
    for heliport_type, (min_ac, max_ac) in AIRCRAFT_LIMITS.items():
        if heliport_type == 'city':
            type_name = "城市医院"
        print(f"  {type_name}: {min_ac}-{max_ac}架飞机")
    print(f"建设成本函数：y = a*sqrt(z)+b，z为飞机数，边际成本递减")
    print(f"当飞机数=2时，成本=2；飞机数=8时，成本≈{heliport_cost(8):.4f}")
    print(f"目标1：飞机视角专家派遣概率均值（最大化）- 使用σ={GAUSSIAN_SIGMA_O}的高斯衰减")
    print(f"目标2：设施充足度（最大化）- 平均每个医院（概率加权）40km半径内搜索飞机数量，使用σ={GAUSSIAN_SIGMA_COVERAGE}的高斯衰减")
    print(f"目标3：总建设成本（最小化）")
    print(f"直接在原始目标值上进行优化")
    print(f"使用单线程运行")
    
    # 迭代进化（正式优化阶段）
    for gen in range(n_generations):
        # 1. 选择 - 确保所有个体都有有效的适应度值
        valid_pop = [ind for ind in pop if hasattr(ind.fitness, 'values') and len(ind.fitness.values) == 3]
        
        if len(valid_pop) < n_population // 2:
            print(f"第{gen}代：有效个体不足，补充新个体")
            for i in range(n_population - len(valid_pop)):
                if random.random() < 0.7:
                    feasible_sol = generate_combined_feasible_solution(n_combined, probs_combined)
                else:
                    max_aircraft_all = max(max_aircraft for _, max_aircraft in AIRCRAFT_LIMITS.values())
                    random_sol = [random.randint(0, max_aircraft_all) for _ in range(n_combined)]
                    feasible_sol = repair_individual(random_sol, probs_combined)
                new_ind = creator.Individual(feasible_sol)
                fit = toolbox.evaluate(new_ind)
                new_ind.fitness.values = fit
                valid_pop.append(new_ind)
        
        offspring = toolbox.select(valid_pop, len(valid_pop))
        offspring = list(map(toolbox.clone, offspring))
        
        # 2. 交叉
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < 0.8:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values
        
        # 3. 变异
        for mutant in offspring:
            if random.random() < 0.30:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        # 4. 重新计算无效个体适应度
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid_ind:
            fit = toolbox.evaluate(ind)
            ind.fitness.values = fit
        
        # 5. 精英保留
        current_feasible = [ind for ind in pop if hasattr(ind.fitness, 'values') and 
                   len(ind.fitness.values) == 3 and ind.fitness.values[0] > -500]
        if current_feasible:
            n_keep = max(1, int(len(current_feasible) * 0.2))
            best_feasible = tools.selBest(current_feasible, n_keep)
            valid_offspring = [ind for ind in offspring if hasattr(ind.fitness, 'values') and len(ind.fitness.values) == 3]
            if len(valid_offspring) >= len(offspring) - n_keep:
                offspring = tools.selBest(valid_offspring, len(valid_offspring) - n_keep) + best_feasible
        
        # 6. 更新种群
        pop[:] = offspring
        
        # 7. 记录帕累托前沿
        valid_pop_for_front = [ind for ind in pop if hasattr(ind.fitness, 'values') and len(ind.fitness.values) == 3]
        if len(valid_pop_for_front) > 0:
            current_front = tools.sortNondominated(valid_pop_for_front, len(valid_pop_for_front), first_front_only=True)[0]
            feasible_front = [ind for ind in current_front if ind.fitness.values[0] > -500]
            all_fronts.append((gen, feasible_front))
            pareto_counts.append(len(feasible_front))
        else:
            all_fronts.append((gen, []))
            pareto_counts.append(0)
        
        # 8. 打印日志
        valid_pop_for_stats = [ind for ind in pop if hasattr(ind.fitness, 'values') and len(ind.fitness.values) == 3]
        if len(valid_pop_for_stats) > 0:
            record = stats.compile(valid_pop_for_stats)
            logbook.record(gen=gen, nevals=len(invalid_ind), **record)
            
            # 统计当前种群中最优解的机库类型和飞机总数
            best_ind = tools.selBest(valid_pop_for_stats, 1)[0]
            heliport_info = [(i, aircraft) for i, aircraft in enumerate(best_ind) if aircraft > 0]
            heliport_indices = [i for i, _ in heliport_info]
            total_aircraft = sum(aircraft for _, aircraft in heliport_info)
            
            print(f"第{gen:3d}代 | 目标1(专家派遣概率)={record['avg'][0]:8.6f} | 目标2(设施充足度)={record['avg'][1]:6.4f} | 目标3(总成本)={record['avg'][2]:6.4f} | 帕累托解数={pareto_counts[-1]} | 最优解：机库{len(heliport_indices)}个，飞机{total_aircraft}架")
        else:
            logbook.record(gen=gen, nevals=len(invalid_ind), avg=(0,0,0), std=(0,0,0), min=(0,0,0), max=(0,0,0))
            print(f"第{gen:3d}代 | 无有效个体 | 帕累托解数=0")
    
    # 提取最终可行帕累托前沿
    valid_final_pop = [ind for ind in pop if hasattr(ind.fitness, 'values') and len(ind.fitness.values) == 3]
    if len(valid_final_pop) > 0:
        final_pareto = tools.sortNondominated(valid_final_pop, len(valid_final_pop), first_front_only=True)[0]
        feasible_pareto = [ind for ind in final_pareto if ind.fitness.values[0] > -500]
    else:
        feasible_pareto = []
    
    print(f"\n优化完成！共找到{len(feasible_pareto)}个可行帕累托最优解")
    
    return pop, logbook, feasible_pareto, all_fronts, pareto_counts


# 7. 筛选典型解
def select_combined_typical_solutions(pareto_front, n_solutions=10):
    if len(pareto_front) <= n_solutions:
        return pareto_front
    
    # 计算拥挤距离
    fits = np.array([ind.fitness.values for ind in pareto_front])
    crowding_dist = np.zeros(len(pareto_front))
    n_obj = fits.shape[1]
    
    for obj_idx in range(n_obj):
        sorted_indices = np.argsort(fits[:, obj_idx])
        sorted_fits = fits[sorted_indices, obj_idx]
        
        # 边界解设为无穷大
        crowding_dist[sorted_indices[0]] = float('inf')
        crowding_dist[sorted_indices[-1]] = float('inf')
        
        # 中间解计算
        for i in range(1, len(sorted_indices)-1):
            if crowding_dist[sorted_indices[i]] == float('inf'):
                continue
            obj_range = sorted_fits[-1] - sorted_fits[0]
            if obj_range == 0:
                obj_range = EPSILON
            crowding_dist[sorted_indices[i]] += (sorted_fits[i+1] - sorted_fits[i-1]) / obj_range
    
    # 结合拥挤距离和目标值分布，优先选择分布均匀的解
    n_select = min(n_solutions * 2, len(pareto_front))
    sorted_by_crowding = np.argsort(crowding_dist)[-n_select:]
    
    selected_indices = []
    remaining_indices = list(sorted_by_crowding)
    
    # 首先选择边界解（拥挤距离为无穷大）
    boundary_indices = [i for i in remaining_indices if crowding_dist[i] == float('inf')]
    selected_indices.extend(boundary_indices[:min(2, len(boundary_indices))])
    
    # 从剩余的解中选择，考虑目标值分布
    remaining_indices = [i for i in remaining_indices if i not in selected_indices]
    
    # 使用k-means思想选择分布均匀的解
    while len(selected_indices) < n_solutions and remaining_indices:
        if len(selected_indices) == 0:
            best_idx = remaining_indices[np.argmax([crowding_dist[i] for i in remaining_indices])]
            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)
        else:
            # 计算每个剩余解到已选解的平均距离
            avg_distances = []
            for i in remaining_indices:
                dist_to_selected = []
                for j in selected_indices:
                    dist = np.sqrt(np.sum((fits[i] - fits[j]) ** 2))
                    dist_to_selected.append(dist)
                avg_distances.append(np.mean(dist_to_selected))
            
            # 选择平均距离最大的解（即分布最均匀）
            best_idx = remaining_indices[np.argmax(avg_distances)]
            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)
    
    # 确保选择的解数量正确
    if len(selected_indices) > n_solutions:
        selected_indices = selected_indices[:n_solutions]
    
    typical_solutions = [pareto_front[i] for i in selected_indices]
    
    # 统计典型解的机库类型分布和飞机数
    print(f"\n典型解机库类型分布统计：")
    for idx, sol in enumerate(typical_solutions):
        heliport_info = [(i, aircraft) for i, aircraft in enumerate(sol) if aircraft > 0]
        heliport_indices = [i for i, _ in heliport_info]
        total_aircraft = sum(aircraft for _, aircraft in heliport_info)
        
        # 计算原始目标值
        fits = sol.fitness.values
        
        print(f"  典型解{idx}：机库{len(heliport_indices)}个，飞机{total_aircraft}架，目标1={fits[0]:.4f}，目标2={fits[1]:.4f}")
    
    return typical_solutions


# 8. 结果可视化
def visualize_combined_results(pareto_front, all_fronts, pareto_counts, log, n_generations):
    # 过滤第0代数据
    filtered_fronts = [(gen, front) for gen, front in all_fronts if gen > 0]
    filtered_pareto_counts = pareto_counts[1:] if len(pareto_counts) > 1 else pareto_counts
    
    plt.style.use('default')
    
    # 图1：综合结果图（2x3布局）
    fig1 = plt.figure(figsize=(24, 16))
    
    # 子图1：最终帕累托前沿（3D，按总成本着色）
    if len(pareto_front) > 0:
        ax1 = fig1.add_subplot(231, projection='3d')
        fits = np.array([ind.fitness.values for ind in pareto_front])
        scatter = ax1.scatter(fits[:, 0], fits[:, 1], fits[:, 2], 
                             c=fits[:, 2], cmap='coolwarm', s=60, alpha=0.8, edgecolors='black', linewidths=0.5)
        ax1.set_xlabel('目标1：飞机视角专家派遣概率均值（最大化）', fontsize=12, labelpad=10)
        ax1.set_ylabel('目标2：设施充足度（最大化）', fontsize=12, labelpad=10)
        ax1.set_zlabel('目标3：总建设成本（最小化）', fontsize=12, labelpad=10)
        ax1.set_title('专家派遣情景：最终帕累托前沿', fontsize=14, pad=15)
        cbar = plt.colorbar(scatter, ax=ax1, shrink=0.8)
        cbar.set_label('总建设成本（蓝低成本红高成本）', fontsize=10)
    
    # 子图2：目标1 vs 目标2（进化趋势，过滤第0代）
    ax2 = fig1.add_subplot(232)
    for gen, front in filtered_fronts:
        if len(front) > 0:
            fits = np.array([ind.fitness.values for ind in front])
            color = plt.cm.viridis(gen / n_generations)
            ax2.scatter(fits[:, 0], fits[:, 1], alpha=0.6, s=30, c=[color], edgecolors='none')
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(1, n_generations-1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax2)
    cbar.set_label('迭代代数', fontsize=10)
    ax2.set_xlabel('目标1：飞机视角专家派遣概率均值（最大化）', fontsize=12)
    ax2.set_ylabel('目标2：设施充足度（最大化）', fontsize=12)
    ax2.set_title('专家派遣概率 vs 设施充足度（进化趋势）', fontsize=14)
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # 子图3：目标1 vs 目标3（进化趋势，过滤第0代）
    ax3 = fig1.add_subplot(233)
    for gen, front in filtered_fronts:
        if len(front) > 0:
            fits = np.array([ind.fitness.values for ind in front])
            color = plt.cm.viridis(gen / n_generations)
            ax3.scatter(fits[:, 0], fits[:, 2], alpha=0.6, s=30, c=[color], edgecolors='none')
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(1, n_generations-1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax3)
    cbar.set_label('迭代代数', fontsize=10)
    ax3.set_xlabel('目标1：飞机视角专家派遣概率均值（最大化）', fontsize=12)
    ax3.set_ylabel('目标3：总建设成本（最小化）', fontsize=12)
    ax3.set_title('专家派遣概率 vs 总建设成本（进化趋势）', fontsize=14)
    ax3.grid(True, alpha=0.3, linestyle='--')
    
    # 子图4：目标2 vs 目标3（进化趋势，过滤第0代）
    ax4 = fig1.add_subplot(234)
    for gen, front in filtered_fronts:
        if len(front) > 0:
            fits = np.array([ind.fitness.values for ind in front])
            color = plt.cm.viridis(gen / n_generations)
            ax4.scatter(fits[:, 1], fits[:, 2], alpha=0.6, s=30, c=[color], edgecolors='none')
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(1, n_generations-1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax4)
    cbar.set_label('迭代代数', fontsize=10)
    ax4.set_xlabel('目标2：设施充足度（最大化）', fontsize=12)
    ax4.set_ylabel('目标3：总建设成本（最小化）', fontsize=12)
    ax4.set_title('设施充足度 vs 总建设成本（进化趋势）', fontsize=14)
    ax4.grid(True, alpha=0.3, linestyle='--')
    
    # 子图5：帕累托解数量变化（过滤第0代）
    ax5 = fig1.add_subplot(235)
    if len(filtered_pareto_counts) > 0:
        ax5.plot(range(1, len(filtered_pareto_counts)+1), filtered_pareto_counts, 'b-', linewidth=2.5, marker='o', markersize=4, markerfacecolor='orange')
        ax5.set_xlabel('迭代代数', fontsize=12)
        ax5.set_ylabel('帕累托解数目', fontsize=12)
        ax5.set_title('帕累托解数量变化趋势（过滤第0代）', fontsize=14)
        ax5.grid(True, alpha=0.3, linestyle='--')
        for i in range(0, len(filtered_pareto_counts), max(1, len(filtered_pareto_counts)//10)):
            ax5.text(i+1, filtered_pareto_counts[i]+0.5, str(filtered_pareto_counts[i]), ha='center', va='bottom', fontsize=8)
    
    # 子图6：成本函数图示
    ax6 = fig1.add_subplot(236)
    x = list(range(2, 9))  # 2-8架飞机
    y = [heliport_cost(i) for i in x]
    ax6.plot(x, y, 'b-o', linewidth=2, markersize=8)
    ax6.set_xlabel('飞机数量', fontsize=12)
    ax6.set_ylabel('建设成本', fontsize=12)
    ax6.set_title(f'专家派遣机库建设成本函数: y = a*sqrt(z)+b', fontsize=14)
    ax6.grid(True, alpha=0.3, linestyle='--')
    for i, cost in zip(x, y):
        ax6.text(i, cost+0.1, f'{cost:.2f}', ha='center', va='bottom', fontsize=10)
    
    # 保存综合结果图
    plt.tight_layout()
    output_path1 = os.path.join(output_dir, 'expert_comprehensive_results.png')
    plt.savefig(output_path1, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n综合结果图已保存至: {output_path1}")
    plt.show()
    
    # 图2：3D帕累托前沿进化图
    fig2 = plt.figure(figsize=(15, 10))
    ax7 = fig2.add_subplot(111, projection='3d')
    for gen, front in filtered_fronts:
        if len(front) > 0:
            fits = np.array([ind.fitness.values for ind in front])
            color = plt.cm.viridis(gen / n_generations)
            label = f'第{gen}代' if gen % 50 == 0 else ""
            ax7.scatter(fits[:, 0], fits[:, 1], fits[:, 2], 
                       c=[color], alpha=0.7, s=40, edgecolors='black', linewidths=0.3, label=label)
    
    ax7.set_xlabel('目标1：飞机视角专家派遣概率均值（最大化）', fontsize=12, labelpad=10)
    ax7.set_ylabel('目标2：设施充足度（最大化）', fontsize=12, labelpad=10)
    ax7.set_zlabel('目标3：总建设成本（最小化）', fontsize=12, labelpad=10)
    ax7.set_title('专家派遣情景：帕累托前沿3D进化趋势', fontsize=16, pad=20)
    
    # 颜色条
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(1, n_generations-1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax7, shrink=0.6, pad=0.1)
    cbar.set_label('迭代代数', fontsize=12)
    
    # 关键代图例
    handles, labels = [], []
    key_gens = [1, n_generations//4, n_generations//2, 3*n_generations//4, n_generations-1]
    for gen in key_gens:
        if gen < len(all_fronts):
            color = plt.cm.viridis(gen / n_generations)
            handles.append(plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, markersize=8, markeredgecolor='black'))
            labels.append(f'第{gen}代')
    ax7.legend(handles, labels, loc='upper left', fontsize=11, framealpha=0.9)
    
    # 保存3D图
    output_path2 = os.path.join(output_dir, 'expert_3d_evolution.png')
    plt.savefig(output_path2, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"3D进化趋势图已保存至: {output_path2}")
    plt.show()
    
    # 图3：目标进化曲线图
    fig3, (ax8, ax9, ax10) = plt.subplots(3, 1, figsize=(15, 12))
    
    gen_list = log.select("gen")
    avg_list = log.select("avg")
    
    # 过滤第0代数据
    if len(avg_list) > 1:
        filtered_gen = gen_list[1:]
        filtered_avg = avg_list[1:]
        
        # 子图1：目标1进化曲线
        ax8.plot(filtered_gen, [a[0] for a in filtered_avg], 'b-', linewidth=2.5, label='目标1：飞机视角专家派遣概率均值（最大化）', marker='o', markersize=4)
        ax8.set_xlabel('迭代代数', fontsize=12)
        ax8.set_ylabel('专家派遣概率均值', fontsize=12, color='b')
        ax8.tick_params(axis='y', labelcolor='b')
        ax8.set_title('目标1：飞机视角专家派遣概率均值进化曲线（过滤第0代）', fontsize=14)
        ax8.grid(True, alpha=0.3, linestyle='--')
        ax8.legend(fontsize=11)
        
        # 子图2：目标2进化曲线
        ax9.plot(filtered_gen, [a[1] for a in filtered_avg], 'g-', linewidth=2.5, label='目标2：设施充足度（最大化）', marker='s', markersize=4)
        ax9.set_xlabel('迭代代数', fontsize=12)
        ax9.set_ylabel('设施充足度', fontsize=12, color='g')
        ax9.tick_params(axis='y', labelcolor='g')
        ax9.set_title('目标2：设施充足度进化曲线（过滤第0代）', fontsize=14)
        ax9.grid(True, alpha=0.3, linestyle='--')
        ax9.legend(fontsize=11)
        
        # 子图3：目标3进化曲线
        ax10.plot(filtered_gen, [a[2] for a in filtered_avg], 'r-', linewidth=2.5, label='目标3：总建设成本（最小化）', marker='^', markersize=4)
        ax10.set_xlabel('迭代代数', fontsize=12)
        ax10.set_ylabel('总建设成本', fontsize=12, color='r')
        ax10.tick_params(axis='y', labelcolor='r')
        ax10.set_title('目标3：总建设成本进化曲线（过滤第0代）', fontsize=14)
        ax10.grid(True, alpha=0.3, linestyle='--')
        ax10.legend(fontsize=11)
    
    plt.tight_layout()
    output_path3 = os.path.join(output_dir, 'expert_objectives_evolution.png')
    plt.savefig(output_path3, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"目标进化曲线图已保存至: {output_path3}")
    plt.show()
    
    return fig1, fig2, fig3


# 9. 保存结果
def save_combined_results(pareto_front, typical_solutions, coords_combined, probs_combined):
    n_combined = len(df_combined)
    
    # 1. 保存所有帕累托解汇总
    all_results = []
    for sol_idx, ind in enumerate(pareto_front):
        # 获取机库信息
        heliport_info = [(i, aircraft) for i, aircraft in enumerate(ind) if aircraft > 0]
        heliport_indices = [i for i, _ in heliport_info]
        total_aircraft = sum(aircraft for _, aircraft in heliport_info)
        total_cost = sum(heliport_cost(aircraft) for _, aircraft in heliport_info)
        
        fits = ind.fitness.values
        
        # 计算违规信息
        coverage_violation = sum(
            1 for cand_idx in range(n_combined) 
            if not any(distance_matrix[cand_idx, h] <= COVER_RADIUS for h in heliport_indices)
        )
        distance_violation = sum(
            1 for i in range(len(heliport_indices)) for j in range(i+1, len(heliport_indices))
            if distance_matrix[heliport_indices[i], heliport_indices[j]] < MIN_HELIPORT_DISTANCE
        )
        
        # 计算详细指标
        # 目标1：飞机视角专家派遣概率均值
        aircraft_prob_scores = []
        for h, aircraft_count in heliport_info:
            if aircraft_count > 0:
                weighted_prob_sum = np.sum(
                    o_prob_matrix[h] * gaussian_weight_matrix[h]
                )
                aircraft_prob_scores.append(weighted_prob_sum / aircraft_count)
        
        if not aircraft_prob_scores:
            raw_obj1 = 0
        else:
            raw_obj1 = np.mean(aircraft_prob_scores)
        
        # 目标2：设施充足度
        facility_adequacy_scores = []
        for cand_idx in range(n_combined):
            # 找到能覆盖该医院的机库
            covering_heliports = []
            covering_weights = []
            
            for h, aircraft_count in heliport_info:
                if distance_matrix[cand_idx, h] <= COVER_RADIUS:
                    covering_heliports.append(h)
                    weight = coverage_weight_matrix[cand_idx, h]
                    covering_weights.append(weight)
            
            if covering_heliports:
                # 计算加权飞机总数
                weighted_aircraft_sum = 0
                for h, weight in zip(covering_heliports, covering_weights):
                    weighted_aircraft_sum += ind[h] * weight
                
                # 设施充足度：加权飞机总数 × 该医院的专家派遣概率
                facility_score = weighted_aircraft_sum * (o_prob_matrix[cand_idx, cand_idx] + EPSILON)
                facility_adequacy_scores.append(facility_score)
        
        if not facility_adequacy_scores:
            raw_obj2 = 0
        else:
            raw_obj2 = np.mean(facility_adequacy_scores)
        
        all_results.append({
            '解编号': sol_idx,
            '目标1_飞机视角专家派遣概率均值': round(fits[0], 6),
            '目标2_设施充足度': round(fits[1], 6),
            '目标3_总建设成本': round(fits[2], 4),
            '机库总数': len(heliport_indices),
            '飞机总数': total_aircraft,
            '实际总建设成本': round(total_cost, 4),
            '未覆盖候选点数': coverage_violation,
            '机库间距违规数': distance_violation,
            '机库索引列表': ','.join(map(str, heliport_indices)),
            '机库飞机数列表': ','.join(map(str, [aircraft for _, aircraft in heliport_info])),
            '机库名称列表': ','.join([df_combined.iloc[j]['候选点名称'] for j in heliport_indices])
        })
    
    # 保存汇总CSV
    all_result_df = pd.DataFrame(all_results)
    all_result_path = os.path.join(output_dir, 'expert_all_pareto_solutions.csv')
    all_result_df.to_csv(all_result_path, index=False, encoding='utf-8-sig')
    print(f"所有帕累托解汇总已保存至: {all_result_path}")
    
    # 2. 保存典型解详情
    typical_results = []
    for typ_idx, ind in enumerate(typical_solutions):
        # 获取机库信息
        heliport_info = [(i, aircraft) for i, aircraft in enumerate(ind) if aircraft > 0]
        heliport_indices = [i for i, _ in heliport_info]
        total_aircraft = sum(aircraft for _, aircraft in heliport_info)
        total_cost = sum(heliport_cost(aircraft) for _, aircraft in heliport_info)
        
        fits = ind.fitness.values
        
        # 违规统计
        distance_violation = sum(
            1 for i in range(len(heliport_indices)) for j in range(i+1, len(heliport_indices))
            if distance_matrix[heliport_indices[i], heliport_indices[j]] < MIN_HELIPORT_DISTANCE
        )
        
        # 构建基础信息字典
        current_entry = {
            '典型解编号': typ_idx,
            '目标1_飞机视角专家派遣概率均值': round(fits[0], 6),
            '目标2_设施充足度': round(fits[1], 6),
            '目标3_总建设成本': round(fits[2], 4),
            '机库总数': len(heliport_indices),
            '飞机总数': total_aircraft,
            '实际总建设成本': round(total_cost, 4),
            '机库间距违规数': distance_violation
        }
        typical_results.append(current_entry)
        
        # 每个机库的详细信息
        heliport_details = []
        for h, aircraft_count in heliport_info:
            # 该机库覆盖的候选点
            covered_candidates = []
            covered_count = 0
            h_prob_score = 0
            h_weighted_prob_score = 0
            
            for cand_idx in range(n_combined):
                if distance_matrix[h, cand_idx] <= COVER_RADIUS:
                    prob_score = o_prob_matrix[h][cand_idx]
                    weight = gaussian_weight_matrix[h, cand_idx]
                    weighted_prob_score = prob_score * weight
                    
                    h_prob_score += prob_score
                    h_weighted_prob_score += weighted_prob_score
                    covered_count += 1
                    
                    covered_candidates.append({
                        '候选点索引': cand_idx,
                        '候选点名称': df_combined.iloc[cand_idx]['候选点名称'],
                        '距离机库_km': round(distance_matrix[h, cand_idx], 2),
                        '高斯衰减权重': round(weight, 4),
                        '专家派遣概率': round(prob_score, 6),
                        '加权专家派遣概率': round(weighted_prob_score, 6)
                    })
            
            # 按加权概率降序排序
            covered_candidates.sort(key=lambda x: x['加权专家派遣概率'], reverse=True)
            top10_covered = '; '.join([f"{c['候选点名称']}(权重:{c['高斯衰减权重']:.2f}, 加权概率:{c['加权专家派遣概率']:.4f})" for c in covered_candidates[:10]])
            if len(covered_candidates) > 10:
                top10_covered += f"; ...（共{len(covered_candidates)}个）"
            
            # 机库详情
            heliport_details.append({
                '典型解编号': typ_idx,
                '机库索引': h,
                '机库名称': df_combined.iloc[h]['候选点名称'],
                '机库类型': df_combined.iloc[h]['候选点类型'],
                '飞机数量': aircraft_count,
                '机库建设成本': round(heliport_cost(aircraft_count), 4),
                '经度_WGS84': round(coords_combined[h][0], 6),
                '纬度_WGS84': round(coords_combined[h][1], 6),
                '自身专家派遣概率': round(probs_combined[h], 6),
                '覆盖候选点总数': len(covered_candidates),
                '机库专家派遣概率总得分': round(h_prob_score, 6),
                '机库加权专家派遣概率总得分': round(h_weighted_prob_score, 6),
                'Top10覆盖候选点': top10_covered,
                '平均覆盖距离_km': round(np.mean([c['距离机库_km'] for c in covered_candidates]), 2) if covered_candidates else 0.0,
                '平均高斯权重': round(np.mean([c['高斯衰减权重'] for c in covered_candidates]), 4) if covered_candidates else 0.0
            })
        
        # 保存单个典型解详情
        detail_path = os.path.join(output_dir, f'expert_typical_solution_{typ_idx}_details.csv')
        pd.DataFrame(heliport_details).to_csv(detail_path, index=False, encoding='utf-8-sig')
        print(f"典型解{typ_idx}机库详情已保存至: {detail_path}")
    
    # 保存典型解汇总
    typical_summary_df = pd.DataFrame(typical_results)
    typical_summary_path = os.path.join(output_dir, 'expert_typical_solutions_summary.csv')
    typical_summary_df.to_csv(typical_summary_path, index=False, encoding='utf-8-sig')
    print(f"典型解汇总已保存至: {typical_summary_path}")
    
    # 3. 保存目标值统计信息
    if len(pareto_front) > 0:
        fits = np.array([ind.fitness.values for ind in pareto_front])
        # 统计飞机数
        total_aircraft_counts = []
        
        for ind in pareto_front:
            heliport_info = [(i, aircraft) for i, aircraft in enumerate(ind) if aircraft > 0]
            total_aircraft = sum(aircraft for _, aircraft in heliport_info)
            total_aircraft_counts.append(total_aircraft)
        
        metrics_stats = {
            '指标名称': ['飞机视角专家派遣概率均值', '设施充足度', '总建设成本', '总飞机数'],
            '最小值': [round(fits[:, 0].min(), 6), round(fits[:, 1].min(), 6), round(fits[:, 2].min(), 4), 
                      min(total_aircraft_counts) if total_aircraft_counts else 0],
            '最大值': [round(fits[:, 0].max(), 6), round(fits[:, 1].max(), 6), round(fits[:, 2].max(), 4),
                      max(total_aircraft_counts) if total_aircraft_counts else 0],
            '平均值': [round(fits[:, 0].mean(), 6), round(fits[:, 1].mean(), 6), round(fits[:, 2].mean(), 4),
                      round(np.mean(total_aircraft_counts), 1) if total_aircraft_counts else 0],
            '标准差': [round(fits[:, 0].std(), 6), round(fits[:, 1].std(), 6), round(fits[:, 2].std(), 4),
                      round(np.std(total_aircraft_counts), 1) if total_aircraft_counts else 0]
        }
        metrics_path = os.path.join(output_dir, 'expert_metrics_statistics.csv')
        pd.DataFrame(metrics_stats).to_csv(metrics_path, index=False, encoding='utf-8-sig')
        print(f"目标值统计信息已保存至: {metrics_path}")
    
    # 4. 保存候选点基础信息
    candidate_info = df_combined[['候选点名称', '候选点类型', 'WGS84_Longitude', 'WGS84_Latitude', '专家派遣概率']].copy()
    candidate_info['候选点索引'] = range(len(candidate_info))
    candidate_info_path = os.path.join(output_dir, 'expert_candidate_points_info.csv')
    candidate_info.to_csv(candidate_info_path, index=False, encoding='utf-8-sig')
    print(f"候选点基础信息已保存至: {candidate_info_path}")
    
    print(f"\n专家派遣优化结果文件已保存至: {output_dir}")
    print(f"飞机数量限制：")
    for heliport_type, (min_ac, max_ac) in AIRCRAFT_LIMITS.items():
        if heliport_type == 'city':
            type_name = "城市医院"
        print(f"  {type_name}: {min_ac}-{max_ac}架飞机")
    print(f"建设成本函数：y = a*sqrt(z)+b，z为飞机数，边际成本递减")
    print(f"当飞机数=2时，成本=2；飞机数=8时，成本≈{heliport_cost(8):.4f}")
    print(f"目标1：飞机视角专家派遣概率均值（最大化）- 使用σ={GAUSSIAN_SIGMA_O}的高斯衰减")
    print(f"目标2：设施充足度（最大化）- 平均每个医院（概率加权）40km半径内搜索飞机数量，使用σ={GAUSSIAN_SIGMA_COVERAGE}的高斯衰减")
    print(f"目标3：总建设成本（最小化）")
    print(f"直接在原始目标值上进行优化")
    
    return all_result_df


# 主函数
def main():
    # ====================== 参数配置 ======================
    # 专家派遣数据文件路径
    city_file = '城市医院.csv'
    
    # 算法参数
    n_population = 200    # 种群大小（根据数据量调整）
    n_generations = 50    # 迭代次数（根据数据量调整）
    n_typical_solutions = 5  # 典型解数量
    # ======================================================
    
    print("=== 专家派遣情景：机库选址优化 ===")
    print(f"数据文件: {city_file}")
    print(f"飞机数量限制：")
    for heliport_type, (min_ac, max_ac) in AIRCRAFT_LIMITS.items():
        if heliport_type == 'city':
            type_name = "城市医院"
        print(f"  {type_name}: {min_ac}-{max_ac}架飞机")
    print(f"建设成本函数：y = a*sqrt(z)+b，z为飞机数，边际成本递减")
    print(f"当飞机数=2时，成本=2；飞机数=8时，成本≈{heliport_cost(8):.4f}")
    print(f"目标1：飞机视角 - 每架飞机40km内专家派遣概率之和的平均值（最大化）- 使用σ={GAUSSIAN_SIGMA_O}的高斯衰减")
    print(f"目标2：设施充足度 - 平均每个医院（概率加权）40km半径内搜索飞机数量（最大化）- 使用σ={GAUSSIAN_SIGMA_COVERAGE}的高斯衰减")
    print(f"目标3：总建设成本（最小化）")
    print(f"直接在原始目标值上进行优化")
    print(f"使用单线程运行")
    
    # 1. 加载专家派遣数据
    print("\n=== 开始加载专家派遣数据 ===")
    df_combined, coords_combined, probs_combined = load_expert_data(city_file)
    n_combined = len(df_combined)
    
    # 2. 计算核心矩阵
    print("\n=== 计算核心矩阵 ===")
    distance_matrix, o_prob_matrix, gaussian_weight_matrix, coverage_weight_matrix = compute_combined_core_matrices(coords_combined, probs_combined)
    
    # 3. 初始化NSGA-II算法工具箱
    print("\n=== 初始化NSGA-II算法（专家派遣情景，单线程运行） ===")
    toolbox = setup_combined_evolutionary_algorithm(n_combined, probs_combined)
    
    # 4. 运行NSGA-II优化
    print("\n=== 执行NSGA-II迭代优化 ===")
    pop, log, pareto_front, all_fronts, pareto_counts = run_combined_nsga2(
        toolbox, n_population, n_generations, n_combined, probs_combined
    )
    
    # 5. 筛选典型解
    print("\n=== 筛选典型帕累托解 ===")
    typical_solutions = select_combined_typical_solutions(pareto_front, n_typical_solutions)
    
    # 6. 结果可视化
    print("\n=== 生成可视化图表 ===")
    visualize_combined_results(pareto_front, all_fronts, pareto_counts, log, n_generations)
    
    # 7. 保存结果文件
    print("\n=== 保存优化结果 ===")
    save_combined_results(pareto_front, typical_solutions, coords_combined, probs_combined)
    
    # 8. 打印最终典型解汇总
    print(f"\n=== 典型最优解汇总（原始目标值）===")
    print(f"{'解编号':<6} {'专家派遣概率':<20} {'设施充足度':<18} {'总建设成本':<16} {'机库数':<8} {'飞机总数':<8}")
    print("-" * 120)
    for typ_idx, sol in enumerate(typical_solutions):
        fits = sol.fitness.values
        heliport_info = [(i, aircraft) for i, aircraft in enumerate(sol) if aircraft > 0]
        total_aircraft = sum(aircraft for _, aircraft in heliport_info)
        total_cost = sum(heliport_cost(aircraft) for _, aircraft in heliport_info)
        heliport_indices = [i for i, _ in heliport_info]
        
        print(f"{typ_idx:<6} {fits[0]:<20.6f} {fits[1]:<18.6f} {fits[2]:<16.4f} {len(heliport_indices):<8} {total_aircraft:<8}")
    
    print(f"\n=== 专家派遣机库选址优化任务全部完成 ===")
    print(f"所有结果文件存储路径: {output_dir}")
    print(f"关键文件说明：")
    print(f"  - expert_typical_solutions_summary.csv：典型解汇总（含原始目标值）")
    print(f"  - expert_candidate_points_info.csv：所有候选点基础信息")
    print(f"  - expert_gaussian_decay_curves_comparison.png：目标1和目标2的高斯衰减曲线对比图")

if __name__ == "__main__":
    main()