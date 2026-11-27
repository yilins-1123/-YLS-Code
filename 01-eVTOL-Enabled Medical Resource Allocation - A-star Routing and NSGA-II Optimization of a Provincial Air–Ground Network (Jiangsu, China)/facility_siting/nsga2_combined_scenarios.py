import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms
import random
import os
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.font_manager as fm
from math import sqrt
from scipy.spatial.distance import cdist

# 创建输出文件夹
current_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(current_dir, '综合情景选址优化2')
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
df_combined = None  # 合并后的所有候选点数据
distance_matrix = None  # 合并后候选点间距离矩阵

# S1、S2、S3情景的目标矩阵
s1_o_prob_matrix = None  # S1: 紧急like
s2_o_prob_matrix = None  # S2: 一般like
s3_o_prob_matrix = None  # S3: 城市医院的like

# 高斯权重矩阵（三个情景使用相同的衰减函数）
gaussian_weight_matrix = None
coverage_weight_matrix = None

# 约束条件
MIN_HELIPORT_DISTANCE = 40  # 机库间最小距离（公里）
COVER_RADIUS = 40  # 覆盖半径（公里）
EPSILON = 1e-6  # 数值稳定性参数

# 高斯函数参数（更接近实际的衰减曲线）
GAUSSIAN_SIGMA_O = 34.17  # 目标1的O概率高斯标准差
GAUSSIAN_SIGMA_COVERAGE = 34.17  # 目标2的设施充足度高斯标准差
MAX_WEIGHT_AFTER_ZERO = 0.8  # d>0时的最大权重（压缩至0.8）

# 综合情景权重
SCENARIO_WEIGHTS = {
    'S1': 0.5,   # 10/20 = 0.5
    'S2': 0.15,  # 3/20 = 0.15
    'S3': 0.35   # 7/20 = 0.35
}

# 飞机数量相关参数 - 包括城市医院
AIRCRAFT_LIMITS = {
    'county': (1, 3),      # 县城医院：1-3架飞机
    'town': (1, 1),        # 乡镇卫生院：1架飞机
    'community': (1, 1),   # 社区卫生服务中心：1架飞机
    'city': (1, 3)         # 城市医院：1-3架飞机
}

# 高斯距离衰减函数 - 新增幅值压缩：d=0时权重=1，d>0时最大权重=0.8
def gaussian_decay(distance, sigma, max_distance=COVER_RADIUS):
    """
    计算高斯距离衰减权重（新增幅值压缩）：
    - d=0时，权重=1.0
    - 0<d≤max_distance时，权重=原高斯值 * 0.8（最大0.8）
    - d>max_distance时，权重=0
    """
    # 将输入转换为numpy数组（兼容标量/数组输入）
    distance_array = np.asarray(distance, dtype=float)
    
    # 初始化权重数组
    weights = np.zeros_like(distance_array, dtype=float)
    
    # 1. 筛选有效距离（≤最大覆盖半径）
    valid_mask = distance_array <= max_distance
    valid_distances = distance_array[valid_mask]
    
    if np.any(valid_mask):
        # 2. 计算原始高斯权重（d=0时=1，d增大时衰减）
        raw_gaussian = np.exp(-0.5 * (valid_distances / sigma) ** 2)
        
        # 3. 幅值压缩：d=0时保留1.0，d>0时缩放至0~0.8
        # 先标记d=0的位置
        zero_mask = valid_distances == 0
        # 非0位置：原始高斯值 * 0.8
        non_zero_mask = ~zero_mask
        
        # 赋值：d=0 → 1.0；d>0 → 原高斯值*0.8
        weights[valid_mask] = raw_gaussian * MAX_WEIGHT_AFTER_ZERO
        weights[valid_mask][zero_mask] = 1.0  # 强制d=0时权重=1
    
    # 兼容标量输入返回
    if isinstance(distance, (int, float)):
        return float(weights)
    return weights

# 目标1专用高斯衰减函数
def gaussian_decay_for_o_prob(distance):
    """目标1的高斯衰减：d=0→1.0，d>0→最大0.8，40km处≈0.16（原0.2*0.8）"""
    return gaussian_decay(distance, GAUSSIAN_SIGMA_O)

# 目标2专用高斯衰减函数
def gaussian_decay_for_coverage(distance):
    """目标2的高斯衰减：d=0→1.0，d>0→最大0.8，40km处≈0.16"""
    return gaussian_decay(distance, GAUSSIAN_SIGMA_COVERAGE)

# 机库建设成本函数
def heliport_cost(aircraft_count):
    if aircraft_count <= 0:
        return 0.0
    
    z = float(aircraft_count)
    
    a = 3 / (sqrt(5) - 1)
    b = 1 - a
    
    return a * sqrt(z) + b

def calculate_comprehensive_objectives(individual):
    """
    计算综合情景下的目标函数值
    【核心修复】目标1：严格按单飞机视角计算，保留原始概率量级，无过度稀释
    """
    try:
        # 提取有效机库信息（仅保留飞机数量>0的机库）
        heliport_info = [(i, aircraft) for i, aircraft in enumerate(individual) if aircraft > 0]
        n_total_candidates = len(individual)  # O点（医疗设施）总数
        
        # 无任何有效机库时，返回默认值
        if not heliport_info:
            return (0.0, 0.0, 0.0)
        
        # ========== 补充定义：O点类型映射 + 场景筛选规则 ==========
        O_POINT_TYPES = {
            idx: row['候选点类型'] 
            for idx, row in df_combined.iterrows()
        }
        SCENARIO_O_FILTER = {
            "S1": ["town", "community", "county"],  # S1：乡镇/社区/县城医院
            "S2": ["town", "community", "county"],  # S2：乡镇/社区/县城医院
            "S3": ["city"]                           # S3：城市医院
        }
        
        # ===================== 目标1：单飞机视角40km内加权概率和均值（最大化） =====================
        scenario_obj1_scores = {'S1': 0.0, 'S2': 0.0, 'S3': 0.0}
        
        for scenario in SCENARIO_WEIGHTS.keys():
            # 匹配对应情景的需求概率矩阵
            demand_prob_matrix = {
                'S1': s1_o_prob_matrix,
                'S2': s2_o_prob_matrix,
                'S3': s3_o_prob_matrix
            }[scenario]
            
            # 存储每一架飞机的独立得分（核心：按飞机维度计算）
            all_single_aircraft_scores = []
            
            for h_idx, aircraft_count in heliport_info:
                # 遍历该机库的每一架飞机（每架飞机得分独立计算）
                for _ in range(aircraft_count):
                    single_aircraft_score = 0.0
                    
                    # 遍历所有O点，筛选40km内+符合场景类型的O点
                    for cand_idx in range(n_total_candidates):
                        # 过滤1：O点类型匹配当前场景
                        o_type = O_POINT_TYPES.get(cand_idx, "")
                        if o_type not in SCENARIO_O_FILTER[scenario]:
                            continue
                        
                        # 过滤2：距离≤40km（覆盖半径内）
                        dist = distance_matrix[h_idx, cand_idx]
                        if dist > COVER_RADIUS:
                            continue
                        
                        # 核心计算：原始概率（1以上）× 高斯衰减权重（保留原始量级）
                        raw_prob = demand_prob_matrix[h_idx][cand_idx]  # 原始概率（未稀释）
                        gaussian_weight = gaussian_weight_matrix[h_idx][cand_idx]  # 高斯衰减权重
                        single_aircraft_score += raw_prob * gaussian_weight
                    
                    # 记录单架飞机的得分
                    all_single_aircraft_scores.append(single_aircraft_score)
            
            # 该场景下的目标1：所有飞机得分的均值（仅1次均值，无额外稀释）
            scenario_obj1_scores[scenario] = np.mean(all_single_aircraft_scores) if all_single_aircraft_scores else 0.0
        
        # 多情景加权得到最终目标1（保留原始概率量级）
        obj1 = sum(
            scenario_obj1_scores[scenario] * weight
            for scenario, weight in SCENARIO_WEIGHTS.items()
        )
        
        # ===================== 目标2（保留原逻辑） =====================
        scenario_obj2_scores = {'S1': 0.0, 'S2': 0.0, 'S3': 0.0}
        
        for scenario in SCENARIO_WEIGHTS.keys():
            if scenario == 'S1':
                demand_prob_matrix = s1_o_prob_matrix
            elif scenario == 'S2':
                demand_prob_matrix = s2_o_prob_matrix
            else:
                demand_prob_matrix = s3_o_prob_matrix
            
            facility_adequacy_scores = []
            for cand_idx in range(n_total_candidates):
                weighted_aircraft_sum = 0.0
                for h_idx, aircraft_count in heliport_info:
                    if distance_matrix[cand_idx, h_idx] <= COVER_RADIUS:
                        # 统一使用高斯权重矩阵，保证逻辑一致性
                        decay_weight = gaussian_weight_matrix[cand_idx, h_idx]
                        weighted_aircraft_sum += individual[h_idx] * decay_weight
                # 移除多余的概率乘法，仅保留飞机数加权和
                candidate_demand_prob = np.clip(demand_prob_matrix[cand_idx, cand_idx], EPSILON, 1.0)
                facility_score = weighted_aircraft_sum
                facility_adequacy_scores.append(facility_score)
            
            scenario_obj2_scores[scenario] = np.mean(facility_adequacy_scores) if len(facility_adequacy_scores) > 0 else 0.0
        
        obj2 = sum(
            scenario_obj2_scores[scenario] * weight
            for scenario, weight in SCENARIO_WEIGHTS.items()
        )
        
        # ===================== 目标3（保留原逻辑） =====================
        obj3 = sum(heliport_cost(aircraft_count) for _, aircraft_count in heliport_info)
        
        # 最终校验：增强数值防护（避免Inf/NaN，保证非负）
        obj1 = float(np.clip(obj1, 0, np.inf)) if not np.isnan(obj1) else 0.0
        obj2 = float(np.clip(obj2, 0, np.inf)) if not np.isnan(obj2) else 0.0
        obj3 = float(np.clip(obj3, 0, np.inf)) if not np.isnan(obj3) else 0.0
        
        return (obj1, obj2, obj3)
    
    except Exception as e:
        # 补充详细错误栈，便于定位问题
        import traceback
        print(f"计算综合目标出错: {str(e)}\n错误详情: {traceback.format_exc()}，返回默认值")
        return (0.0, 0.0, 0.0)  # 异常时兜底
# 1. 修复函数（确保解满足约束：机库间距、全覆盖）
import random

def repair_individual(individual):
    """
    修复个体，确保满足约束条件
    个体表示：每个元素为0-N的整数，0表示不是机库，1-N表示机库中的飞机数
    """
    if df_combined is None or distance_matrix is None:
        print("错误：全局变量未初始化，无法执行修复操作")
        return individual
    
    n_total_candidates = len(individual)  # 合并后的总候选点数量
    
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
        
        # ===== 核心修改：按优先级排序候选机库 =====
        candidate_priority = []
        for i in candidates:
            cand_type = df_combined.iloc[i]['候选点类型']
            # 按规则计算加权概率得分
            if cand_type == 'city':
                # 城市医院：仅计算S3概率×0.35
                s3_prob_sum = sum(s3_o_prob_matrix[i][j] for j in range(n_total_candidates) 
                                 if distance_matrix[i][j] <= COVER_RADIUS)
                prob_score = s3_prob_sum * SCENARIO_WEIGHTS['S3']  # ×0.35
            else:
                # 其他医院：S1×0.5 + S2×0.15
                s1_prob_sum = sum(s1_o_prob_matrix[i][j] for j in range(n_total_candidates) 
                                 if distance_matrix[i][j] <= COVER_RADIUS)
                s2_prob_sum = sum(s2_o_prob_matrix[i][j] for j in range(n_total_candidates) 
                                 if distance_matrix[i][j] <= COVER_RADIUS)
                prob_score = (s1_prob_sum * SCENARIO_WEIGHTS['S1']) + (s2_prob_sum * SCENARIO_WEIGHTS['S2'])
            # 综合得分 = 概率加权得分（核心）
            total_score = prob_score
            candidate_priority.append((i, total_score))

        # 按概率加权得分降序排序
        candidate_priority.sort(key=lambda x: x[1], reverse=True)
        sorted_candidates = [i for i, _ in candidate_priority]
        
        # 优先选已有机库（若存在），否则选优先级最高的候选
        if any(i in heliport_indices for i in sorted_candidates):
            best_heliport = max([i for i in sorted_candidates if i in heliport_indices],
                               key=lambda x: candidate_priority[[x for x, _ in candidate_priority].index(x)][1])
        else:
            best_heliport = sorted_candidates[0]  # 选优先级最高的
        
        # 添加新的机库，根据医院类型分配飞机数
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
        
        # 计算所有机库的综合得分（多情景加权）
        heliport_scores = calculate_heliport_comprehensive_score(heliport_indices, n_total_candidates)
        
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
    
    # 第三步：删除冗余机库（核心修改部分）
    redundant = []
    # 先计算所有机库的综合得分（多情景加权+覆盖效率）
    heliport_comprehensive_scores = calculate_heliport_comprehensive_score(
        heliport_indices, n_total_candidates, include_efficiency=True, individual=individual
    )
    
    for h in heliport_indices:
        temp_helis = [x for x in heliport_indices if x != h]
        # 检查1：所有候选点仍被覆盖
        still_covered = all(
            any(distance_matrix[cand, x] <= COVER_RADIUS for x in temp_helis) 
            for cand in range(n_total_candidates)
        )
        # 检查2：剩余机库间距≥40km
        distance_ok = all(
            distance_matrix[temp_helis[i], temp_helis[j]] >= MIN_HELIPORT_DISTANCE 
            for i in range(len(temp_helis)) for j in range(i+1, len(temp_helis))
        )
        
        if still_covered and distance_ok:
            redundant.append(h)
    
    # 最多删除20%冗余机库（确保至少保留1个）
    if redundant and len(heliport_indices) > 1:
        max_remove = max(1, int(len(redundant) * 0.2))
        max_remove = min(max_remove, len(redundant))
        max_remove = min(max_remove, len(heliport_indices) - 1)
        
        # ===== 核心修改：冗余机库得分计算逻辑 =====
        # 1. 为冗余机库计算综合得分（多情景加权+覆盖效率）
        redundant_scores = [
            (h, heliport_comprehensive_scores[h]) 
            for h in redundant if h in heliport_comprehensive_scores
        ]
        # 2. 升序排序：得分低的优先删除（覆盖价值/效率更低）
        redundant_scores.sort(key=lambda x: x[1])
        
        # 3. 执行删除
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
        
        # 计算两个机库的综合得分（多情景加权）
        score1 = calculate_single_heliport_score(h1, n_total_candidates)
        score2 = calculate_single_heliport_score(h2, n_total_candidates)
        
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

# ===== 新增：机库得分计算辅助函数 =====
def calculate_single_heliport_score(h, n_total_candidates):
    """计算单个机库的综合得分（多情景加权）"""
    heliport_type = df_combined.iloc[h]['候选点类型']
    # 覆盖范围内的概率总和
    s1_sum = sum(s1_o_prob_matrix[h][j] for j in range(n_total_candidates) 
                 if distance_matrix[h][j] <= COVER_RADIUS)
    s2_sum = sum(s2_o_prob_matrix[h][j] for j in range(n_total_candidates) 
                 if distance_matrix[h][j] <= COVER_RADIUS)
    s3_sum = sum(s3_o_prob_matrix[h][j] for j in range(n_total_candidates) 
                 if distance_matrix[h][j] <= COVER_RADIUS)
    
    # 按机库类型加权
    if heliport_type == 'city':
        score = s3_sum * SCENARIO_WEIGHTS['S3']
    else:
        score = s1_sum * SCENARIO_WEIGHTS['S1'] + s2_sum * SCENARIO_WEIGHTS['S2']
    return score

def calculate_heliport_comprehensive_score(heliport_indices, n_total_candidates, include_efficiency=False, individual=None):
    """
    计算机库综合得分
    :param include_efficiency: 是否包含覆盖效率（单位飞机得分）
    :param individual: 个体数组（用于获取飞机数量）
    :return: 机库得分字典 {h: score}
    """
    scores = {}
    for h in heliport_indices:
        # 基础得分（多情景加权）
        base_score = calculate_single_heliport_score(h, n_total_candidates)
        
        # 覆盖效率：单位飞机的得分（避免大机库占用过多资源）
        if include_efficiency and individual is not None and individual[h] > 0:
            aircraft_count = individual[h]
            efficiency_score = base_score / aircraft_count  # 单位飞机覆盖价值
            scores[h] = efficiency_score
        else:
            scores[h] = base_score
    return scores

# 2. 数据加载与合并（支持S1、S2、S3情景）
# 3. 数据加载与合并（支持S1、S2、S3情景）
def load_combined_data(county_file_path, town_file_path, community_file_path, city_hospital_file_path):
    """
    加载并合并四类候选点数据，读取三个情景的like字段
    核心新增：过滤所有like字段为空/缺失的医院
    """
    global df_combined
    
    try:
        all_dfs = []
        
        # 1. 加载县城医院数据
        print(f"正在加载县城医院数据: {county_file_path}")
        df_county = pd.read_csv(county_file_path)
        print(f"县城医院原始数据: {len(df_county)}行, {len(df_county.columns)}列")
        
        # 查找经纬度字段
        lon_field = None
        lat_field = None
        for col in df_county.columns:
            col_lower = col.lower()
            if col_lower == 'lon' or col_lower == 'longitude' or '经度' in col_lower:
                lon_field = col
            elif col_lower == 'lat' or col_lower == 'latitude' or '纬度' in col_lower:
                lat_field = col
        
        if not lon_field or not lat_field:
            for col in df_county.columns:
                col_lower = col.lower()
                if 'lon' in col_lower:
                    lon_field = col
                elif 'lat' in col_lower:
                    lat_field = col
        
        if not lon_field or not lat_field:
            raise ValueError(f"县城医院文件中未找到经纬度字段！现有字段: {list(df_county.columns)}")
        
        print(f"使用字段 - 名称: name, 紧急like(S1), 一般like(S2), 经度: {lon_field}, 纬度: {lat_field}")
        
        # 清理数据
        df_county_clean = df_county.copy()
        
        # 检查并处理S1（紧急like）字段
        s1_col = None
        for col in df_county.columns:
            col_lower = col.lower()
            if '紧急like' in col_lower or 'emergencylike' in col_lower or 's1' in col_lower:
                s1_col = col
                break
        
        if s1_col is None:
            print("警告：县城医院文件中未找到'紧急like'字段，将使用'一般like'作为S1")
            s1_col = '一般like'
        
        # 检查并处理S2（一般like）字段
        s2_col = None
        for col in df_county.columns:
            col_lower = col.lower()
            if '一般like' in col_lower or 'generallike' in col_lower or 's2' in col_lower:
                s2_col = col
                break
        
        if s2_col is None:
            print("警告：县城医院文件中未找到'一般like'字段，将使用默认值")
            df_county_clean['一般like'] = 0
        else:
            df_county_clean['一般like'] = pd.to_numeric(df_county_clean[s2_col], errors='coerce')
        
        # 重命名字段
        df_county_clean = df_county_clean.rename(columns={
            'name': '候选点名称',
            lon_field: 'WGS84_Longitude',
            lat_field: 'WGS84_Latitude',
            s1_col: 'S1_O点发生概率',
            s2_col: 'S2_O点发生概率'
        })
        
        df_county_clean['候选点类型'] = 'county'
        df_county_clean['S3_O点发生概率'] = 0  # 县城医院没有S3情景
        
        # ========== 核心新增：过滤县城医院S1/S2 like为空的记录 ==========
        # 先转换为数值类型，空值/非数值会变成NaN
        df_county_clean['S1_O点发生概率'] = pd.to_numeric(df_county_clean['S1_O点发生概率'], errors='coerce')
        df_county_clean['S2_O点发生概率'] = pd.to_numeric(df_county_clean['S2_O点发生概率'], errors='coerce')
        
        # 过滤条件：S1和S2都不能为空（NaN），且不能为0（可选，根据你的需求调整）
        before_filter = len(df_county_clean)
        df_county_clean = df_county_clean[
            df_county_clean['S1_O点发生概率'].notna() & 
            df_county_clean['S2_O点发生概率'].notna()
            # 如果需要排除like=0的情况，添加下面两行：
            # & (df_county_clean['S1_O点发生概率'] > 0) & 
            # (df_county_clean['S2_O点发生概率'] > 0)
        ].reset_index(drop=True)
        after_filter = len(df_county_clean)
        print(f"县城医院过滤：删除{before_filter - after_filter}个S1/S2 like为空的记录，剩余{after_filter}个有效记录")
        
        all_dfs.append(df_county_clean)
        print(f"县城医院处理完成: {len(df_county_clean)}个候选点")
        
        # 2. 加载乡镇卫生院数据
        print(f"\n正在加载乡镇卫生院数据: {town_file_path}")
        df_town = pd.read_csv(town_file_path)
        print(f"乡镇卫生院原始数据: {len(df_town)}行, {len(df_town.columns)}列")
        
        # 查找经纬度字段
        lon_field = None
        lat_field = None
        for col in df_town.columns:
            col_lower = col.lower()
            if col_lower == 'lon' or col_lower == 'longitude' or '经度' in col_lower:
                lon_field = col
            elif col_lower == 'lat' or col_lower == 'latitude' or '纬度' in col_lower:
                lat_field = col
        
        if not lon_field or not lat_field:
            for col in df_town.columns:
                col_lower = col.lower()
                if 'lon' in col_lower:
                    lon_field = col
                elif 'lat' in col_lower:
                    lat_field = col
        
        if not lon_field or not lat_field:
            raise ValueError(f"乡镇卫生院文件中未找到经纬度字段！现有字段: {list(df_town.columns)}")
        
        print(f"使用字段 - 名称: name, 紧急like(S1), 一般like(S2), 经度: {lon_field}, 纬度: {lat_field}")
        
        # 清理数据
        df_town_clean = df_town.copy()
        
        # 检查并处理S1（紧急like）字段
        s1_col = None
        for col in df_town.columns:
            col_lower = col.lower()
            if '紧急like' in col_lower or 'emergencylike' in col_lower or 's1' in col_lower:
                s1_col = col
                break
        
        if s1_col is None:
            print("警告：乡镇卫生院文件中未找到'紧急like'字段，将使用'一般like'作为S1")
            s1_col = '一般like'
        
        # 检查并处理S2（一般like）字段
        s2_col = None
        for col in df_town.columns:
            col_lower = col.lower()
            if '一般like' in col_lower or 'generallike' in col_lower or 's2' in col_lower:
                s2_col = col
                break
        
        if s2_col is None:
            print("警告：乡镇卫生院文件中未找到'一般like'字段，将使用默认值")
            df_town_clean['一般like'] = 0
        else:
            df_town_clean['一般like'] = pd.to_numeric(df_town_clean[s2_col], errors='coerce')
        
        # 重命名字段
        df_town_clean = df_town_clean.rename(columns={
            'name': '候选点名称',
            lon_field: 'WGS84_Longitude',
            lat_field: 'WGS84_Latitude',
            s1_col: 'S1_O点发生概率',
            s2_col: 'S2_O点发生概率'
        })
        
        df_town_clean['候选点类型'] = 'town'
        df_town_clean['S3_O点发生概率'] = 0  # 乡镇卫生院没有S3情景
        
        # ========== 核心新增：过滤乡镇卫生院S1/S2 like为空的记录 ==========
        df_town_clean['S1_O点发生概率'] = pd.to_numeric(df_town_clean['S1_O点发生概率'], errors='coerce')
        df_town_clean['S2_O点发生概率'] = pd.to_numeric(df_town_clean['S2_O点发生概率'], errors='coerce')
        
        before_filter = len(df_town_clean)
        df_town_clean = df_town_clean[
            df_town_clean['S1_O点发生概率'].notna() & 
            df_town_clean['S2_O点发生概率'].notna()
            # & (df_town_clean['S1_O点发生概率'] > 0) & 
            # (df_town_clean['S2_O点发生概率'] > 0)
        ].reset_index(drop=True)
        after_filter = len(df_town_clean)
        print(f"乡镇卫生院过滤：删除{before_filter - after_filter}个S1/S2 like为空的记录，剩余{after_filter}个有效记录")
        
        all_dfs.append(df_town_clean)
        print(f"乡镇卫生院处理完成: {len(df_town_clean)}个候选点")
        
        # 3. 加载社区卫生服务中心数据
        print(f"\n正在加载社区卫生服务中心数据: {community_file_path}")
        df_community = pd.read_csv(community_file_path)
        print(f"社区卫生服务中心原始数据: {len(df_community)}行, {len(df_community.columns)}列")
        
        # 查找经纬度字段
        lon_field = None
        lat_field = None
        for col in df_community.columns:
            col_lower = col.lower()
            if col_lower == 'lon' or col_lower == 'longitude' or '经度' in col_lower:
                lon_field = col
            elif col_lower == 'lat' or col_lower == 'latitude' or '纬度' in col_lower:
                lat_field = col
        
        if not lon_field or not lat_field:
            for col in df_community.columns:
                col_lower = col.lower()
                if 'lon' in col_lower:
                    lon_field = col
                elif 'lat' in col_lower:
                    lat_field = col
        
        if not lon_field or not lat_field:
            raise ValueError(f"社区卫生服务中心文件中未找到经纬度字段！现有字段: {list(df_community.columns)}")
        
        print(f"使用字段 - 名称: name, 紧急like(S1), 一般like(S2), 经度: {lon_field}, 纬度: {lat_field}")
        
        # 清理数据
        df_community_clean = df_community.copy()
        
        # 检查并处理S1（紧急like）字段
        s1_col = None
        for col in df_community.columns:
            col_lower = col.lower()
            if '紧急like' in col_lower or 'emergencylike' in col_lower or 's1' in col_lower:
                s1_col = col
                break
        
        if s1_col is None:
            print("警告：社区卫生服务中心文件中未找到'紧急like'字段，将使用'一般like'作为S1")
            s1_col = '一般like'
        
        # 检查并处理S2（一般like）字段
        s2_col = None
        for col in df_community.columns:
            col_lower = col.lower()
            if '一般like' in col_lower or 'generallike' in col_lower or 's2' in col_lower:
                s2_col = col
                break
        
        if s2_col is None:
            print("警告：社区卫生服务中心文件中未找到'一般like'字段，将使用默认值")
            df_community_clean['一般like'] = 0
        else:
            df_community_clean['一般like'] = pd.to_numeric(df_community_clean[s2_col], errors='coerce')
        
        # 重命名字段
        df_community_clean = df_community_clean.rename(columns={
            'name': '候选点名称',
            lon_field: 'WGS84_Longitude',
            lat_field: 'WGS84_Latitude',
            s1_col: 'S1_O点发生概率',
            s2_col: 'S2_O点发生概率'
        })
        
        df_community_clean['候选点类型'] = 'community'
        df_community_clean['S3_O点发生概率'] = 0  # 社区卫生服务中心没有S3情景
        
        # ========== 核心新增：过滤社区卫生服务中心S1/S2 like为空的记录 ==========
        df_community_clean['S1_O点发生概率'] = pd.to_numeric(df_community_clean['S1_O点发生概率'], errors='coerce')
        df_community_clean['S2_O点发生概率'] = pd.to_numeric(df_community_clean['S2_O点发生概率'], errors='coerce')
        
        before_filter = len(df_community_clean)
        df_community_clean = df_community_clean[
            df_community_clean['S1_O点发生概率'].notna() & 
            df_community_clean['S2_O点发生概率'].notna()
            # & (df_community_clean['S1_O点发生概率'] > 0) & 
            # (df_community_clean['S2_O点发生概率'] > 0)
        ].reset_index(drop=True)
        after_filter = len(df_community_clean)
        print(f"社区卫生服务中心过滤：删除{before_filter - after_filter}个S1/S2 like为空的记录，剩余{after_filter}个有效记录")
        
        all_dfs.append(df_community_clean)
        print(f"社区卫生服务中心处理完成: {len(df_community_clean)}个候选点")
        
        # 4. 加载城市医院数据（S3情景）
        print(f"\n正在加载城市医院数据(S3情景): {city_hospital_file_path}")
        df_city = pd.read_csv(city_hospital_file_path)
        print(f"城市医院原始数据: {len(df_city)}行, {len(df_city.columns)}列")
        
        # 查找经纬度字段
        lon_field = None
        lat_field = None
        for col in df_city.columns:
            col_lower = col.lower()
            if col_lower == 'lon' or col_lower == 'longitude' or '经度' in col_lower:
                lon_field = col
            elif col_lower == 'lat' or col_lower == 'latitude' or '纬度' in col_lower:
                lat_field = col
        
        if not lon_field or not lat_field:
            for col in df_city.columns:
                col_lower = col.lower()
                if 'lon' in col_lower:
                    lon_field = col
                elif 'lat' in col_lower:
                    lat_field = col
        
        if not lon_field or not lat_field:
            raise ValueError(f"城市医院文件中未找到经纬度字段！现有字段: {list(df_city.columns)}")
        
        print(f"使用字段 - 名称: name, like(S3), 经度: {lon_field}, 纬度: {lat_field}")
        
        # 清理数据
        df_city_clean = df_city.copy()
        
        # 检查并处理like字段（S3情景）
        s3_col = None
        for col in df_city.columns:
            col_lower = col.lower()
            if 'like' in col_lower or 's3' in col_lower:
                s3_col = col
                break
        
        if s3_col is None:
            print("警告：城市医院文件中未找到'like'字段，将使用默认值")
            df_city_clean['like'] = 0
        else:
            df_city_clean['like'] = pd.to_numeric(df_city_clean[s3_col], errors='coerce')
        
        # 重命名字段
        df_city_clean = df_city_clean.rename(columns={
            'name': '候选点名称',
            lon_field: 'WGS84_Longitude',
            lat_field: 'WGS84_Latitude',
            s3_col: 'S3_O点发生概率'
        })
        
        df_city_clean['候选点类型'] = 'city'
        df_city_clean['S1_O点发生概率'] = 0  # 城市医院没有S1情景
        df_city_clean['S2_O点发生概率'] = 0  # 城市医院没有S2情景
        
        # ========== 核心新增：过滤城市医院S3 like为空的记录 ==========
        df_city_clean['S3_O点发生概率'] = pd.to_numeric(df_city_clean['S3_O点发生概率'], errors='coerce')
        
        before_filter = len(df_city_clean)
        df_city_clean = df_city_clean[
            df_city_clean['S3_O点发生概率'].notna()
            # & (df_city_clean['S3_O点发生概率'] > 0)  # 可选：排除like=0的情况
        ].reset_index(drop=True)
        after_filter = len(df_city_clean)
        print(f"城市医院过滤：删除{before_filter - after_filter}个S3 like为空的记录，剩余{after_filter}个有效记录")
        
        all_dfs.append(df_city_clean)
        print(f"城市医院处理完成: {len(df_city_clean)}个候选点")
        
        # 5. 合并四类数据
        df_combined = pd.concat(all_dfs, ignore_index=True)
        print(f"\n四类候选点数据合并完成，总候选点数量：{len(df_combined)}")
        
        # 统计各类候选点数量
        county_count = len(df_combined[df_combined['候选点类型'] == 'county'])
        town_count = len(df_combined[df_combined['候选点类型'] == 'town'])
        community_count = len(df_combined[df_combined['候选点类型'] == 'community'])
        city_count = len(df_combined[df_combined['候选点类型'] == 'city'])
        print(f"其中：县城医院{county_count}个，乡镇卫生院{town_count}个，社区卫生服务中心{community_count}个，城市医院{city_count}个")
        
        # 6. 处理缺失值（经纬度）
        if df_combined[['WGS84_Longitude', 'WGS84_Latitude']].isnull().any().any():
            drop_count = df_combined[['WGS84_Longitude', 'WGS84_Latitude']].isnull().any(axis=1).sum()
            df_combined = df_combined.dropna(subset=['WGS84_Longitude', 'WGS84_Latitude']).reset_index(drop=True)
            print(f"删除{drop_count}个经纬度缺失的候选点，剩余{len(df_combined)}个有效候选点")
            county_count = len(df_combined[df_combined['候选点类型'] == 'county'])
            town_count = len(df_combined[df_combined['候选点类型'] == 'town'])
            community_count = len(df_combined[df_combined['候选点类型'] == 'community'])
            city_count = len(df_combined[df_combined['候选点类型'] == 'city'])
            print(f"有效候选点分布：县城医院{county_count}个，乡镇卫生院{town_count}个，社区卫生服务中心{community_count}个，城市医院{city_count}个")
        
        # 确保概率是数值类型
        for col in ['S1_O点发生概率', 'S2_O点发生概率', 'S3_O点发生概率']:
            df_combined[col] = pd.to_numeric(df_combined[col], errors='coerce')
            # 检查是否有负数概率，如有则设为0
            negative_count = (df_combined[col] < 0).sum()
            if negative_count > 0:
                print(f"发现{negative_count}个负的{col}概率，已设为0")
                df_combined.loc[df_combined[col] < 0, col] = 0
        
        # ========== 最终兜底过滤：确保所有记录的核心like字段非空 ==========
        final_before = len(df_combined)
        # 按类型过滤：
        # - 非城市医院：S1/S2必须非空
        # - 城市医院：S3必须非空
        mask = (
            ((df_combined['候选点类型'] != 'city') & 
             df_combined['S1_O点发生概率'].notna() & 
             df_combined['S2_O点发生概率'].notna()) |
            ((df_combined['候选点类型'] == 'city') & 
             df_combined['S3_O点发生概率'].notna())
        )
        df_combined = df_combined[mask].reset_index(drop=True)
        final_after = len(df_combined)
        print(f"\n最终兜底过滤：删除{final_before - final_after}个like字段为空的无效记录，最终有效候选点总数：{final_after}")
        
        # 打印合并后数据统计信息
        print(f"\n合并后各情景O点发生概率统计：")
        for scenario in ['S1', 'S2', 'S3']:
            col = f'{scenario}_O点发生概率'
            print(f"  {scenario}情景：最小值={df_combined[col].min():.6f}, 最大值={df_combined[col].max():.6f}, 平均值={df_combined[col].mean():.6f}")
        
        # 7. 提取关键数组
        coords_combined = df_combined[['WGS84_Longitude', 'WGS84_Latitude']].values
        s1_probs = df_combined['S1_O点发生概率'].values
        s2_probs = df_combined['S2_O点发生概率'].values
        s3_probs = df_combined['S3_O点发生概率'].values
        
        return df_combined, coords_combined, s1_probs, s2_probs, s3_probs
    except Exception as e:
        print(f"数据加载与合并错误: {str(e)}")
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

def compute_combined_core_matrices(coords_combined, s1_probs, s2_probs, s3_probs):
    """基于合并后数据，计算距离矩阵、三个情景的O点概率关联矩阵和高斯权重矩阵"""
    global distance_matrix, s1_o_prob_matrix, s2_o_prob_matrix, s3_o_prob_matrix, gaussian_weight_matrix, coverage_weight_matrix
    n_combined = len(coords_combined)
    
    # 1. 距离矩阵
    print("正在计算距离矩阵...")
    distance_matrix = np.zeros((n_combined, n_combined))
    for i in range(n_combined):
        if i % 50 == 0:
            print(f"  计算进度: {i}/{n_combined}")
        lon1, lat1 = coords_combined[i]
        for j in range(i+1, n_combined):
            lon2, lat2 = coords_combined[j]
            dist = haversine_distance(lon1, lat1, lon2, lat2)
            distance_matrix[i, j] = dist
            distance_matrix[j, i] = dist
    print(f"合并后距离矩阵计算完成，维度: {distance_matrix.shape}")
    print(f"候选点间距离统计: 最小值={distance_matrix.min():.2f}km, 最大值={distance_matrix.max():.2f}km, 平均值={distance_matrix.mean():.2f}km")
    
    # 2. 三个情景的O点概率关联矩阵
    print("正在计算S1情景O点概率关联矩阵...")
    s1_o_prob_matrix = np.zeros((n_combined, n_combined))
    for i in range(n_combined):
        if i % 50 == 0:
            print(f"  计算进度: {i}/{n_combined}")
        for j in range(n_combined):
            if distance_matrix[i, j] <= COVER_RADIUS:
                s1_o_prob_matrix[i, j] = s1_probs[j]
    print(f"S1情景O点概率关联矩阵计算完成，维度: {s1_o_prob_matrix.shape}")
    
    print("正在计算S2情景O点概率关联矩阵...")
    s2_o_prob_matrix = np.zeros((n_combined, n_combined))
    for i in range(n_combined):
        if i % 50 == 0:
            print(f"  计算进度: {i}/{n_combined}")
        for j in range(n_combined):
            if distance_matrix[i, j] <= COVER_RADIUS:
                s2_o_prob_matrix[i, j] = s2_probs[j]
    print(f"S2情景O点概率关联矩阵计算完成，维度: {s2_o_prob_matrix.shape}")
    
    print("正在计算S3情景O点概率关联矩阵...")
    s3_o_prob_matrix = np.zeros((n_combined, n_combined))
    for i in range(n_combined):
        if i % 50 == 0:
            print(f"  计算进度: {i}/{n_combined}")
        for j in range(n_combined):
            if distance_matrix[i, j] <= COVER_RADIUS:
                s3_o_prob_matrix[i, j] = s3_probs[j]
    print(f"S3情景O点概率关联矩阵计算完成，维度: {s3_o_prob_matrix.shape}")
    
    # 3. 高斯距离衰减权重矩阵（三个情景使用相同的衰减函数）
    print("正在计算高斯距离衰减权重矩阵（三个情景通用）...")
    gaussian_weight_matrix = np.zeros((n_combined, n_combined))
    for i in range(n_combined):
        if i % 50 == 0:
            print(f"  计算进度: {i}/{n_combined}")
        for j in range(n_combined):
            if distance_matrix[i, j] <= COVER_RADIUS:
                gaussian_weight_matrix[i, j] = gaussian_decay_for_o_prob(distance_matrix[i, j])
            else:
                gaussian_weight_matrix[i, j] = 0
    print(f"高斯权重矩阵计算完成，维度: {gaussian_weight_matrix.shape}")
    print(f"高斯权重统计: 最小值={gaussian_weight_matrix[gaussian_weight_matrix>0].min():.4f}, 最大值={gaussian_weight_matrix.max():.4f}, 平均值={gaussian_weight_matrix[gaussian_weight_matrix>0].mean():.4f}")
    
    # 4. 覆盖范围高斯权重矩阵（三个情景使用相同的衰减函数）
    print("正在计算覆盖范围高斯权重矩阵（三个情景通用）...")
    coverage_weight_matrix = np.zeros((n_combined, n_combined))
    for i in range(n_combined):
        if i % 50 == 0:
            print(f"  计算进度: {i}/{n_combined}")
        for j in range(n_combined):
            if distance_matrix[i, j] <= COVER_RADIUS:
                coverage_weight_matrix[i, j] = gaussian_decay_for_coverage(distance_matrix[i, j])
            else:
                coverage_weight_matrix[i, j] = 0
    print(f"覆盖权重矩阵计算完成，维度: {coverage_weight_matrix.shape}")
    print(f"覆盖权重统计: 最小值={coverage_weight_matrix[coverage_weight_matrix>0].min():.4f}, 最大值={coverage_weight_matrix.max():.4f}, 平均值={coverage_weight_matrix[coverage_weight_matrix>0].mean():.4f}")
    
    # 绘制高斯衰减曲线对比图
    distances = np.linspace(0, COVER_RADIUS, 100)
    weights_o = [gaussian_decay_for_o_prob(d) for d in distances]
    weights_cov = [gaussian_decay_for_coverage(d) for d in distances]
    
    plt.figure(figsize=(10, 6))
    plt.plot(distances, weights_o, 'b-', linewidth=3, label=f'目标1: O概率视角 (σ={GAUSSIAN_SIGMA_O})')
    plt.plot(distances, weights_cov, 'r-', linewidth=3, label=f'目标2: 设施充足度 (σ={GAUSSIAN_SIGMA_COVERAGE})')
    plt.xlabel('距离 (km)', fontsize=12)
    plt.ylabel('高斯衰减权重', fontsize=12)
    plt.title('三个情景通用的高斯衰减曲线（0-40km）', fontsize=14)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(fontsize=12)
    plt.tight_layout()
    curve_path = os.path.join(output_dir, 'gaussian_decay_curves_comparison.png')
    plt.savefig(curve_path, dpi=300, bbox_inches='tight')
    print(f"高斯衰减曲线对比图已保存至: {curve_path}")
    plt.show()
    
    # 统计不同类型机库的最大覆盖能力（使用S1情景作为代表）
    county_indices = df_combined[df_combined['候选点类型']=='county'].index
    town_indices = df_combined[df_combined['候选点类型']=='town'].index
    community_indices = df_combined[df_combined['候选点类型']=='community'].index
    
    max_county_coverage = np.max(np.sum(s1_o_prob_matrix[county_indices], axis=1)) if len(county_indices) > 0 else 0
    max_town_coverage = np.max(np.sum(s1_o_prob_matrix[town_indices], axis=1)) if len(town_indices) > 0 else 0
    max_community_coverage = np.max(np.sum(s1_o_prob_matrix[community_indices], axis=1)) if len(community_indices) > 0 else 0
    
    print(f"单机库最大覆盖O概率总和（S1情景）：县城医院={max_county_coverage:.6f}, 乡镇卫生院={max_town_coverage:.6f}, 社区卫生服务中心={max_community_coverage:.6f}")
    
    return distance_matrix, s1_o_prob_matrix, s2_o_prob_matrix, s3_o_prob_matrix, gaussian_weight_matrix, coverage_weight_matrix

# 4. 生成初始可行解
# 4. 生成初始可行解
def generate_combined_feasible_solution(n_combined):
    """生成初始可行解，考虑飞机数量，优先选择城市医院→县城医院→社区卫生中心→乡镇卫生院"""
    if df_combined is None or distance_matrix is None:
        print("错误：全局变量未初始化，无法生成初始解")
        return [0] * n_combined
    
    solution = [0] * n_combined  # 0=非机库，1-N=机库中的飞机数
    heliport_indices = []
    
    # 随机选择一定数量的机库
    target_heliport_count = random.randint(20, 50)
    
    # ===== 核心修改：按优先级排序候选点 =====
    # 为每个候选点计算概率加权优先级得分
    candidate_scores = []
    for idx in range(n_combined):
        cand_type = df_combined.iloc[idx]['候选点类型']
        
        # 按规则计算加权概率得分
        if cand_type == 'city':
            # 城市医院：S3概率×0.35
            prob_score = s3_o_prob_matrix[idx, idx] * SCENARIO_WEIGHTS['S3']
        else:
            # 其他医院：S1×0.5 + S2×0.15
            prob_score = (s1_o_prob_matrix[idx, idx] * SCENARIO_WEIGHTS['S1']) + (s2_o_prob_matrix[idx, idx] * SCENARIO_WEIGHTS['S2'])
        
        # 仅用概率加权得分作为排序依据
        total_score = prob_score
        candidate_scores.append((idx, total_score, cand_type))
    
    # 按概率加权得分降序排序
    candidate_scores.sort(key=lambda x: x[1], reverse=True)
    sorted_candidate_indices = [idx for idx, _, _ in candidate_scores]
    
    # ===== 按优先级选择机库位置 =====
    for idx in sorted_candidate_indices:
        if len(heliport_indices) >= target_heliport_count:
            break
            
        # 检查与已有机库的间距
        if all(distance_matrix[idx, h] >= MIN_HELIPORT_DISTANCE for h in heliport_indices):
            # 根据医院类型分配飞机数
            heliport_type = df_combined.iloc[idx]['候选点类型']
            min_aircraft, max_aircraft = AIRCRAFT_LIMITS[heliport_type]
            solution[idx] = random.randint(min_aircraft, max_aircraft)
            heliport_indices.append(idx)
    
    print(f"随机选择了{len(heliport_indices)}个机库作为初始解（优先城市/县城/社区/乡镇）")
    
    # 统计初始解的类型分布（验证优先级）
    heliport_types = [df_combined.iloc[idx]['候选点类型'] for idx in heliport_indices]
    print(f"初始解机库类型分布：城市医院{heliport_types.count('city')}个，县城医院{heliport_types.count('county')}个，社区{heliport_types.count('community')}个，乡镇{heliport_types.count('town')}个")
    
    # 使用修复函数确保满足全覆盖约束
    solution = repair_individual(solution)
    
    # 重新统计修复后的机库信息
    heliport_info = [(i, aircraft) for i, aircraft in enumerate(solution) if aircraft > 0]
    heliport_indices = [i for i, _ in heliport_info]
    total_aircraft = sum(aircraft for _, aircraft in heliport_info)
    
    # 统计初始解中机库的类型分布
    heliport_types = [df_combined.iloc[idx]['候选点类型'] for idx in heliport_indices]
    county_heliport_count = heliport_types.count('county')
    town_heliport_count = heliport_types.count('town')
    community_heliport_count = heliport_types.count('community')
    city_heliport_count = heliport_types.count('city')
    
    # 检查未覆盖候选点数量
    uncovered = []
    for cand_idx in range(n_combined):
        if not any(distance_matrix[cand_idx, h] <= COVER_RADIUS for h in heliport_indices):
            uncovered.append(cand_idx)
    
    print(f"初始可行解生成完成：")
    print(f"  总机库数量: {len(heliport_indices)}（县城医院{county_heliport_count}个，乡镇卫生院{town_heliport_count}个，社区卫生服务中心{community_heliport_count}个，城市医院{city_heliport_count}个）")
    print(f"  总飞机数: {total_aircraft}")
    print(f"  未覆盖候选点数量: {len(uncovered)}")
    
    return solution

# 评估函数（使用原始值）
def evaluate_original(individual):
    # 获取机库信息（飞机数>0的点）
    heliport_info = [(i, aircraft) for i, aircraft in enumerate(individual) if aircraft > 0]
    heliport_indices = [i for i, _ in heliport_info]
    n_heliports = len(heliport_indices)
    n_total_candidates = len(individual)
    
    # 无任何机库 - 返回惩罚值（强制长度3）
    if n_heliports == 0:
        return (-1000.0, -1000.0, 1000.0)  # 固定3个值
    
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
    
    # 如果存在严重违规，返回惩罚值（强制长度3）
    if total_violations > 10:
        return (-1000.0, -1000.0, 1000.0)  # 固定3个值
    
    # 计算综合目标值（原始值）
    try:
        obj1, obj2, obj3 = calculate_comprehensive_objectives(individual)
        # 确保返回值是数字，避免None/NaN
        obj1 = float(obj1) if not np.isnan(obj1) else 0.0
        obj2 = float(obj2) if not np.isnan(obj2) else 0.0
        obj3 = float(obj3) if not np.isnan(obj3) else 0.0
    except Exception as e:
        print(f"计算目标值出错: {e}，返回惩罚值")
        return (-1000.0, -1000.0, 1000.0)  # 异常时兜底
    
    # 微小扰动
    obj1 += random.uniform(0, 0.0001)
    obj2 += random.uniform(0, 0.0001)
    obj3 += random.uniform(0, 0.0001)
    
    # 最终校验：确保返回3个值
    return (obj1, obj2, obj3)

# 5. 定义NSGA-II算法（三目标优化，考虑飞机数量）
def setup_combined_evolutionary_algorithm(n_combined):
    # DEAP Creator重复定义处理
    try:
        del creator.FitnessMulti
        del creator.Individual
    except AttributeError:
        pass  # 如果不存在，则忽略
    
    # 三目标优化方向：(目标1最大化, 目标2最大化, 目标3最小化)
    # 注意：目标2是设施充足度，需要最大化
    creator.create("FitnessMulti", base.Fitness, weights=(1.0, 1.0, -1.0))  # 权重1:1:1
    creator.create("Individual", list, fitness=creator.FitnessMulti)
    
    toolbox = base.Toolbox()
    
    # 整数编码：每个基因代表1个合并后候选点的飞机数
    max_aircraft_all = max(max_aircraft for _, max_aircraft in AIRCRAFT_LIMITS.values())
    toolbox.register("attr_int", random.randint, 0, max_aircraft_all)
    toolbox.register("individual", tools.initRepeat, creator.Individual, 
                    toolbox.attr_int, n=n_combined)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    
    toolbox.register("evaluate", evaluate_original)
    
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
        return (repair_individual(individual),)
    
    def mate_with_repair(ind1, ind2):
        tools.cxTwoPoint(ind1, ind2)
        ind1 = repair_individual(ind1)
        ind2 = repair_individual(ind2)
        return ind1, ind2
    
    toolbox.register("mate", mate_with_repair)
    toolbox.register("mutate", mutate_with_repair, indpb=0.05)
    toolbox.register("select", tools.selNSGA2)
    
    return toolbox

# 6. 运行NSGA-II算法
def run_combined_nsga2(toolbox, n_population, n_generations, n_combined):
    """
    运行综合情景的NSGA-II算法（修复版）
    :param toolbox: DEAP工具箱
    :param n_population: 种群大小
    :param n_generations: 迭代次数
    :param n_combined: 合并后候选点总数
    :return: 最终种群、日志、帕累托前沿、所有代前沿、帕累托解数量
    """
    # 初始化种群：70%贪心可行解 + 30%随机可行解
    pop = toolbox.population(n=n_population)
    n_feasible = min(30, n_population // 2)
    
    print(f"生成初始可行解（{n_feasible}个）...")
    for i in range(n_feasible):
        if random.random() < 0.7:
            feasible_sol = generate_combined_feasible_solution(n_combined)
        else:
            # 补充修改：随机解也优先填充高优先级点位
            max_aircraft_all = max(max_aircraft for _, max_aircraft in AIRCRAFT_LIMITS.values())
            random_sol = [0] * n_combined
            
            # 先获取高优先级点位（城市/县城）
            high_priority_indices = [
                idx for idx in range(n_combined) 
                if df_combined.iloc[idx]['候选点类型'] in ['city', 'county']
            ]
            # 再获取中优先级点位（社区）
            mid_priority_indices = [
                idx for idx in range(n_combined) 
                if df_combined.iloc[idx]['候选点类型'] == 'community'
            ]
            # 最后获取低优先级点位（乡镇）
            low_priority_indices = [
                idx for idx in range(n_combined) 
                if df_combined.iloc[idx]['候选点类型'] == 'town'
            ]
            
            # 优先在高优先级点位随机生成机库
            random.shuffle(high_priority_indices)
            random.shuffle(mid_priority_indices)
            random.shuffle(low_priority_indices)
            
            # 混合优先级点位，保证高优先级占比更高
            mixed_indices = (
                high_priority_indices[:int(n_combined*0.4)] + 
                mid_priority_indices[:int(n_combined*0.3)] + 
                low_priority_indices[:int(n_combined*0.2)]
            )
            random.shuffle(mixed_indices)
            
            # 为混合点位分配飞机数
            for idx in mixed_indices[:random.randint(20, 50)]:
                heliport_type = df_combined.iloc[idx]['候选点类型']
                min_aircraft, max_aircraft = AIRCRAFT_LIMITS[heliport_type]
                random_sol[idx] = random.randint(min_aircraft, max_aircraft)
            
            feasible_sol = repair_individual(random_sol)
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
    print(f"\n开始综合情景NSGA-II优化（考虑飞机数量）:")
    print(f"种群大小={n_population}, 迭代次数={n_generations}, 总候选点数量={n_combined}")
    print(f"约束条件：机库间距≥{MIN_HELIPORT_DISTANCE}km, 覆盖半径≤{COVER_RADIUS}km")
    print(f"飞机数量限制：")
    for heliport_type, (min_ac, max_ac) in AIRCRAFT_LIMITS.items():
        if heliport_type == 'county':
            type_name = "县城医院"
        elif heliport_type == 'town':
            type_name = "乡镇卫生院"
        elif heliport_type == 'community':
            type_name = "社区卫生服务中心"
        else:
            type_name = "城市医院"
        print(f"  {type_name}: {min_ac}-{max_ac}架飞机")
    print(f"建设成本函数：y = a*sqrt(z)+b，z为飞机数，边际成本递减")
    print(f"当飞机数=1时，成本=1；飞机数=5时，成本≈{heliport_cost(5):.4f}")
    print(f"综合情景权重：S1:S2:S3 = 10:3:7 = 0.5:0.15:0.35")
    print(f"目标1：飞机视角O概率均值（最大化）- 三个情景加权平均，使用σ={GAUSSIAN_SIGMA_O}的高斯衰减")
    print(f"目标2：设施充足度（最大化）- 三个情景加权平均，使用σ={GAUSSIAN_SIGMA_COVERAGE}的高斯衰减")
    print(f"目标3：总建设成本（最小化）- 权重1:1:1")
    print(f"所有目标使用原始值，未进行归一化处理")
    print(f"使用单线程运行")
    
    # 迭代进化（正式优化阶段）- 仅保留一个循环
    for gen in range(n_generations):
        # 1. 选择 - 确保所有个体都有有效的适应度值
        valid_pop = [
            ind for ind in pop 
            if hasattr(ind.fitness, 'values') and 
            isinstance(ind.fitness.values, tuple) and 
            len(ind.fitness.values) == 3 and 
            all(np.isfinite(v) for v in ind.fitness.values)
        ]
        
        # 补充有效个体（避免种群为空）
        if len(valid_pop) < n_population // 2:
            print(f"第{gen}代：有效个体不足，补充新个体")
            need_add = n_population - len(valid_pop)
            for i in range(need_add):
                if random.random() < 0.7:
                    feasible_sol = generate_combined_feasible_solution(n_combined)
                else:
                    # 随机解：优先高优先级点位
                    max_aircraft_all = max(max_aircraft for _, max_aircraft in AIRCRAFT_LIMITS.values())
                    random_sol = [0] * n_combined
                    
                    high_priority_indices = [
                        idx for idx in range(n_combined) 
                        if df_combined.iloc[idx]['候选点类型'] in ['city', 'county']
                    ]
                    mid_priority_indices = [
                        idx for idx in range(n_combined) 
                        if df_combined.iloc[idx]['候选点类型'] == 'community'
                    ]
                    low_priority_indices = [
                        idx for idx in range(n_combined) 
                        if df_combined.iloc[idx]['候选点类型'] == 'town'
                    ]
                    
                    mixed_indices = (
                        high_priority_indices[:int(n_combined*0.4)] + 
                        mid_priority_indices[:int(n_combined*0.3)] + 
                        low_priority_indices[:int(n_combined*0.2)]
                    )
                    random.shuffle(mixed_indices)
                    
                    for idx in mixed_indices[:random.randint(20, 50)]:
                        heliport_type = df_combined.iloc[idx]['候选点类型']
                        min_aircraft, max_aircraft = AIRCRAFT_LIMITS[heliport_type]
                        random_sol[idx] = random.randint(min_aircraft, max_aircraft)
                    
                    feasible_sol = repair_individual(random_sol)
                
                # 创建新个体并计算适应度
                new_ind = creator.Individual(feasible_sol)
                try:
                    fit = toolbox.evaluate(new_ind)
                    # 校验适应度长度和有效性
                    if not isinstance(fit, tuple) or len(fit) != 3 or any(not np.isfinite(v) for v in fit):
                        fit = (-1000.0, -1000.0, 1000.0)
                    new_ind.fitness.values = fit
                    valid_pop.append(new_ind)
                except Exception as e:
                    print(f"生成新个体出错: {e}，跳过")
                    continue
        
        # 选择和克隆（仅用有效个体）
        offspring = toolbox.select(valid_pop, min(len(valid_pop), n_population))
        offspring = list(map(toolbox.clone, offspring))
        
        # 2. 交叉（带修复，清空fitness）
        invalid_after_cross = []
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < 0.8:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values
                invalid_after_cross.extend([child1, child2])
        
        # 3. 变异（带修复，清空fitness）
        invalid_after_mut = []
        for mutant in offspring:
            if random.random() < 0.30:
                toolbox.mutate(mutant)
                del mutant.fitness.values
                invalid_after_mut.append(mutant)
        
        # 4. 合并无效个体并去重（修复：不用set，改用id去重）
        invalid_ind = []
        seen_ids = set()  # 用set存已出现的对象id（id是整数，可哈希）
        for ind in invalid_after_cross + invalid_after_mut:
            ind_id = id(ind)
            if ind_id not in seen_ids:
                seen_ids.add(ind_id)
                invalid_ind.append(ind)
        
        # 重新计算所有无效个体的适应度
        for ind in invalid_ind:
            try:
                fit = toolbox.evaluate(ind)
                # 兜底：确保适应度有效
                if not isinstance(fit, tuple) or len(fit) != 3 or any(not np.isfinite(v) for v in fit):
                    fit = (-1000.0, -1000.0, 1000.0)
                ind.fitness.values = fit
            except Exception as e:
                print(f"评估个体出错: {e}，设为惩罚值")
                ind.fitness.values = (-1000.0, -1000.0, 1000.0)
        
        # 5. 精英保留（仅保留有效个体）
        current_feasible = [
            ind for ind in pop 
            if hasattr(ind.fitness, 'values') and 
            len(ind.fitness.values) == 3 and 
            ind.fitness.values[0] > -500
        ]
        
        if current_feasible:
            n_keep = max(1, int(len(current_feasible) * 0.2))
            best_feasible = tools.selBest(current_feasible, n_keep)
            # 过滤后代中的有效个体
            valid_offspring = [
                ind for ind in offspring 
                if hasattr(ind.fitness, 'values') and 
                len(ind.fitness.values) == 3
            ]
            # 确保数量足够再合并精英
            if len(valid_offspring) >= len(offspring) - n_keep:
                offspring = tools.selBest(valid_offspring, len(valid_offspring) - n_keep) + best_feasible
        
        # 6. 更新种群（最终过滤）
        pop = [
            ind for ind in offspring 
            if hasattr(ind.fitness, 'values') and 
            len(ind.fitness.values) == 3
        ]
        
        # 确保种群数量不低于最小值
        while len(pop) < n_population // 2:
            # 补充随机有效个体
            feasible_sol = generate_combined_feasible_solution(n_combined)
            new_ind = creator.Individual(feasible_sol)
            fit = toolbox.evaluate(new_ind)
            if not isinstance(fit, tuple) or len(fit) != 3:
                fit = (-1000.0, -1000.0, 1000.0)
            new_ind.fitness.values = fit
            pop.append(new_ind)
        
        # 7. 记录帕累托前沿
        valid_pop_for_front = [
            ind for ind in pop 
            if hasattr(ind.fitness, 'values') and 
            len(ind.fitness.values) == 3 and 
            ind.fitness.values[0] > -500
        ]
        
        if len(valid_pop_for_front) > 0:
            current_front = tools.sortNondominated(valid_pop_for_front, len(valid_pop_for_front), first_front_only=True)[0]
            feasible_front = [ind for ind in current_front if ind.fitness.values[0] > -500]
            all_fronts.append((gen, feasible_front))
            pareto_counts.append(len(feasible_front))
        else:
            all_fronts.append((gen, []))
            pareto_counts.append(0)
        
        # 8. 打印日志
        valid_pop_for_stats = [
            ind for ind in pop 
            if hasattr(ind.fitness, 'values') and 
            len(ind.fitness.values) == 3
        ]
        
        if len(valid_pop_for_stats) > 0:
            record = stats.compile(valid_pop_for_stats)
            logbook.record(gen=gen, nevals=len(invalid_ind), **record)
            
            # 统计当前种群中最优解的机库类型和飞机总数
            best_ind = tools.selBest(valid_pop_for_stats, 1)[0]
            heliport_info = [(i, aircraft) for i, aircraft in enumerate(best_ind) if aircraft > 0]
            heliport_indices = [i for i, _ in heliport_info]
            total_aircraft = sum(aircraft for _, aircraft in heliport_info)
            heliport_types = [df_combined.iloc[i]['候选点类型'] for i in heliport_indices]
            best_county = heliport_types.count('county')
            best_town = heliport_types.count('town')
            best_community = heliport_types.count('community')
            best_city = heliport_types.count('city')
            
            print(f"第{gen:3d}代 | 目标1(原始综合O概率)={record['avg'][0]:8.6f} | 目标2(原始综合设施充足度)={record['avg'][1]:6.4f} | 目标3(原始总成本)={record['avg'][2]:6.4f} | 帕累托解数={pareto_counts[-1]} | 最优解：机库{len(heliport_indices)}个，飞机{total_aircraft}架")
        else:
            logbook.record(gen=gen, nevals=len(invalid_ind), avg=(0,0,0), std=(0,0,0), min=(0,0,0), max=(0,0,0))
            print(f"第{gen:3d}代 | 无有效个体 | 帕累托解数=0")
    
    # 提取最终可行帕累托前沿
    valid_final_pop = [
        ind for ind in pop 
        if hasattr(ind.fitness, 'values') and 
        len(ind.fitness.values) == 3 and 
        ind.fitness.values[0] > -500
    ]
    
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
        heliport_types = [df_combined.iloc[i]['候选点类型'] for i in heliport_indices]
        county_count = heliport_types.count('county')
        town_count = heliport_types.count('town')
        community_count = heliport_types.count('community')
        city_count = heliport_types.count('city')
        
        # 计算综合目标值
        fits = sol.fitness.values
        
        print(f"  典型解{idx}：机库{len(heliport_indices)}个，飞机{total_aircraft}架（县城{county_count}个，乡镇{town_count}个，社区{community_count}个，城市{city_count}个），目标1={fits[0]:.6f}，目标2={fits[1]:.6f}")
    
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
        ax1.set_xlabel('原始目标1：综合O概率均值（最大化）', fontsize=12, labelpad=10)
        ax1.set_ylabel('原始目标2：综合设施充足度（最大化）', fontsize=12, labelpad=10)
        ax1.set_zlabel('原始目标3：总建设成本（最小化）', fontsize=12, labelpad=10)
        ax1.set_title('考虑飞机数量的最终帕累托前沿（原始值）', fontsize=14, pad=15)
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
    ax2.set_xlabel('原始目标1：综合O概率均值（最大化）', fontsize=12)
    ax2.set_ylabel('原始目标2：综合设施充足度（最大化）', fontsize=12)
    ax2.set_title('综合O概率 vs 综合设施充足度（原始值，进化趋势）', fontsize=14)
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
    ax3.set_xlabel('原始目标1：综合O概率均值（最大化）', fontsize=12)
    ax3.set_ylabel('原始目标3：总建设成本（最小化）', fontsize=12)
    ax3.set_title('综合O概率 vs 总建设成本（原始值，进化趋势）', fontsize=14)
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
    ax4.set_xlabel('原始目标2：综合设施充足度（最大化）', fontsize=12)
    ax4.set_ylabel('原始目标3：总建设成本（最小化）', fontsize=12)
    ax4.set_title('综合设施充足度 vs 总建设成本（原始值，进化趋势）', fontsize=14)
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
    
    # 子图6：情景权重图示
    ax6 = fig1.add_subplot(236)
    scenarios = list(SCENARIO_WEIGHTS.keys())
    weights = list(SCENARIO_WEIGHTS.values())
    bars = ax6.bar(scenarios, weights, color=['red', 'green', 'blue'])
    ax6.set_xlabel('情景', fontsize=12)
    ax6.set_ylabel('权重', fontsize=12)
    ax6.set_title(f'综合情景权重分配 (S1:S2:S3=10:3:7)', fontsize=14)
    ax6.grid(True, alpha=0.3, linestyle='--', axis='y')
    for bar, weight in zip(bars, weights):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{weight:.2f}', ha='center', va='bottom', fontsize=10)
    
    # 保存综合结果图
    plt.tight_layout()
    output_path1 = os.path.join(output_dir, 'combined_comprehensive_results_original.png')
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
    
    ax7.set_xlabel('原始目标1：综合O概率均值（最大化）', fontsize=12, labelpad=10)
    ax7.set_ylabel('原始目标2：综合设施充足度（最大化）', fontsize=12, labelpad=10)
    ax7.set_zlabel('原始目标3：总建设成本（最小化）', fontsize=12, labelpad=10)
    ax7.set_title('考虑飞机数量的帕累托前沿3D进化趋势（原始值）', fontsize=16, pad=20)
    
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
    output_path2 = os.path.join(output_dir, 'combined_3d_evolution_original.png')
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
        ax8.plot(filtered_gen, [a[0] for a in filtered_avg], 'b-', linewidth=2.5, label='原始目标1：综合O概率均值（最大化）', marker='o', markersize=4)
        ax8.set_xlabel('迭代代数', fontsize=12)
        ax8.set_ylabel('综合O概率均值', fontsize=12, color='b')
        ax8.tick_params(axis='y', labelcolor='b')
        ax8.set_title('原始目标1：综合O概率均值进化曲线（过滤第0代）', fontsize=14)
        ax8.grid(True, alpha=0.3, linestyle='--')
        ax8.legend(fontsize=11)
        
        # 子图2：目标2进化曲线
        ax9.plot(filtered_gen, [a[1] for a in filtered_avg], 'g-', linewidth=2.5, label='原始目标2：综合设施充足度（最大化）', marker='s', markersize=4)
        ax9.set_xlabel('迭代代数', fontsize=12)
        ax9.set_ylabel('综合设施充足度', fontsize=12, color='g')
        ax9.tick_params(axis='y', labelcolor='g')
        ax9.set_title('原始目标2：综合设施充足度进化曲线（过滤第0代）', fontsize=14)
        ax9.grid(True, alpha=0.3, linestyle='--')
        ax9.legend(fontsize=11)
        
        # 子图3：目标3进化曲线
        ax10.plot(filtered_gen, [a[2] for a in filtered_avg], 'r-', linewidth=2.5, label='原始目标3：总建设成本（最小化）', marker='^', markersize=4)
        ax10.set_xlabel('迭代代数', fontsize=12)
        ax10.set_ylabel('总建设成本', fontsize=12, color='r')
        ax10.tick_params(axis='y', labelcolor='r')
        ax10.set_title('原始目标3：总建设成本进化曲线（过滤第0代）', fontsize=14)
        ax10.grid(True, alpha=0.3, linestyle='--')
        ax10.legend(fontsize=11)
    
    plt.tight_layout()
    output_path3 = os.path.join(output_dir, 'combined_objectives_evolution_original.png')
    plt.savefig(output_path3, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"目标进化曲线图已保存至: {output_path3}")
    plt.show()
    
    return fig1, fig2, fig3

# 9. 保存结果
def save_combined_results(pareto_front, typical_solutions):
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
        
        # 统计机库类型分布
        heliport_types = [df_combined.iloc[i]['候选点类型'] for i in heliport_indices]
        county_heliport_count = heliport_types.count('county')
        town_heliport_count = heliport_types.count('town')
        community_heliport_count = heliport_types.count('community')
        city_heliport_count = heliport_types.count('city')
        
        # 计算详细指标
        raw_obj1, raw_obj2, raw_obj3 = calculate_comprehensive_objectives(ind)
        
        all_results.append({
            '解编号': sol_idx,
            '目标1_原始综合O概率均值': round(fits[0], 6),
            '目标2_原始综合设施充足度': round(fits[1], 6),
            '目标3_原始总建设成本': round(fits[2], 4),
            '机库总数': len(heliport_indices),
            '飞机总数': total_aircraft,
            '实际总建设成本': round(total_cost, 4),
            '机库类型分布_县城': county_heliport_count,
            '机库类型分布_乡镇': town_heliport_count,
            '机库类型分布_社区': community_heliport_count,
            '机库类型分布_城市': city_heliport_count,
            '未覆盖候选点数': coverage_violation,
            '机库间距违规数': distance_violation,
            '机库索引列表': ','.join(map(str, heliport_indices)),
            '机库飞机数列表': ','.join(map(str, [aircraft for _, aircraft in heliport_info])),
            '机库名称列表': ','.join([df_combined.iloc[j]['候选点名称'] for j in heliport_indices]),
            '机库类型列表': ','.join(heliport_types)
        })
    
    # 保存汇总CSV
    all_result_df = pd.DataFrame(all_results)
    all_result_path = os.path.join(output_dir, 'combined_all_pareto_solutions_original.csv')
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
        
        # 机库类型分布
        heliport_types = [df_combined.iloc[i]['候选点类型'] for i in heliport_indices]
        county_heliport_count = heliport_types.count('county')
        town_heliport_count = heliport_types.count('town')
        community_heliport_count = heliport_types.count('community')
        city_heliport_count = heliport_types.count('city')
        
        # 违规统计
        distance_violation = sum(
            1 for i in range(len(heliport_indices)) for j in range(i+1, len(heliport_indices))
            if distance_matrix[heliport_indices[i], heliport_indices[j]] < MIN_HELIPORT_DISTANCE
        )
        
        # 计算原始目标值
        raw_obj1, raw_obj2, raw_obj3 = calculate_comprehensive_objectives(ind)
        
        # 构建基础信息字典
        current_entry = {
            '典型解编号': typ_idx,
            '目标1_原始综合O概率均值': round(fits[0], 6),
            '目标2_原始综合设施充足度': round(fits[1], 6),
            '目标3_原始总建设成本': round(fits[2], 4),
            '机库总数': len(heliport_indices),
            '飞机总数': total_aircraft,
            '实际总建设成本': round(total_cost, 4),
            '机库类型分布_县城': county_heliport_count,
            '机库类型分布_乡镇': town_heliport_count,
            '机库类型分布_社区': community_heliport_count,
            '机库类型分布_城市': city_heliport_count,
            '机库间距违规数': distance_violation
        }
        typical_results.append(current_entry)
        
        # 每个机库的详细信息
        heliport_details = []
        for h, aircraft_count in heliport_info:
            # 该机库覆盖的候选点
            covered_candidates = []
            covered_county = 0
            covered_town = 0
            covered_community = 0
            covered_city = 0
            
            for cand_idx in range(n_combined):
                if distance_matrix[h, cand_idx] <= COVER_RADIUS:
                    cand_type = df_combined.iloc[cand_idx]['候选点类型']
                    if cand_type == 'county':
                        covered_county += 1
                    elif cand_type == 'town':
                        covered_town += 1
                    elif cand_type == 'community':
                        covered_community += 1
                    elif cand_type == 'city':
                        covered_city += 1
                    
                    # 获取三个情景的概率
                    s1_prob = s1_o_prob_matrix[h, cand_idx]
                    s2_prob = s2_o_prob_matrix[h, cand_idx]
                    s3_prob = s3_o_prob_matrix[h, cand_idx]
                    weight = gaussian_weight_matrix[h, cand_idx]
                    
                    covered_candidates.append({
                        '候选点索引': cand_idx,
                        '候选点名称': df_combined.iloc[cand_idx]['候选点名称'],
                        '候选点类型': cand_type,
                        '距离机库_km': round(distance_matrix[h, cand_idx], 2),
                        '高斯衰减权重': round(weight, 4),
                        'S1_O点概率': round(s1_prob, 6),
                        'S2_O点概率': round(s2_prob, 6),
                        'S3_O点概率': round(s3_prob, 6)
                    })
            
            # 按S1概率降序排序
            covered_candidates.sort(key=lambda x: x['S1_O点概率'], reverse=True)
            top10_covered = '; '.join([f"{c['候选点名称']}({c['候选点类型']}, S1:{c['S1_O点概率']:.4f})" for c in covered_candidates[:10]])
            if len(covered_candidates) > 10:
                top10_covered += f"; ...（共{len(covered_candidates)}个，县城{covered_county}个，乡镇{covered_town}个，社区{covered_community}个，城市{covered_city}个）"
            
            # 机库详情
            heliport_details.append({
                '典型解编号': typ_idx,
                '机库索引': h,
                '机库名称': df_combined.iloc[h]['候选点名称'],
                '机库类型': df_combined.iloc[h]['候选点类型'],
                '飞机数量': aircraft_count,
                '机库建设成本': round(heliport_cost(aircraft_count), 4),
                '经度_WGS84': round(df_combined.iloc[h]['WGS84_Longitude'], 6),
                '纬度_WGS84': round(df_combined.iloc[h]['WGS84_Latitude'], 6),
                'S1_O点概率': round(df_combined.iloc[h]['S1_O点发生概率'], 6),
                'S2_O点概率': round(df_combined.iloc[h]['S2_O点发生概率'], 6),
                'S3_O点概率': round(df_combined.iloc[h]['S3_O点发生概率'], 6),
                '覆盖候选点总数': len(covered_candidates),
                '覆盖县城医院数': covered_county,
                '覆盖乡镇卫生院数': covered_town,
                '覆盖社区卫生服务中心数': covered_community,
                '覆盖城市医院数': covered_city,
                'Top10覆盖候选点': top10_covered,
                '平均覆盖距离_km': round(np.mean([c['距离机库_km'] for c in covered_candidates]), 2) if covered_candidates else 0.0,
                '平均高斯权重': round(np.mean([c['高斯衰减权重'] for c in covered_candidates]), 4) if covered_candidates else 0.0
            })
        
        # 保存单个典型解详情
        detail_path = os.path.join(output_dir, f'combined_typical_solution_{typ_idx}_details_original.csv')
        pd.DataFrame(heliport_details).to_csv(detail_path, index=False, encoding='utf-8-sig')
        print(f"典型解{typ_idx}机库详情已保存至: {detail_path}")
    
    # 保存典型解汇总
    typical_summary_df = pd.DataFrame(typical_results)
    typical_summary_path = os.path.join(output_dir, 'combined_typical_solutions_summary_original.csv')
    typical_summary_df.to_csv(typical_summary_path, index=False, encoding='utf-8-sig')
    print(f"典型解汇总已保存至: {typical_summary_path}")
    
    # 3. 保存目标值统计信息
    if len(pareto_front) > 0:
        fits = np.array([ind.fitness.values for ind in pareto_front])
        # 统计机库类型分布和飞机数
        county_heliport_counts = []
        town_heliport_counts = []
        community_heliport_counts = []
        city_heliport_counts = []
        total_aircraft_counts = []
        
        for ind in pareto_front:
            heliport_info = [(i, aircraft) for i, aircraft in enumerate(ind) if aircraft > 0]
            heliport_indices = [i for i, _ in heliport_info]
            total_aircraft = sum(aircraft for _, aircraft in heliport_info)
            
            heliport_types = [df_combined.iloc[i]['候选点类型'] for i in heliport_indices]
            county_heliport_counts.append(heliport_types.count('county'))
            town_heliport_counts.append(heliport_types.count('town'))
            community_heliport_counts.append(heliport_types.count('community'))
            city_heliport_counts.append(heliport_types.count('city'))
            total_aircraft_counts.append(total_aircraft)
        
        metrics_stats = {
            '指标名称': ['原始综合O概率均值', '原始综合设施充足度', '原始总建设成本', '县城机库数', '乡镇机库数', '社区机库数', '城市机库数', '总飞机数'],
            '最小值': [round(fits[:, 0].min(), 6), round(fits[:, 1].min(), 6), round(fits[:, 2].min(), 4), 
                      min(county_heliport_counts) if county_heliport_counts else 0, 
                      min(town_heliport_counts) if town_heliport_counts else 0,
                      min(community_heliport_counts) if community_heliport_counts else 0,
                      min(city_heliport_counts) if city_heliport_counts else 0,
                      min(total_aircraft_counts) if total_aircraft_counts else 0],
            '最大值': [round(fits[:, 0].max(), 6), round(fits[:, 1].max(), 6), round(fits[:, 2].max(), 4),
                      max(county_heliport_counts) if county_heliport_counts else 0,
                      max(town_heliport_counts) if town_heliport_counts else 0,
                      max(community_heliport_counts) if community_heliport_counts else 0,
                      max(city_heliport_counts) if city_heliport_counts else 0,
                      max(total_aircraft_counts) if total_aircraft_counts else 0],
            '平均值': [round(fits[:, 0].mean(), 6), round(fits[:, 1].mean(), 6), round(fits[:, 2].mean(), 4),
                      round(np.mean(county_heliport_counts), 1) if county_heliport_counts else 0,
                      round(np.mean(town_heliport_counts), 1) if town_heliport_counts else 0,
                      round(np.mean(community_heliport_counts), 1) if community_heliport_counts else 0,
                      round(np.mean(city_heliport_counts), 1) if city_heliport_counts else 0,
                      round(np.mean(total_aircraft_counts), 1) if total_aircraft_counts else 0],
            '标准差': [round(fits[:, 0].std(), 6), round(fits[:, 1].std(), 6), round(fits[:, 2].std(), 4),
                      round(np.std(county_heliport_counts), 1) if county_heliport_counts else 0,
                      round(np.std(town_heliport_counts), 1) if town_heliport_counts else 0,
                      round(np.std(community_heliport_counts), 1) if community_heliport_counts else 0,
                      round(np.std(city_heliport_counts), 1) if city_heliport_counts else 0,
                      round(np.std(total_aircraft_counts), 1) if total_aircraft_counts else 0]
        }
        metrics_path = os.path.join(output_dir, 'combined_metrics_statistics_original.csv')
        pd.DataFrame(metrics_stats).to_csv(metrics_path, index=False, encoding='utf-8-sig')
        print(f"目标值统计信息已保存至: {metrics_path}")
    
    # 4. 保存合并后候选点基础信息
    candidate_info = df_combined[['候选点名称', '候选点类型', 'WGS84_Longitude', 'WGS84_Latitude', 
                                  'S1_O点发生概率', 'S2_O点发生概率', 'S3_O点发生概率']].copy()
    candidate_info['候选点索引'] = range(len(candidate_info))
    candidate_info_path = os.path.join(output_dir, 'combined_candidate_points_info_original.csv')
    candidate_info.to_csv(candidate_info_path, index=False, encoding='utf-8-sig')
    print(f"合并后候选点基础信息已保存至: {candidate_info_path}")
    
    print(f"\n综合情景优化结果文件已保存至: {output_dir}")
    print(f"飞机数量限制：")
    for heliport_type, (min_ac, max_ac) in AIRCRAFT_LIMITS.items():
        if heliport_type == 'county':
            type_name = "县城医院"
        elif heliport_type == 'town':
            type_name = "乡镇卫生院"
        elif heliport_type == 'community':
            type_name = "社区卫生服务中心"
        else:
            type_name = "城市医院"
        print(f"  {type_name}: {min_ac}-{max_ac}架飞机")
    print(f"建设成本函数：y = a*sqrt(z)+b，z为飞机数，边际成本递减")
    print(f"当飞机数=1时，成本=1；飞机数=5时，成本≈{heliport_cost(5):.4f}")
    print(f"综合情景权重：S1:S2:S3 = 10:3:7 = 0.5:0.15:0.35")
    print(f"目标1：飞机视角O概率均值（最大化）- 三个情景加权平均，使用σ={GAUSSIAN_SIGMA_O}的高斯衰减")
    print(f"目标2：设施充足度（最大化）- 三个情景加权平均，使用σ={GAUSSIAN_SIGMA_COVERAGE}的高斯衰减")
    print(f"目标3：总建设成本（最小化）- 权重1:1:1")
    print(f"所有目标使用原始值，未进行归一化处理")
    
    return all_result_df

# 主函数
def main():
    # ====================== 参数配置 ======================
    # 四类候选点文件路径
    county_file = '县城医院.csv'
    town_file = '乡镇卫生院.csv'
    community_file = '社区卫生服务中心.csv'
    city_hospital_file = '城市医院.csv'
    
    # 算法参数
    n_population = 100    # 种群大小
    n_generations =100    # 迭代次数
    n_typical_solutions = 5  # 典型解数量
    # ======================================================
    
    print("=== 综合情景机库选址优化（S1:S2:S3=10:3:7）===")
    print(f"飞机数量限制：")
    for heliport_type, (min_ac, max_ac) in AIRCRAFT_LIMITS.items():
        if heliport_type == 'county':
            type_name = "县城医院"
        elif heliport_type == 'town':
            type_name = "乡镇卫生院"
        elif heliport_type == 'community':
            type_name = "社区卫生服务中心"
        else:
            type_name = "城市医院"
        print(f"  {type_name}: {min_ac}-{max_ac}架飞机")
    print(f"建设成本函数：y = a*sqrt(z)+b，z为飞机数，边际成本递减")
    print(f"当飞机数=1时，成本=1；飞机数=5时，成本≈{heliport_cost(5):.4f}")
    print(f"综合情景权重：S1:S2:S3 = 10:3:7 = 0.5:0.15:0.35")
    print(f"目标1：飞机视角 - 每架飞机40km内综合O点概率之和的平均值（最大化）- 三个情景加权平均")
    print(f"目标2：设施充足度 - 平均每个医院（概率加权）40km半径内搜索飞机数量（最大化）- 三个情景加权平均")
    print(f"目标3：总建设成本（最小化）- 权重1:1:1")
    print(f"所有目标使用原始值，未进行归一化处理")
    print(f"使用单线程运行")
    
    # 1. 加载并合并四类候选点数据
    print("\n=== 开始加载并合并候选点数据 ===")
    df_combined, coords_combined, s1_probs, s2_probs, s3_probs = load_combined_data(
        county_file, town_file, community_file, city_hospital_file
    )
    n_combined = len(df_combined)
    
    # 2. 计算合并后核心矩阵
    print("\n=== 计算合并后核心矩阵 ===")
    distance_matrix, s1_o_prob_matrix, s2_o_prob_matrix, s3_o_prob_matrix, gaussian_weight_matrix, coverage_weight_matrix = compute_combined_core_matrices(
        coords_combined, s1_probs, s2_probs, s3_probs
    )
    
    # 3. 初始化NSGA-II算法工具箱
    print("\n=== 初始化NSGA-II算法（考虑飞机数量，单线程运行） ===")
    toolbox = setup_combined_evolutionary_algorithm(n_combined)
    
    # 4. 运行NSGA-II优化
    print("\n=== 执行NSGA-II迭代优化 ===")
    pop, log, pareto_front, all_fronts, pareto_counts = run_combined_nsga2(
        toolbox, n_population, n_generations, n_combined
    )
    
    # 5. 筛选典型解
    print("\n=== 筛选典型帕累托解 ===")
    typical_solutions = select_combined_typical_solutions(pareto_front, n_typical_solutions)
    
    # 6. 结果可视化
    print("\n=== 生成可视化图表 ===")
    visualize_combined_results(pareto_front, all_fronts, pareto_counts, log, n_generations)
    
    # 7. 保存结果文件
    print("\n=== 保存优化结果 ===")
    save_combined_results(pareto_front, typical_solutions)
    
    # 8. 打印最终典型解汇总
    print(f"\n=== 典型最优解汇总（原始目标值）===")
    print(f"{'解编号':<6} {'原始综合O概率':<20} {'原始综合设施充足度':<18} {'原始总建设成本':<16} {'机库数':<8} {'飞机总数':<8}")
    print("-" * 140)
    for typ_idx, sol in enumerate(typical_solutions):
        fits = sol.fitness.values
        heliport_info = [(i, aircraft) for i, aircraft in enumerate(sol) if aircraft > 0]
        total_aircraft = sum(aircraft for _, aircraft in heliport_info)
        heliport_indices = [i for i, _ in heliport_info]
        
        print(f"{typ_idx:<6} {fits[0]:<20.6f} {fits[1]:<18.6f} {fits[2]:<16.4f} {len(heliport_indices):<8} {total_aircraft:<8}")
    
    print(f"\n=== 综合情景机库选址优化任务全部完成 ===")
    print(f"所有结果文件存储路径: {output_dir}")
    print(f"关键文件说明：")
    print(f"  - combined_typical_solutions_summary_original.csv：典型解汇总（含原始目标值）")
    print(f"  - combined_candidate_points_info_original.csv：所有候选点基础信息（含三个情景概率）")
    print(f"  - gaussian_decay_curves_comparison.png：高斯衰减曲线对比图")

if __name__ == "__main__":
    main()