import pandas as pd
import numpy as np
import random
import os
from math import radians, sin, cos, sqrt, atan2

# 设置随机种子（保证结果可复现）
random.seed(42)
np.random.seed(42)

def haversine_distance(lon1, lat1, lon2, lat2):
    """
    计算两个WGS84经纬度点之间的球面距离（哈维正弦公式），返回米(m)
    """
    R = 6371000.0  # 地球半径（米）
    lon1_rad = radians(lon1)
    lat1_rad = radians(lat1)
    lon2_rad = radians(lon2)
    lat2_rad = radians(lat2)
    
    dlon = lon2_rad - lon1_rad
    dlat = lat2_rad - lat1_rad
    
    a = sin(dlat / 2)**2 + cos(lat1_rad) * cos(lat2_rad) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    distance = R * c  # 距离（米）
    return round(distance, 2)

def diagnose_csv(file_path):
    """
    诊断CSV文件无效原因，输出详细信息
    """
    print(f"\n🔍 诊断文件：{os.path.basename(file_path)}")
    try:
        # 尝试读取（适配多种编码）
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
        df = None
        for enc in encodings:
            try:
                df = pd.read_csv(file_path, encoding=enc)
                print(f"   ✅ 编码识别成功：{enc}")
                break
            except:
                continue
        
        if df is None:
            print(f"   ❌ 所有编码尝试失败，无法读取")
            return None, "编码错误"
        
        # 打印列名
        df.columns = df.columns.str.strip()
        print(f"   📋 列名：{list(df.columns)}")
        
        # 检查必要字段
        required_cols = ['name', 'lon', 'lat', 'level', 'scale']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"   ❌ 缺少必要字段：{missing_cols}")
            return df, f"缺少字段：{missing_cols}"
        
        # 检查数据类型和空值
        null_stats = {}
        non_numeric_stats = {}
        for col in required_cols:
            # 空值统计
            null_count = df[col].isnull().sum()
            null_stats[col] = null_count
            
            # 非数值统计（仅针对数值字段）
            if col in ['lon', 'lat', 'level', 'scale']:
                try:
                    # 尝试转换为数值
                    temp = pd.to_numeric(df[col], errors='coerce')
                    non_numeric_count = temp.isnull().sum() - null_count
                    non_numeric_stats[col] = non_numeric_count
                except:
                    non_numeric_stats[col] = "转换失败"
        
        # 打印空值/非数值统计
        print(f"   📊 空值统计：{null_stats}")
        print(f"   📊 非数值统计（数值字段）：{non_numeric_stats}")
        
        # 清理后的数据量
        df_clean = df.copy()
        for col in ['lon', 'lat', 'level', 'scale']:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        df_clean = df_clean.dropna(subset=required_cols)
        print(f"   📈 清理空值/非数值后有效行数：{len(df_clean)} / {len(df)}")
        
        if len(df_clean) == 0:
            return df_clean, "无有效数据（空值/非数值过多）"
        else:
            return df_clean, "数据有效"
        
    except Exception as e:
        print(f"   ❌ 读取失败：{str(e)}")
        return None, f"读取错误：{str(e)}"

def joint_clean_and_split_save(distance_threshold=100):
    """
    联合清洗所有CSV文件（跨文件去重），再按原文件拆分单独保存
    新增：数据诊断、宽松校验、跳过清洗后文件
    """
    root_dir = os.getcwd()
    # 过滤掉已清洗的文件（避免重复处理）
    csv_files = [
        f for f in os.listdir(root_dir) 
        if f.endswith('.csv') and not (f.endswith('_清洗后.csv') or f.endswith('_联合清洗后.csv'))
    ]
    
    if not csv_files:
        print("❌ 根目录下未找到未清洗的CSV文件！")
        return
    
    print(f"✅ 找到{len(csv_files)}个待清洗CSV文件（跳过已清洗文件）：{csv_files}")
    print("="*80)
    
    # ===================== 1. 读取+诊断所有CSV并标记原始文件归属 =====================
    df_combined = []
    file_mapping = {}  # 记录每个文件的原始数据行数
    required_cols = ['name', 'lon', 'lat', 'level', 'scale']
    
    for idx, csv_file in enumerate(csv_files):
        file_path = os.path.join(root_dir, csv_file)
        file_id = f"file_{idx}"  # 唯一标识原始文件
        
        # 先诊断文件
        df_diagnosed, diagnose_msg = diagnose_csv(file_path)
        if df_diagnosed is None or len(df_diagnosed) == 0:
            print(f"⚠️ {csv_file} 无效：{diagnose_msg}，跳过该文件")
            continue
        
        # 标记原始文件归属
        df_diagnosed['_source_file'] = file_id
        df_combined.append(df_diagnosed)
        
        # 记录文件信息
        file_mapping[file_id] = {
            'file_name': csv_file,
            'original_rows': len(df_diagnosed),
            'cleaned_rows': 0
        }
        
        print(f"✅ {csv_file} 有效数据行数：{len(df_diagnosed)}")
    
    if not df_combined:
        print("\n❌ 无有效CSV数据可清洗！")
        print("\n💡 常见问题排查建议：")
        print("   1. 检查CSV列名是否包含：name, lon, lat, level, scale（大小写/空格不敏感）")
        print("   2. 检查lon/lat/level/scale字段是否为数值（非字符串/中文）")
        print("   3. 检查是否存在全为空值的行/列")
        print("   4. 确认CSV编码为utf-8/gbk/gb2312")
        return
    
    # 合并所有数据
    df_combined = pd.concat(df_combined, ignore_index=True)
    total_original = len(df_combined)
    print(f"\n📊 联合数据概况：")
    print(f"   总计有效行数（所有文件合并）：{total_original}")
    print(f"   总计唯一医院名称数：{df_combined['name'].nunique()}")
    
    # ===================== 2. 第一步：全局按name去重（跨文件） =====================
    # 按name分组，保留每组中level最高的行（level相同保留第一个）
    df_clean_name = df_combined.sort_values('level', ascending=False).groupby('name').first().reset_index()
    removed_by_name = total_original - len(df_clean_name)
    
    print(f"\n📌 第一步清洗（全局名称去重）：")
    print(f"   合并后行数：{total_original} → 清洗后行数：{len(df_clean_name)}")
    print(f"   跨文件名称重复移除行数：{removed_by_name}")
    
    # ===================== 3. 第二步：全局按距离去重（跨文件<100米） =====================
    df_clean_final = df_clean_name.copy().reset_index(drop=True)
    if len(df_clean_final) > 1:
        keep_indices = []
        processed_indices = set()
        distance_duplicate_groups = 0
        removed_by_distance = 0
        
        for i in range(len(df_clean_final)):
            if i in processed_indices:
                continue
            
            # 当前行信息
            current_lon = df_clean_final.loc[i, 'lon']
            current_lat = df_clean_final.loc[i, 'lat']
            current_level = df_clean_final.loc[i, 'level']
            
            # 查找所有距离<100米的行（跨文件）
            near_indices = [i]
            near_levels = [current_level]
            
            for j in range(i+1, len(df_clean_final)):
                if j in processed_indices:
                    continue
                
                comp_lon = df_clean_final.loc[j, 'lon']
                comp_lat = df_clean_final.loc[j, 'lat']
                distance = haversine_distance(current_lon, current_lat, comp_lon, comp_lat)
                
                if distance < distance_threshold:
                    near_indices.append(j)
                    near_levels.append(df_clean_final.loc[j, 'level'])
                    processed_indices.add(j)
            
            processed_indices.add(i)
            
            # 处理距离相近组
            if len(near_indices) > 1:
                distance_duplicate_groups += 1
                max_level = max(near_levels)
                max_level_indices = [idx for idx, lev in zip(near_indices, near_levels) if lev == max_level]
                
                # level相同随机保留1个，否则保留最高level
                keep_idx = random.choice(max_level_indices) if len(max_level_indices) > 1 else max_level_indices[0]
                keep_indices.append(keep_idx)
                removed_by_distance += (len(near_indices) - 1)
            else:
                keep_indices.append(i)
        
        df_clean_final = df_clean_final.loc[keep_indices].reset_index(drop=True)
    else:
        distance_duplicate_groups = 0
        removed_by_distance = 0
    
    print(f"\n📌 第二步清洗（全局距离去重）：")
    print(f"   名称去重后行数：{len(df_clean_name)} → 清洗后行数：{len(df_clean_final)}")
    print(f"   跨文件距离过近移除行数：{removed_by_distance}")
    print(f"   距离过近重复组数量：{distance_duplicate_groups}")
    
    # ===================== 4. 按原始文件拆分并单独保存 =====================
    cleaned_files = []
    for file_id, file_info in file_mapping.items():
        # 筛选该原始文件的清洗后数据
        df_file_clean = df_clean_final[df_clean_final['_source_file'] == file_id].copy()
        # 删除临时标记列
        df_file_clean = df_file_clean.drop(columns=['_source_file']).reset_index(drop=True)
        
        # 更新清洗后行数
        file_mapping[file_id]['cleaned_rows'] = len(df_file_clean)
        
        # 保存文件（原文件名+_联合清洗后.csv）
        original_file_name = file_info['file_name']
        clean_file_name = f"{os.path.splitext(original_file_name)[0]}_联合清洗后.csv"
        clean_file_path = os.path.join(root_dir, clean_file_name)
        df_file_clean.to_csv(clean_file_path, index=False, encoding='utf-8-sig')
        
        cleaned_files.append({
            'original': original_file_name,
            'cleaned': clean_file_name,
            'original_rows': file_info['original_rows'],
            'cleaned_rows': len(df_file_clean)
        })
    
    # ===================== 5. 打印清洗结果汇总 =====================
    print("\n" + "="*80)
    print("📊 联合清洗结果汇总（跨文件去重）")
    print("="*80)
    
    # 全局统计
    total_cleaned = len(df_clean_final)
    total_removed = total_original - total_cleaned
    
    print(f"🔹 全局原始有效行数：{total_original}")
    print(f"🔹 全局清洗后行数：{total_cleaned}")
    print(f"🔹 全局总计移除行数：{total_removed}")
    print(f"  - 跨文件名称重复移除：{removed_by_name}")
    print(f"  - 跨文件距离过近移除：{removed_by_distance}")
    print(f"🔹 全局距离过近重复组数量：{distance_duplicate_groups}")
    
    # 各文件明细
    print("\n📋 各文件清洗明细（按原文件拆分）：")
    for file_info in cleaned_files:
        removed = file_info['original_rows'] - file_info['cleaned_rows']
        print(f"   {file_info['original']}: "
              f"原始{file_info['original_rows']} → 清洗后{file_info['cleaned_rows']} "
              f"(移除{removed}行)")
    
    # 生成的文件列表
    print(f"\n✅ 清洗完成！生成的联合清洗文件：")
    for file_info in cleaned_files:
        print(f"   - {file_info['cleaned']}")

if __name__ == "__main__":
    joint_clean_and_split_save(distance_threshold=100)