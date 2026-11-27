import pandas as pd
import numpy as np
from math import radians, sin, cos, sqrt, atan2

def haversine_distance(lon1, lat1, lon2, lat2):
    """
    计算两个经纬度点之间的球面距离（哈维正弦公式），返回千米(km)
    """
    R = 6371.0  # 地球半径（千米）
    lon1_rad = radians(lon1)
    lat1_rad = radians(lat1)
    lon2_rad = radians(lon2)
    lat2_rad = radians(lat2)
    
    dlon = lon2_rad - lon1_rad
    dlat = lat2_rad - lat1_rad
    
    a = sin(dlat / 2)**2 + cos(lat1_rad) * cos(lat2_rad) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    distance = R * c
    return distance

def create_od_list():
    # 1. 读取数据（逗号分隔）
    try:
        df_county = pd.read_csv('县城医院.csv', sep=',', encoding='utf-8')
        df_city = pd.read_csv('城市医院.csv', sep=',', encoding='utf-8')
    except FileNotFoundError as e:
        print(f"文件读取错误：{e}，请确认文件在根目录下")
        return None
    except Exception as e:
        print(f"数据读取异常：{e}（可能是编码问题，可尝试encoding='gbk'）")
        return None
    
    # 数据校验
    required_cols = ['name', 'lon', 'lat', 'level', 'scale']
    for df, name in [(df_county, '县城医院'), (df_city, '城市医院')]:
        # 检查字段是否存在（忽略大小写/空格）
        df.columns = df.columns.str.strip()  # 去除列名前后空格
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"{name}数据缺少必要字段：{missing_cols}，当前列名：{list(df.columns)}")
            return None
        
        # 转换数值字段，处理非数值值
        for col in ['lon', 'lat', 'level', 'scale']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 去除空值/无效值行
        null_rows = df[required_cols].isnull().any(axis=1).sum()
        if null_rows > 0:
            print(f"{name}数据中有{null_rows}行包含空值/无效数值，已自动剔除")
            df.dropna(subset=required_cols, inplace=True)
        
        if df.empty:
            print(f"{name}数据剔除无效行后为空")
            return None
    
    # 2. 构建OD候选库
    od_list = []
    for _, county_row in df_county.iterrows():
        # 提取起点（县城医院）经纬度
        o_name = county_row['name']
        o_level = county_row['level']
        o_scale = county_row['scale']
        o_lon = county_row['lon']  # 起点经度
        o_lat = county_row['lat']  # 起点纬度
        
        # 筛选：城市医院等级更高 + 距离40-120km
        for _, city_row in df_city.iterrows():
            # 提取终点（城市医院）经纬度
            c_level = city_row['level']
            c_lon = city_row['lon']  # 终点经度
            c_lat = city_row['lat']  # 终点纬度
            
            if c_level <= o_level:
                continue
            
            # 计算地理距离
            distance = haversine_distance(o_lon, o_lat, c_lon, c_lat)
            if not (40 <= distance <= 120):
                continue
            
            # 收集OD信息（新增origin_lon/origin_lat/dest_lon/dest_lat字段）
            od_list.append({
                'orgin_name': o_name,
                'origin_level': o_level,
                'origin_scale': o_scale,
                'origin_lon': round(o_lon, 6),  # 保留6位小数，符合经纬度精度
                'origin_lat': round(o_lat, 6),
                'dest_name': city_row['name'],
                'dest_level': c_level,
                'dest_scale': city_row['scale'],
                'dest_lon': round(c_lon, 6),
                'dest_lat': round(c_lat, 6),
                'od_distance': round(distance, 2)
            })
    
    df_od = pd.DataFrame(od_list)
    if df_od.empty:
        print("没有符合条件的OD对（等级更高+距离40-120km）")
        return None
    
    # 3. 计算OD偏好（weight）
    # 【核心修改】仅保留dest_level作为分子，分母不变
    df_od['weight'] = np.sqrt(df_od['dest_level']) / np.sqrt(df_od['od_distance'])
    df_od['weight'] = round(df_od['weight'], 4)
    
    # 4. 分组排序 + 标注主要/备选
    result_list = []
    for o_name, group in df_od.groupby('orgin_name'):
        # 按weight降序排序
        sorted_group = group.sort_values('weight', ascending=False).reset_index(drop=True)
        
        # origin_scale向上取整得到x
        o_scale = sorted_group['origin_scale'].iloc[0]
        x = int(np.ceil(o_scale))
        
        # 标注panel
        sorted_group['panel'] = np.where(sorted_group.index < x, '主要', '备选')
        result_list.append(sorted_group)
    
    # 合并结果
    df_result = pd.concat(result_list, ignore_index=True)
    
    # ===== 新增：统计并打印主要/备选OD对数目 =====
    main_od_count = len(df_result[df_result['panel'] == '主要'])
    alt_od_count = len(df_result[df_result['panel'] == '备选'])
    
    # 5. 保存结果（UTF-8编码，避免中文乱码）
    # 文件名增加标识区分紧急初选版本
    df_result.to_csv('县城医院-城市医院转运OD列表_紧急初选.csv', index=False, encoding='utf-8-sig')
    
    # 打印汇总信息
    print(f"✅ 紧急初选OD列表生成完成！")
    print(f"📊 总计{len(df_result)}条OD记录")
    print(f"🔴 主要OD对数目：{main_od_count}")  # 新增
    print(f"🟡 备选OD对数目：{alt_od_count}")  # 新增
    print(f"💾 保存路径：县城医院-城市医院转运OD列表_紧急初选.csv")
    
    # 输出示例（前5条）
    print("\n📌 结果示例（前5条）：")
    # 调整示例显示列，优先展示新增的经纬度字段
    display_cols = ['orgin_name', 'origin_lon', 'origin_lat', 'dest_name', 'dest_lon', 'dest_lat', 'od_distance', 'weight', 'panel']
    print(df_result[display_cols].head().to_string(index=False))
    
    return df_result

if __name__ == "__main__":
    create_od_list()