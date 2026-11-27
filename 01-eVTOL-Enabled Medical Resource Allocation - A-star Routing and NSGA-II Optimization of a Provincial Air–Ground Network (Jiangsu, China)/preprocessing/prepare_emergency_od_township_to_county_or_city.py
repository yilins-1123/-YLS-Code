import pandas as pd
import numpy as np
from math import radians, sin, cos, sqrt, atan2

def haversine_distance(lon1, lat1, lon2, lat2):
    """
    计算两个WGS84经纬度点之间的球面距离（哈维正弦公式），返回千米(km)
    """
    R = 6371.0  # 地球平均半径（千米）
    # 转换为弧度
    lon1_rad = radians(lon1)
    lat1_rad = radians(lat1)
    lon2_rad = radians(lon2)
    lat2_rad = radians(lat2)
    
    # 经纬度差值
    dlon = lon2_rad - lon1_rad
    dlat = lat2_rad - lat1_rad
    
    # 哈维正弦公式计算距离
    a = sin(dlat / 2)**2 + cos(lat1_rad) * cos(lat2_rad) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    distance = R * c
    return distance

def create_od_list():
    # ===================== 1. 读取并合并数据源 =====================
    # 读取O点数据：乡镇卫生院 + 社区卫生服务中心
    o_files = ['乡镇卫生院.csv', '社区卫生服务中心.csv']
    df_o_list = []
    for file in o_files:
        try:
            df = pd.read_csv(file, sep=',', encoding='utf-8')
            df['source_type'] = file.replace('.csv', '')  # 标记来源类型（可选）
            df_o_list.append(df)
            print(f"✅ 成功读取{file}，共{len(df)}条记录")
        except FileNotFoundError:
            print(f"❌ 未找到{file}，请确认文件在根目录下")
            return None
        except Exception as e:
            print(f"❌ 读取{file}失败：{e}（可尝试修改encoding='gbk'）")
            return None
    
    if not df_o_list:
        print("❌ 无有效O点数据")
        return None
    df_o = pd.concat(df_o_list, ignore_index=True)  # 合并O点数据
    
    # 读取D点数据：城市医院 + 县城医院
    d_files = ['城市医院.csv', '县城医院.csv']
    df_d_list = []
    for file in d_files:
        try:
            df = pd.read_csv(file, sep=',', encoding='utf-8')
            df['dest_type'] = file.replace('.csv', '')  # 标记目标类型（可选）
            df_d_list.append(df)
            print(f"✅ 成功读取{file}，共{len(df)}条记录")
        except FileNotFoundError:
            print(f"❌ 未找到{file}，请确认文件在根目录下")
            return None
        except Exception as e:
            print(f"❌ 读取{file}失败：{e}（可尝试修改encoding='gbk'）")
            return None
    
    if not df_d_list:
        print("❌ 无有效D点数据")
        return None
    df_d = pd.concat(df_d_list, ignore_index=True)  # 合并D点数据

    # ===================== 2. 数据校验 =====================
    required_cols = ['name', 'lon', 'lat', 'level', 'scale']
    # 校验O点数据
    df_o.columns = df_o.columns.str.strip()  # 去除列名空格
    missing_o_cols = [col for col in required_cols if col not in df_o.columns]
    if missing_o_cols:
        print(f"❌ O点数据缺少必要字段：{missing_o_cols}，当前列名：{list(df_o.columns)}")
        return None
    # 转换数值类型并清理空值
    for col in ['lon', 'lat', 'level', 'scale']:
        df_o[col] = pd.to_numeric(df_o[col], errors='coerce')
    null_o_rows = df_o[required_cols].isnull().any(axis=1).sum()
    if null_o_rows > 0:
        print(f"⚠️ O点数据中有{null_o_rows}行含空值/无效数值，已剔除")
        df_o = df_o.dropna(subset=required_cols)
    if df_o.empty:
        print("❌ O点数据清理后为空")
        return None

    # 校验D点数据
    df_d.columns = df_d.columns.str.strip()  # 去除列名空格
    missing_d_cols = [col for col in required_cols if col not in df_d.columns]
    if missing_d_cols:
        print(f"❌ D点数据缺少必要字段：{missing_d_cols}，当前列名：{list(df_d.columns)}")
        return None
    # 转换数值类型并清理空值
    for col in ['lon', 'lat', 'level', 'scale']:
        df_d[col] = pd.to_numeric(df_d[col], errors='coerce')
    null_d_rows = df_d[required_cols].isnull().any(axis=1).sum()
    if null_d_rows > 0:
        print(f"⚠️ D点数据中有{null_d_rows}行含空值/无效数值，已剔除")
        df_d = df_d.dropna(subset=required_cols)
    if df_d.empty:
        print("❌ D点数据清理后为空")
        return None

    # ===================== 3. 构建OD候选库 =====================
    od_list = []
    total_o = len(df_o)
    current_o = 0
    print(f"\n🚀 开始构建OD对（共{total_o}个O点）...")

    for _, o_row in df_o.iterrows():
        current_o += 1
        if current_o % 50 == 0:
            print(f"进度：{current_o}/{total_o}")  # 进度提示
        
        # 获取O点基础信息（新增经纬度）
        o_name = o_row['name']
        o_level = o_row['level']
        o_scale = o_row['scale']
        o_lon = o_row['lon']  # O点经度
        o_lat = o_row['lat']  # O点纬度

        # 遍历所有D点，筛选距离40-120km的目标
        for _, d_row in df_d.iterrows():
            # 提取D点经纬度
            d_lon = d_row['lon']  # D点经度
            d_lat = d_row['lat']  # D点纬度
            
            # 计算地理距离
            distance = haversine_distance(o_lon, o_lat, d_lon, d_lat)
            # 筛选距离条件：40-120km
            if not (40 <= distance <= 120):
                continue
            
            # 收集符合条件的OD对（新增经纬度字段）
            od_list.append({
                'orgin_name': o_name,
                'origin_level': o_level,
                'origin_scale': o_scale,
                'origin_lon': round(o_lon, 6),  # 保留6位小数，符合经纬度精度
                'origin_lat': round(o_lat, 6),
                'dest_name': d_row['name'],
                'dest_level': d_row['level'],
                'dest_scale': d_row['scale'],
                'dest_lon': round(d_lon, 6),
                'dest_lat': round(d_lat, 6),
                'od_distance': round(distance, 2)
            })

    # 转换为DataFrame
    df_od = pd.DataFrame(od_list)
    if df_od.empty:
        print("❌ 无符合条件的OD对（距离40-120km）")
        return None
    print(f"✅ 共生成{len(df_od)}条初始OD对")

    # ===================== 4. 计算OD偏好（weight） =====================
    # 【核心修改】紧急OD初选：分子仅为√(dest_level)，分母仍为√(od_distance)
    df_od['weight'] = np.sqrt(df_od['dest_level']) / np.sqrt(df_od['od_distance'])
    df_od['weight'] = round(df_od['weight'], 4)  # 保留4位小数

    # ===================== 5. 分组排序 + 标注主要/备选 =====================
    result_list = []
    # 按O点名称分组处理
    for o_name, group in df_od.groupby('orgin_name'):
        # 按weight降序排序
        sorted_group = group.sort_values('weight', ascending=False).reset_index(drop=True)
        # 获取origin_scale并向上取整得到x
        o_scale = sorted_group['origin_scale'].iloc[0]
        x = int(np.ceil(o_scale))
        # 标注panel字段
        sorted_group['panel'] = np.where(sorted_group.index < x, '主要', '备选')
        result_list.append(sorted_group)

    # 合并所有分组结果
    df_result = pd.concat(result_list, ignore_index=True)

    # ===================== 6. 统计并输出结果 =====================
    # 统计主要/备选数目
    main_od_count = len(df_result[df_result['panel'] == '主要'])
    alt_od_count = len(df_result[df_result['panel'] == '备选'])
    
    # 保存结果文件（区分紧急OD初选）
    output_file = '基层医疗机构-县域城市医院_紧急OD初选列表.csv'
    df_result.to_csv(output_file, index=False, encoding='utf-8-sig')

    # 打印汇总信息
    print("\n📊 紧急OD初选列表生成汇总：")
    print(f"总计OD对数目：{len(df_result)}")
    print(f"主要OD对数目：{main_od_count}")
    print(f"备选OD对数目：{alt_od_count}")
    print(f"📁 结果已保存至：{output_file}")

    # 打印前10条预览（新增经纬度字段展示）
    print("\n🔍 结果预览（前10条）：")
    preview_cols = ['orgin_name', 'origin_lon', 'origin_lat', 
                    'dest_name', 'dest_lon', 'dest_lat', 
                    'od_distance', 'weight', 'panel']
    print(df_result[preview_cols].head(10).to_string(index=False))

    return df_result

if __name__ == "__main__":
    # 执行紧急OD初选列表生成
    create_od_list()