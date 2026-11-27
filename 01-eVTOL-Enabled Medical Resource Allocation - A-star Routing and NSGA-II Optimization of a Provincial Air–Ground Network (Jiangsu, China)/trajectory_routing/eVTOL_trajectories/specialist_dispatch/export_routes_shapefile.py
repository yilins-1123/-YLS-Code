import os
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def create_line_shp_from_csv(csv_file):
    """
    从单个CSV文件创建多段线shp
    """
    try:
        print(f"📂 处理文件: {csv_file}")
        
        # 读取CSV文件
        df = pd.read_csv(csv_file, encoding='utf-8-sig')
        
        # 检查必要的列
        required_cols = ['经度', '纬度', '飞行高度_米', '来源医院名称', '目标医院名称']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"❌ 文件 {csv_file} 缺少必要列: {missing_cols}")
            return None
        
        # 数据清洗：去除坐标为空的行
        df_clean = df.dropna(subset=['经度', '纬度', '飞行高度_米']).copy()
        
        if len(df_clean) < 2:
            print(f"⚠️ 文件 {csv_file} 有效航点不足2个，无法生成线")
            return None
        
        # 获取关键信息（从第一行获取）
        origin_hospital = df_clean.iloc[0]['来源医院名称']
        dest_hospital = df_clean.iloc[0]['目标医院名称']
        
        # 获取OD类型和原始距离（如果存在）
        od_type = df_clean.iloc[0]['OD类型'] if 'OD类型' in df_clean.columns else '未知'
        straight_distance = df_clean.iloc[0]['原始直线距离_km'] if '原始直线距离_km' in df_clean.columns else 0
        
        # 创建几何点列表（包含高度作为Z坐标）
        points = []
        for _, row in df_clean.iterrows():
            lon = float(row['经度'])
            lat = float(row['纬度'])
            height = float(row['飞行高度_米'])
            points.append(Point(lon, lat, height))
        
        # 创建3D多段线
        line_3d = LineString(points)
        
        # 计算多段线总长度（使用球面距离近似计算）
        total_length_km = calculate_line_length_km(points)
        
        # 创建GeoDataFrame
        data = {
            'origin_name': [origin_hospital],
            'dest_name': [dest_hospital],
            'od_type': [od_type],
            'straight_km': [straight_distance],
            'route_km': [total_length_km],
            'point_count': [len(points)],
            'csv_file': [os.path.basename(csv_file)],
            'geometry': [line_3d]
        }
        
        gdf = gpd.GeoDataFrame(data, crs="EPSG:4326")
        
        print(f"✅ 成功创建多段线: {origin_hospital} → {dest_hospital}")
        print(f"   航点数量: {len(points)}, 航线长度: {total_length_km:.2f}km")
        
        return gdf
        
    except Exception as e:
        print(f"❌ 处理文件 {csv_file} 时出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def calculate_line_length_km(points):
    """
    计算多段线长度（公里）
    使用球面距离公式（Haversine公式）
    """
    if len(points) < 2:
        return 0.0
    
    total_length = 0.0
    R = 6371.0  # 地球半径（公里）
    
    # 将角度转换为弧度
    def to_radians(deg):
        return deg * np.pi / 180.0
    
    for i in range(len(points) - 1):
        # 获取两个连续点的经纬度
        lon1, lat1 = points[i].x, points[i].y
        lon2, lat2 = points[i+1].x, points[i+1].y
        
        # 转换为弧度
        lat1_rad = to_radians(lat1)
        lat2_rad = to_radians(lat2)
        dlat = to_radians(lat2 - lat1)
        dlon = to_radians(lon2 - lon1)
        
        # Haversine公式
        a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
        distance = R * c
        
        total_length += distance
    
    return total_length

def find_path_csv_files(root_dir):
    """
    查找根目录下所有path.csv文件
    """
    csv_files = []
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith('path.csv') and 'summary' not in filename.lower():
                full_path = os.path.join(dirpath, filename)
                csv_files.append(full_path)
    
    return csv_files

def merge_all_lines(csv_files):
    """
    合并所有CSV文件生成的多段线
    """
    all_lines = []
    
    print(f"🔍 找到 {len(csv_files)} 个path.csv文件")
    print("-" * 50)
    
    for i, csv_file in enumerate(csv_files, 1):
        print(f"\n[{i}/{len(csv_files)}] ", end="")
        gdf = create_line_shp_from_csv(csv_file)
        if gdf is not None:
            all_lines.append(gdf)
    
    if not all_lines:
        print("\n❌ 没有成功创建任何多段线")
        return None
    
    # 合并所有GeoDataFrame
    merged_gdf = pd.concat(all_lines, ignore_index=True)
    
    # 添加唯一ID
    merged_gdf['line_id'] = range(1, len(merged_gdf) + 1)
    
    # 重新排列列顺序
    cols = ['line_id', 'origin_name', 'dest_name', 'od_type', 
            'straight_km', 'route_km', 'point_count', 'csv_file', 'geometry']
    merged_gdf = merged_gdf[cols]
    
    return merged_gdf

def main():
    # 设置根目录（当前目录）
    root_dir = os.getcwd()
    print(f"🏠 根目录: {root_dir}")
    
    # 查找所有path.csv文件
    csv_files = find_path_csv_files(root_dir)
    
    if not csv_files:
        print("❌ 未找到任何path.csv文件")
        return
    
    # 合并所有多段线
    merged_gdf = merge_all_lines(csv_files)
    
    if merged_gdf is not None:
        # 保存合并后的shapefile
        output_shp = "specialist_dispatch_routes.shp"
        
        # 确保坐标系是WGS84
        if merged_gdf.crs is None:
            merged_gdf.crs = "EPSG:4326"
        
        # 保存shapefile
        merged_gdf.to_file(output_shp, encoding='utf-8')
        
        print(f"\n{'='*60}")
        print(f"✅ 成功生成合并航线集: {output_shp}")
        print(f"📊 统计信息:")
        print(f"   • 航线总数: {len(merged_gdf)}")
        print(f"   • 最长航线: {merged_gdf['route_km'].max():.2f}km")
        print(f"   • 最短航线: {merged_gdf['route_km'].min():.2f}km")
        print(f"   • 平均航线长度: {merged_gdf['route_km'].mean():.2f}km")
        print(f"   • 总航线长度: {merged_gdf['route_km'].sum():.2f}km")
        
        # 按OD类型统计
        if 'od_type' in merged_gdf.columns:
            type_counts = merged_gdf['od_type'].value_counts()
            print(f"   • OD类型分布:")
            for od_type, count in type_counts.items():
                print(f"     - {od_type}: {count}条")
        
        print(f"{'='*60}")
        
        # 生成统计报告
        generate_statistics_report(merged_gdf)
        
def generate_statistics_report(gdf):
    """
    生成详细的统计报告
    """
    report_file = "航线统计报告.txt"
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("专家派遣航线统计报告\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"航线总数: {len(gdf)}\n")
        f.write(f"总航线长度: {gdf['route_km'].sum():.2f} km\n\n")
        
        f.write("航线详细信息:\n")
        f.write("-" * 80 + "\n")
        f.write("ID | 起点 → 终点 | 类型 | 直线距离(km) | 航线距离(km) | 航点数量\n")
        f.write("-" * 80 + "\n")
        
        for _, row in gdf.iterrows():
            f.write(f"{row['line_id']:3d} | {row['origin_name']} → {row['dest_name']} | "
                   f"{row['od_type']} | {row['straight_km']:8.2f} | {row['route_km']:10.2f} | "
                   f"{row['point_count']:6d}\n")
        
        f.write("\n距离统计:\n")
        f.write(f"最长航线: {gdf['route_km'].max():.2f} km\n")
        f.write(f"最短航线: {gdf['route_km'].min():.2f} km\n")
        f.write(f"平均航线长度: {gdf['route_km'].mean():.2f} km\n")
        
        if 'od_type' in gdf.columns:
            f.write("\n按类型统计:\n")
            type_stats = gdf.groupby('od_type').agg({
                'line_id': 'count',
                'route_km': ['sum', 'mean', 'max', 'min']
            }).round(2)
            
            for od_type in gdf['od_type'].unique():
                type_data = gdf[gdf['od_type'] == od_type]
                f.write(f"  {od_type}:\n")
                f.write(f"    数量: {len(type_data)}条\n")
                f.write(f"    总长度: {type_data['route_km'].sum():.2f} km\n")
                f.write(f"    平均长度: {type_data['route_km'].mean():.2f} km\n")
    
    print(f"📋 统计报告已生成: {report_file}")

if __name__ == "__main__":
    print("🚀 开始处理path.csv文件，生成航线shapefile...")
    print("=" * 60)
    main()