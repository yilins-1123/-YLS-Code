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
    适应新的数据结构：
    航点序号,起点名称,终点名称,分发类型,直线距离_km,经度,纬度,X坐标_米,Y坐标_米,飞行高度_米,地形高度_米,真高_米,段距离_米,累计距离_米,飞行阶段
    """
    try:
        print(f"📂 处理文件: {csv_file}")
        
        # 读取CSV文件，尝试多种编码
        encodings = ['utf-8-sig', 'utf-8', 'gbk', 'latin1']
        df = None
        
        for encoding in encodings:
            try:
                df = pd.read_csv(csv_file, encoding=encoding)
                print(f"✅ 使用编码: {encoding}")
                break
            except:
                continue
        
        if df is None:
            print(f"❌ 无法读取文件: {csv_file}")
            return None
        
        # 显示列名用于调试
        print(f"📋 文件列名: {list(df.columns)}")
        
        # 标准化列名（去除空格和特殊字符）
        df.columns = [col.strip() for col in df.columns]
        
        # 检查必要的列（使用新结构）
        required_cols = ['经度', '纬度', '飞行高度_米', '起点名称', '终点名称']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"⚠️  文件缺少列: {missing_cols}")
            # 尝试其他可能的列名
            col_mapping = {
                '经度': ['lon', 'longitude', 'LON', 'Longitude'],
                '纬度': ['lat', 'latitude', 'LAT', 'Latitude'],
                '飞行高度_米': ['高度', 'altitude', 'height', '飞行高度'],
                '起点名称': ['来源医院名称', 'origin_name', '起点', '出发地'],
                '终点名称': ['目标医院名称', 'dest_name', '终点', '目的地']
            }
            
            for missing_col in missing_cols[:]:
                if missing_col in col_mapping:
                    for alt_col in col_mapping[missing_col]:
                        if alt_col in df.columns:
                            df.rename(columns={alt_col: missing_col}, inplace=True)
                            print(f"  使用替代列名: {alt_col} -> {missing_col}")
                            missing_cols.remove(missing_col)
                            break
        
        if missing_cols:
            print(f"❌ 文件 {csv_file} 缺少必要列: {missing_cols}")
            return None
        
        # 数据清洗：去除坐标为空的行
        df_clean = df.dropna(subset=['经度', '纬度', '飞行高度_米']).copy()
        
        if len(df_clean) < 2:
            print(f"⚠️ 文件 {csv_file} 有效航点不足2个，无法生成线")
            return None
        
        # 转换数据类型
        for col in ['经度', '纬度', '飞行高度_米']:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        
        # 再次清理NaN值
        df_clean = df_clean.dropna(subset=['经度', '纬度', '飞行高度_米'])
        
        if len(df_clean) < 2:
            print(f"⚠️ 数值转换后有效航点不足2个")
            return None
        
        # 获取关键信息（从第一行获取）
        origin_hospital = df_clean.iloc[0]['起点名称']
        dest_hospital = df_clean.iloc[0]['终点名称']
        
        # 获取分发类型和直线距离（如果存在）
        panel_type = df_clean.iloc[0]['分发类型'] if '分发类型' in df_clean.columns else '未知类型'
        straight_distance = df_clean.iloc[0]['直线距离_km'] if '直线距离_km' in df_clean.columns else 0
        
        # 获取真高信息（如果存在）
        true_height_col = '真高_米' if '真高_米' in df_clean.columns else None
        terrain_height_col = '地形高度_米' if '地形高度_米' in df_clean.columns else None
        
        # 创建几何点列表（包含高度作为Z坐标）
        points = []
        heights = []
        true_heights = []
        terrain_heights = []
        
        for _, row in df_clean.iterrows():
            try:
                lon = float(row['经度'])
                lat = float(row['纬度'])
                height = float(row['飞行高度_米'])
                
                points.append(Point(lon, lat, height))
                heights.append(height)
                
                # 记录真高和地形高度
                if true_height_col:
                    true_heights.append(float(row[true_height_col]))
                if terrain_height_col:
                    terrain_heights.append(float(row[terrain_height_col]))
                    
            except (ValueError, TypeError) as e:
                print(f"⚠️ 跳过无效航点数据: {e}")
                continue
        
        if len(points) < 2:
            print(f"⚠️ 有效几何点不足2个")
            return None
        
        # 创建3D多段线
        line_3d = LineString(points)
        
        # 计算多段线总长度
        total_length_km = calculate_line_length_km(points)
        
        # 计算高度统计
        if heights:
            avg_height = np.mean(heights)
            max_height = np.max(heights)
            min_height = np.min(heights)
        else:
            avg_height = max_height = min_height = 0
        
        # 创建属性字典
        data = {
            '起点名称': origin_hospital,
            '终点名称': dest_hospital,
            '分发类型': panel_type,
            '直线距离_km': straight_distance,
            '航线距离_km': total_length_km,
            '航点数量': len(points),
            '平均高度_m': avg_height,
            '最大高度_m': max_height,
            '最小高度_m': min_height,
            '源文件': os.path.basename(csv_file)
        }
        
        # 添加真高和地形高度统计（如果存在）
        if true_heights:
            data['平均真高_m'] = np.mean(true_heights)
            data['最大真高_m'] = np.max(true_heights)
        if terrain_heights:
            data['平均地形_m'] = np.mean(terrain_heights)
        
        # 创建GeoDataFrame的正确方式
        gdf = gpd.GeoDataFrame([data], geometry=[line_3d], crs="EPSG:4326")
        
        print(f"✅ 成功创建多段线: {origin_hospital} → {dest_hospital}")
        print(f"   类型: {panel_type}, 航点: {len(points)}个")
        print(f"   直线距离: {straight_distance:.2f}km, 航线距离: {total_length_km:.2f}km")
        print(f"   飞行高度: {min_height:.1f}-{max_height:.1f}m, 平均: {avg_height:.1f}m")
        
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
    支持多种命名模式
    """
    csv_files = []
    
    # 支持的扩展名模式
    patterns = ['*path.csv', '*_path.csv', '*航线.csv', '*route.csv']
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # 跳过一些可能的大文件夹
        if 'output' in dirpath.lower() or '结果' in dirpath.lower():
            continue
            
        for filename in filenames:
            filename_lower = filename.lower()
            
            # 排除汇总和统计文件
            if ('summary' in filename_lower or 
                '统计' in filename_lower or 
                'report' in filename_lower or
                'cancelled' in filename_lower):
                continue
            
            # 检查文件扩展名
            if (filename_lower.endswith('path.csv') or 
                filename_lower.endswith('_path.csv') or
                filename_lower.endswith('航线.csv')):
                full_path = os.path.join(dirpath, filename)
                
                # 检查文件大小（跳过空文件）
                try:
                    if os.path.getsize(full_path) > 100:  # 至少100字节
                        csv_files.append(full_path)
                except:
                    continue
    
    # 去重（按文件大小和名字）
    unique_files = []
    seen = set()
    
    for file in csv_files:
        try:
            file_size = os.path.getsize(file)
            file_key = (os.path.basename(file), file_size)
            
            if file_key not in seen:
                seen.add(file_key)
                unique_files.append(file)
        except:
            continue
    
    return unique_files

def merge_all_lines(csv_files):
    """
    合并所有CSV文件生成的多段线
    """
    all_lines = []
    
    print(f"🔍 找到 {len(csv_files)} 个航线CSV文件")
    print("-" * 60)
    
    successful = 0
    failed = 0
    
    for i, csv_file in enumerate(csv_files, 1):
        print(f"\n[{i}/{len(csv_files)}] ", end="")
        gdf = create_line_shp_from_csv(csv_file)
        if gdf is not None:
            all_lines.append(gdf)
            successful += 1
        else:
            failed += 1
    
    if not all_lines:
        print("\n❌ 没有成功创建任何航线")
        return None
    
    print(f"\n📊 处理结果: 成功 {successful} 个, 失败 {failed} 个")
    
    # 合并所有GeoDataFrame
    merged_gdf = gpd.GeoDataFrame(pd.concat(all_lines, ignore_index=True), crs="EPSG:4326")
    
    # 添加唯一ID
    merged_gdf.insert(0, '航线ID', range(1, len(merged_gdf) + 1))
    
    # 重新排列列顺序
    preferred_order = ['航线ID', '起点名称', '终点名称', '分发类型', 
                      '直线距离_km', '航线距离_km', '航点数量',
                      '平均高度_m', '最大高度_m', '最小高度_m',
                      '源文件']
    
    # 添加其他可能存在的列（除了geometry）
    existing_cols = [col for col in preferred_order if col in merged_gdf.columns]
    other_cols = [col for col in merged_gdf.columns if col not in existing_cols and col != 'geometry']
    
    final_order = existing_cols + other_cols
    merged_gdf = merged_gdf[final_order + ['geometry']]
    
    return merged_gdf

def main():
    # 设置根目录（当前目录）
    root_dir = os.getcwd()
    print(f"🏠 工作目录: {root_dir}")
    
    # 查找所有航线CSV文件
    csv_files = find_path_csv_files(root_dir)
    
    if not csv_files:
        print("❌ 未找到任何航线CSV文件")
        print("💡 请确保文件命名包含 'path.csv' 或 '航线.csv'")
        return
    
    # 合并所有多段线
    merged_gdf = merge_all_lines(csv_files)
    
    if merged_gdf is not None:
        # 设置输出文件名
        output_shp = "vaccine_distribution_routes.shp"
        
        # 保存shapefile
        try:
            merged_gdf.to_file(output_shp, encoding='utf-8')
            print(f"\n✅ 成功生成航线集: {output_shp}")
        except Exception as e:
            print(f"❌ 保存shapefile失败: {e}")
            # 尝试保存为GeoJSON
            output_geojson = "疫苗分发航线集.geojson"
            merged_gdf.to_file(output_geojson, driver='GeoJSON', encoding='utf-8')
            print(f"✅ 已保存为GeoJSON: {output_geojson}")
        
        # 保存为CSV（不含几何列）
        output_csv = "疫苗分发航线汇总.csv"
        csv_data = merged_gdf.drop(columns=['geometry']).copy()
        csv_data.to_csv(output_csv, index=False, encoding='utf-8-sig')
        print(f"✅ 航线汇总CSV: {output_csv}")
        
        # 显示统计信息
        print(f"\n{'='*60}")
        print("📊 航线统计信息")
        print('='*60)
        print(f"  航线总数: {len(merged_gdf)}")
        print(f"  总航线长度: {merged_gdf['航线距离_km'].sum():.2f} km")
        print(f"  最长航线: {merged_gdf['航线距离_km'].max():.2f} km")
        print(f"  最短航线: {merged_gdf['航线距离_km'].min():.2f} km")
        print(f"  平均航线长度: {merged_gdf['航线距离_km'].mean():.2f} km")
        
        # 按分发类型统计
        if '分发类型' in merged_gdf.columns:
            print(f"\n📈 按分发类型统计:")
            type_counts = merged_gdf['分发类型'].value_counts()
            for panel_type, count in type_counts.items():
                type_data = merged_gdf[merged_gdf['分发类型'] == panel_type]
                total_length = type_data['航线距离_km'].sum()
                avg_length = type_data['航线距离_km'].mean()
                print(f"  • {panel_type}: {count}条, 总长: {total_length:.1f}km, 平均: {avg_length:.1f}km")
        
        print(f"{'='*60}")
        
        # 生成详细统计报告
        generate_statistics_report(merged_gdf)
        
        print(f"\n🎉 处理完成！")

def generate_statistics_report(gdf):
    """
    生成详细的统计报告
    """
    report_file = "疫苗分发航线统计报告.txt"
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("疫苗分发航线统计报告\n")
        f.write("=" * 60 + "\n\n")
        
        # 基本信息
        f.write("【基本信息】\n")
        f.write(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"航线总数: {len(gdf)}\n")
        f.write(f"涉及起点: {gdf['起点名称'].nunique()} 个\n")
        f.write(f"涉及终点: {gdf['终点名称'].nunique()} 个\n\n")
        
        # 距离统计
        f.write("【距离统计】\n")
        f.write("-" * 40 + "\n")
        f.write(f"总航线长度: {gdf['航线距离_km'].sum():.2f} km\n")
        f.write(f"最长航线: {gdf['航线距离_km'].max():.2f} km\n")
        f.write(f"最短航线: {gdf['航线距离_km'].min():.2f} km\n")
        f.write(f"平均航线长度: {gdf['航线距离_km'].mean():.2f} km\n")
        f.write(f"航线长度中位数: {gdf['航线距离_km'].median():.2f} km\n")
        f.write(f"航线长度标准差: {gdf['航线距离_km'].std():.2f} km\n\n")
        
        # 高度统计
        if '平均高度_m' in gdf.columns:
            f.write("【高度统计】\n")
            f.write("-" * 40 + "\n")
            f.write(f"平均飞行高度: {gdf['平均高度_m'].mean():.1f} m\n")
            f.write(f"最高飞行高度: {gdf['最大高度_m'].max():.1f} m\n")
            f.write(f"最低飞行高度: {gdf['最小高度_m'].min():.1f} m\n\n")
        
        # 按分发类型统计
        if '分发类型' in gdf.columns:
            f.write("【按分发类型统计】\n")
            f.write("-" * 40 + "\n")
            
            for panel_type in gdf['分发类型'].unique():
                type_data = gdf[gdf['分发类型'] == panel_type]
                f.write(f"\n● {panel_type}:\n")
                f.write(f"  数量: {len(type_data)} 条 ({len(type_data)/len(gdf)*100:.1f}%)\n")
                f.write(f"  总长度: {type_data['航线距离_km'].sum():.2f} km\n")
                f.write(f"  平均长度: {type_data['航线距离_km'].mean():.2f} km\n")
                f.write(f"  平均航点数: {type_data['航点数量'].mean():.1f} 个\n")
        
        # 详细航线列表
        f.write("\n\n【详细航线列表】\n")
        f.write("=" * 100 + "\n")
        header = "ID | 起点名称 | 终点名称 | 分发类型 | 直线距离(km) | 航线距离(km) | 航点数 | 平均高度(m)\n"
        f.write(header)
        f.write("-" * 100 + "\n")
        
        for _, row in gdf.iterrows():
            # 缩短过长的名称
            origin_name = str(row['起点名称'])
            dest_name = str(row['终点名称'])
            
            if len(origin_name) > 15:
                origin_name = origin_name[:12] + "..."
            if len(dest_name) > 15:
                dest_name = dest_name[:12] + "..."
            
            line = (f"{row['航线ID']:3d} | "
                   f"{origin_name:15s} | "
                   f"{dest_name:15s} | "
                   f"{str(row.get('分发类型', '')):8s} | "
                   f"{row.get('直线距离_km', 0):10.2f} | "
                   f"{row.get('航线距离_km', 0):10.2f} | "
                   f"{row.get('航点数量', 0):6d} | "
                   f"{row.get('平均高度_m', 0):10.1f}\n")
            f.write(line)
        
        # 前10条最长航线
        f.write("\n\n【前10条最长航线】\n")
        f.write("-" * 80 + "\n")
        longest_routes = gdf.nlargest(10, '航线距离_km')
        for _, row in longest_routes.iterrows():
            f.write(f"{row['航线距离_km']:6.2f}km: {row['起点名称']} → {row['终点名称']}\n")
    
    print(f"📋 统计报告已生成: {report_file}")

if __name__ == "__main__":
    print("🚀 开始处理疫苗分发航线数据...")
    print("=" * 60)
    main()