import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import os

def remove_cdc_in_no_fly_zones():
    """
    去除禁飞区内的疾控中心
    禁飞区：airports.shp 和 general_aviation_airports.shp (WGS84坐标系)
    """
    print("🚀 开始处理：去除禁飞区内的疾控中心")
    
    # 1. 检查必要文件
    required_files = ["中心血站.csv", "airports.shp", "general_aviation_airports.shp"]
    missing_files = []
    
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
            print(f"❌ 未找到文件: {file}")
    
    # 检查shapefile的相关文件
    for shp_file in ["airports.shp", "general_aviation_airports.shp"]:
        if os.path.exists(shp_file):
            # 检查相关文件是否存在
            base_name = shp_file.replace('.shp', '')
            for ext in ['.shx', '.dbf', '.prj']:
                related_file = base_name + ext
                if not os.path.exists(related_file):
                    print(f"⚠️  {shp_file} 缺少相关文件: {related_file}")
    
    if missing_files:
        print("❌ 缺少必要文件，程序终止")
        return
    
    print("✅ 所有必要文件都存在")
    
    # 2. 读取疾控中心数据
    print("\n📥 读取疾控中心数据...")
    try:
        # 使用utf-8-sig编码读取，自动处理BOM
        cdc_df = pd.read_csv("中心血站.csv", encoding='utf-8-sig')
        print(f"✅ 成功读取疾控中心数据")
            
    except Exception as e:
        print(f"❌ 读取疾控中心.csv时出错: {e}")
        print("💡 尝试其他编码...")
        try:
            cdc_df = pd.read_csv("中心血站.csv", encoding='gbk')
            print(f"✅ 使用GBK编码成功读取疾控中心数据")
        except:
            try:
                cdc_df = pd.read_csv("中心血站.csv", encoding='utf-8')
                print(f"✅ 使用UTF-8编码成功读取疾控中心数据")
            except Exception as e2:
                print(f"❌ 所有编码尝试均失败: {e2}")
                return
    
    print(f"📊 疾控中心原始数据量: {len(cdc_df)} 条")
    
    # 清理列名（去除BOM字符和空白）
    original_columns = list(cdc_df.columns)
    cleaned_columns = []
    
    for col in original_columns:
        # 去除空白字符
        cleaned_col = str(col).strip()
        # 去除BOM字符
        if cleaned_col.startswith('\ufeff'):
            cleaned_col = cleaned_col.replace('\ufeff', '')
        cleaned_columns.append(cleaned_col)
    
    cdc_df.columns = cleaned_columns
    print(f"📋 数据列名（清理后）: {list(cdc_df.columns)}")
    
    # 3. 读取禁飞区shapefile
    print("\n📥 读取禁飞区数据...")
    try:
        # 读取机场禁飞区
        airport_gdf = gpd.read_file("airports.shp")
        print(f"✅ 机场禁飞区: {len(airport_gdf)} 个多边形")
        
        # 读取通航禁飞区
        tonghang_gdf = gpd.read_file("general_aviation_airports.shp")
        print(f"✅ 通航禁飞区: {len(tonghang_gdf)} 个多边形")
        
        # 合并所有禁飞区
        no_fly_zones = pd.concat([airport_gdf, tonghang_gdf], ignore_index=True)
        print(f"📊 禁飞区总数: {len(no_fly_zones)} 个多边形")
        
        # 确保所有禁飞区都是WGS84坐标系
        if no_fly_zones.crs is None:
            print("⚠️  禁飞区数据没有坐标系信息，假设为WGS84 (EPSG:4326)")
            no_fly_zones.crs = 'EPSG:4326'
        else:
            print(f"📐 禁飞区坐标系: {no_fly_zones.crs}")
            
    except Exception as e:
        print(f"❌ 读取禁飞区数据时出错: {e}")
        print("💡 请确保已安装geopandas库: pip install geopandas")
        return
    
    # 4. 创建疾控中心的地理点
    print("\n📍 创建疾控中心地理点...")
    
    # 检查必要的列是否存在
    required_cols = ['lon', 'lat']
    
    # 检查列名（可能有BOM字符的变体）
    actual_cols = list(cdc_df.columns)
    lon_col = None
    lat_col = None
    name_col = None
    
    for col in actual_cols:
        col_lower = col.lower()
        if 'lon' in col_lower or '经' in col_lower:
            lon_col = col
        elif 'lat' in col_lower or '纬' in col_lower:
            lat_col = col
        elif 'name' in col_lower or '名称' in col_lower:
            name_col = col
    
    if not lon_col or not lat_col:
        print(f"❌ 找不到经纬度列，可用列名: {actual_cols}")
        return
    
    print(f"🔍 识别到的列: 经度->{lon_col}, 纬度->{lat_col}, 名称->{name_col}")
    
    # 重命名列以便后续处理
    cdc_df_renamed = cdc_df.copy()
    if lon_col != 'lon':
        cdc_df_renamed['lon'] = cdc_df[lon_col]
    if lat_col != 'lat':
        cdc_df_renamed['lat'] = cdc_df[lat_col]
    if name_col and name_col != 'name':
        cdc_df_renamed['name'] = cdc_df[name_col]
    
    # 处理空值
    cdc_df_clean = cdc_df_renamed.dropna(subset=['lon', 'lat']).copy()
    print(f"🔧 清理后有效数据量: {len(cdc_df_clean)} 条（去除空坐标）")
    
    # 转换为地理点
    geometry = [Point(xy) for xy in zip(cdc_df_clean['lon'], cdc_df_clean['lat'])]
    cdc_gdf = gpd.GeoDataFrame(cdc_df_clean, geometry=geometry, crs='EPSG:4326')
    
    print(f"📍 成功创建 {len(cdc_gdf)} 个地理点")
    
    # 5. 空间查询：找出在禁飞区内的疾控中心
    print("\n🔍 进行空间查询：检查疾控中心是否在禁飞区内...")
    
    # 确保坐标系一致
    if cdc_gdf.crs != no_fly_zones.crs:
        print(f"🔄 转换疾控中心坐标系以匹配禁飞区...")
        cdc_gdf = cdc_gdf.to_crs(no_fly_zones.crs)
    
    # 执行空间连接，找出在禁飞区内的点
    try:
        cdc_in_no_fly = gpd.sjoin(cdc_gdf, no_fly_zones, how='inner', predicate='within')
        print(f"🚫 在禁飞区内的疾控中心数量: {len(cdc_in_no_fly)}")
        
        if len(cdc_in_no_fly) > 0:
            print("🚫 禁飞区内的疾控中心列表:")
            for idx, row in cdc_in_no_fly.iterrows():
                # 安全地获取名称
                display_name = "未知名称"
                if 'name' in row:
                    display_name = str(row['name'])
                elif name_col and name_col in row:
                    display_name = str(row[name_col])
                
                lon_val = row['lon'] if 'lon' in row else row[lon_col]
                lat_val = row['lat'] if 'lat' in row else row[lat_col]
                
                print(f"   - {display_name} ({lon_val}, {lat_val})")
    except Exception as e:
        print(f"⚠️  空间查询出错: {e}")
        print("💡 尝试使用intersects代替within...")
        try:
            cdc_in_no_fly = gpd.sjoin(cdc_gdf, no_fly_zones, how='inner', predicate='intersects')
            print(f"🚫 在禁飞区内的疾控中心数量: {len(cdc_in_no_fly)}")
            
            if len(cdc_in_no_fly) > 0:
                print("🚫 禁飞区内的疾控中心列表:")
                for idx, row in cdc_in_no_fly.iterrows():
                    display_name = "未知名称"
                    if 'name' in row:
                        display_name = str(row['name'])
                    
                    lon_val = row['lon'] if 'lon' in row else 'N/A'
                    lat_val = row['lat'] if 'lat' in row else 'N/A'
                    
                    print(f"   - {display_name} ({lon_val}, {lat_val})")
        except Exception as e2:
            print(f"❌ 空间查询失败: {e2}")
            cdc_in_no_fly = pd.DataFrame()  # 创建空DataFrame
    
    # 6. 剔除在禁飞区内的疾控中心
    print("\n✂️ 剔除禁飞区内的疾控中心...")
    
    # 获取不在禁飞区内的疾控中心
    if len(cdc_in_no_fly) > 0:
        # 使用索引来过滤
        cdc_not_in_no_fly = cdc_df_clean[~cdc_df_clean.index.isin(cdc_in_no_fly.index)]
    else:
        cdc_not_in_no_fly = cdc_df_clean
    
    print(f"✅ 剔除后剩余疾控中心数量: {len(cdc_not_in_no_fly)}")
    print(f"📊 剔除数量: {len(cdc_df_clean) - len(cdc_not_in_no_fly)}")
    
    # 7. 保存结果
    print("\n💾 保存结果...")
    
    # 输出文件名
    output_file = "疾控中心_去除禁飞区.csv"
    
    # 保存为CSV（使用原始列名）
    cdc_not_in_no_fly.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    # 创建详细报告
    report_file = "禁飞区处理报告.txt"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("疾控中心禁飞区处理报告\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"原始数据量: {len(cdc_df)} 条\n")
        f.write(f"有效坐标数据量: {len(cdc_df_clean)} 条\n")
        f.write(f"禁飞区内的疾控中心数量: {len(cdc_in_no_fly)} 条\n")
        f.write(f"处理后剩余数量: {len(cdc_not_in_no_fly)} 条\n")
        f.write(f"剔除数量: {len(cdc_df_clean) - len(cdc_not_in_no_fly)} 条\n\n")
        
        if len(cdc_in_no_fly) > 0:
            f.write("剔除的疾控中心列表:\n")
            for idx, row in cdc_in_no_fly.iterrows():
                # 安全获取名称
                display_name = "未知名称"
                if 'name' in row:
                    display_name = str(row['name'])
                elif name_col and name_col in row:
                    display_name = str(row[name_col])
                
                lon_val = row['lon'] if 'lon' in row else 'N/A'
                lat_val = row['lat'] if 'lat' in row else 'N/A'
                
                f.write(f"  - {display_name} | 坐标: ({lon_val}, {lat_val})")
                if 'city' in row:
                    f.write(f" | 城市: {row['city']}")
                elif 'city' in cdc_df.columns:
                    city_val = row.get('city', '')
                    f.write(f" | 城市: {city_val}")
                f.write("\n")
    
    print(f"✅ 已保存剔除禁飞区后的疾控中心数据到: {output_file}")
    print(f"📋 已生成处理报告: {report_file}")
    
    # 8. 显示统计信息
    print("\n" + "=" * 50)
    print("📊 处理完成!")
    print("=" * 50)
    print(f"📄 输入文件: 疾控中心.csv ({len(cdc_df)} 条)")
    print(f"📍 有效坐标数据: {len(cdc_df_clean)} 条")
    print(f"🚫 禁飞区内数据: {len(cdc_in_no_fly)} 条")
    print(f"✅ 输出文件: {output_file} ({len(cdc_not_in_no_fly)} 条)")
    print(f"📋 处理报告: {report_file}")
    
    # 显示前几条处理后的数据
    if len(cdc_not_in_no_fly) > 0:
        print(f"\n📝 处理后数据示例（前5条）:")
        for i, (idx, row) in enumerate(cdc_not_in_no_fly.head(5).iterrows()):
            # 安全获取名称
            display_name = "未知名称"
            if 'name' in row:
                display_name = str(row['name'])
            elif name_col and name_col in row:
                display_name = str(row[name_col])
            
            lon_val = row['lon'] if 'lon' in row else 'N/A'
            lat_val = row['lat'] if 'lat' in row else 'N/A'
            
            print(f"  {i+1}. {display_name}")
            print(f"     坐标: ({lon_val}, {lat_val})")
            
            # 尝试获取城市和区县信息
            if 'city' in row:
                city_val = row['city']
                if pd.notna(city_val):
                    print(f"     城市: {city_val}")
            
            if 'district' in row:
                district_val = row['district']
                if pd.notna(district_val):
                    print(f"     区县: {district_val}")

def visualize_no_fly_zones():
    """
    可视化禁飞区和疾控中心位置（可选功能）
    """
    try:
        import matplotlib.pyplot as plt
        
        print("\n🎨 生成可视化图表...")
        
        # 读取数据
        cdc_df = pd.read_csv("疾控中心.csv", encoding='utf-8-sig')
        
        # 清理列名
        original_columns = list(cdc_df.columns)
        cleaned_columns = []
        for col in original_columns:
            cleaned_col = str(col).strip()
            if cleaned_col.startswith('\ufeff'):
                cleaned_col = cleaned_col.replace('\ufeff', '')
            cleaned_columns.append(cleaned_col)
        cdc_df.columns = cleaned_columns
        
        # 读取禁飞区
        airport_gdf = gpd.read_file("airports.shp")
        tonghang_gdf = gpd.read_file("general_aviation_airports.shp")
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(15, 10))
        
        # 绘制禁飞区
        if len(airport_gdf) > 0:
            airport_gdf.plot(ax=ax, color='red', alpha=0.3, label='机场禁飞区')
        if len(tonghang_gdf) > 0:
            tonghang_gdf.plot(ax=ax, color='orange', alpha=0.3, label='通航禁飞区')
        
        # 绘制疾控中心点
        # 找到经纬度列
        lon_col = None
        lat_col = None
        for col in cdc_df.columns:
            col_lower = col.lower()
            if 'lon' in col_lower or '经' in col_lower:
                lon_col = col
            elif 'lat' in col_lower or '纬' in col_lower:
                lat_col = col
        
        if lon_col and lat_col:
            cdc_df_clean = cdc_df.dropna(subset=[lon_col, lat_col])
            ax.scatter(cdc_df_clean[lon_col], cdc_df_clean[lat_col], 
                      c='blue', s=10, alpha=0.5, label='疾控中心')
        
        # 设置图形属性
        ax.set_title('疾控中心与禁飞区分布图', fontsize=16)
        ax.set_xlabel('经度', fontsize=12)
        ax.set_ylabel('纬度', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 保存图片
        plt.tight_layout()
        plt.savefig('疾控中心与禁飞区分布图.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ 已保存可视化图表: 疾控中心与禁飞区分布图.png")
        
    except Exception as e:
        print(f"⚠️  可视化失败: {e}")

if __name__ == "__main__":
    remove_cdc_in_no_fly_zones()
    
    # 询问是否要生成可视化图表
    answer = input("\n是否要生成可视化图表? (y/n): ").strip().lower()
    if answer == 'y' or answer == 'yes':
        visualize_no_fly_zones()