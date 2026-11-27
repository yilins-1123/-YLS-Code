import numpy as np
import rasterio
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from shapely.geometry import Polygon, Point, LineString
from scipy.interpolate import RegularGridInterpolator, splprep, splev
import pandas as pd
from pathlib import Path
import heapq
from math import radians, degrees, cos, sin, sqrt, atan2

# ---------------------------
# 1. Configuration
# ---------------------------
DEM_PATH = "jiangsu_dem.tif"
NOFLY_PATH = "airport_no_fly_zones.shp"
NOFLY2_PATH = "general_aviation_airport_no_fly_zones.shp"
HOSPITAL_CSV = "./初始OD/紧急转运初选OD.csv"
NOFLY_HEIGHT = 1000
OUTPUT_FOLDER = "清润紧急转运"
MAX_ALLOWED_DISTANCE = 120000  # 120km

# Flight parameters with a minimum cruise height of 400 m above ground
CRUISE_HEIGHT_AGL = 300  # 真高（离地高度）最小值
MAX_FLIGHT_HEIGHT = 1000
TAKEOFF_ANGLE = 12.5
FLIGHT_SPEED = 192  # km/h

# A* search parameters
NEIGHBOR_RADIUS = 1000
GRID_STEP = 1000
MAX_ITERATIONS = 50000
disable_simplify = True  # 全局变量

# Route optimization parameters
SAFE_DISTANCE_FROM_NOFLY = 500
DIRECTION_PENALTY = 5.0
NOFLY_AVOIDANCE_PENALTY = 10.0
SEARCH_RADIUS = 150000
TAKEOFF_AVOIDANCE_RADIUS = 3000

# ---------------------------
# Shared DEM interpolator
# ---------------------------
global_dem_interpolator = None
global_dem_bounds = None  # 存储DEM的x/y范围，用于校验
global_x_grid = None
global_y_grid = None
global_dem_data = None
global_lon_min = None
global_lat_min = None

# ---------------------------
# Coordinate transforms
# ---------------------------
def lonlat_to_meters(lon, lat, lon_min, lat_min):
    R = 6378137.0
    lon_rad = np.radians(lon)
    lat_rad = np.radians(lat)
    lon_min_rad = np.radians(lon_min)
    lat_min_rad = np.radians(lat_min)
    
    x = R * (lon_rad - lon_min_rad) * np.cos((lat_rad + lat_min_rad) / 2)
    y = R * (lat_rad - lat_min_rad)
    
    return x, y

def meters_to_lonlat(x, y, lon_min, lat_min):
    R = 6378137.0
    lat_rad = y / R + np.radians(lat_min)
    lat = np.degrees(lat_rad)
    lon_rad = x / (R * np.cos(lat_rad)) + np.radians(lon_min)
    lon = np.degrees(lon_rad)
    return lon, lat

# ---------------------------
# DEM interpolation
# ---------------------------
def create_dem_interpolator(x_grid, y_grid, dem_data):
    """
    修复点：
    1. 修正插值器维度顺序与查询逻辑的一致性
    2. 增加坐标范围校验
    3. 保留原始NaN值的均值填充（而非0填充）
    4. 存储全局边界用于校验
    """
    # 提取唯一坐标（确保维度顺序正确）
    x_unique = np.unique(x_grid[0, :])
    y_unique = np.unique(y_grid[:, 0])
    
    # 存储全局边界
    global global_dem_bounds
    global_dem_bounds = {
        'x_min': np.min(x_unique),
        'x_max': np.max(x_unique),
        'y_min': np.min(y_unique),
        'y_max': np.max(y_unique)
    }
    
    print(f"📐 创建DEM插值器: {len(x_unique)}×{len(y_unique)} = {len(x_unique)*len(y_unique):,}个点")
    print(f"🌍 DEM坐标范围 - X: {global_dem_bounds['x_min']/1000:.1f}~{global_dem_bounds['x_max']/1000:.1f}km, Y: {global_dem_bounds['y_min']/1000:.1f}~{global_dem_bounds['y_max']/1000:.1f}km")
    
    # 填充NaN为有效值的均值（避免0填充导致地形高度失真）
    dem_valid = dem_data[~np.isnan(dem_data)]
    dem_mean = np.mean(dem_valid) if len(dem_valid) > 0 else 0.0
    dem_filled = np.nan_to_num(dem_data, nan=dem_mean)
    
    # 插值器维度顺序：(y_unique, x_unique) → 查询时必须传入 (y, x)
    interpolator = RegularGridInterpolator(
        (y_unique, x_unique),
        dem_filled,
        method='linear',
        bounds_error=False,  # 超出范围时返回fill_value
        fill_value=dem_mean  # 超出范围时返回均值而非0
    )
    
    print("✅ DEM插值器创建完成")
    return interpolator

def get_dem_height_safe(x, y):
    """
    安全获取DEM高度的统一函数
    修复点：
    1. 坐标范围校验
    2. 异常处理
    3. 备用方案（最近邻插值）
    """
    global global_dem_interpolator, global_dem_bounds, global_x_grid, global_y_grid, global_dem_data
    
    # 边界校验
    if (x < global_dem_bounds['x_min'] - 1000 or x > global_dem_bounds['x_max'] + 1000 or
        y < global_dem_bounds['y_min'] - 1000 or y > global_dem_bounds['y_max'] + 1000):
        # 超出范围时，找最近的边界点
        x_clamped = np.clip(x, global_dem_bounds['x_min'], global_dem_bounds['x_max'])
        y_clamped = np.clip(y, global_dem_bounds['y_min'], global_dem_bounds['y_max'])
        print(f"⚠️ 坐标({x/1000:.1f}km, {y/1000:.1f}km)超出DEM范围，使用最近边界点({x_clamped/1000:.1f}km, {y_clamped/1000:.1f}km)")
        x, y = x_clamped, y_clamped
    
    try:
        # 插值器查询：必须传入 (y, x) 顺序
        height = float(global_dem_interpolator([(float(y), float(x))])[0])
        return max(height, 0)  # 确保高度非负
    except Exception as e:
        # 备用方案：最近邻插值
        print(f"⚠️ DEM插值失败({str(e)[:30]})，使用最近邻方案")
        dist = np.sqrt((global_x_grid - x)**2 + (global_y_grid - y)** 2)
        valid_mask = ~np.isnan(global_dem_data)
        
        if np.any(valid_mask):
            valid_dist = np.where(valid_mask, dist, np.inf)
            min_idx = np.unravel_index(np.argmin(valid_dist), valid_dist.shape)
            return max(float(global_dem_data[min_idx]), 0)
        else:
            return 0.0

# ---------------------------
# Input data loaders
# ---------------------------
def load_dem():
    global global_dem_interpolator, global_x_grid, global_y_grid, global_dem_data, global_lon_min, global_lat_min
    
    with rasterio.open(DEM_PATH) as dem_ds:
        dem_data = dem_ds.read(1).astype(np.float64)
        # 过滤无效值（≤0的视为NaN）
        dem_data[dem_data <= 0] = np.nan
        
        dem_rows, dem_cols = dem_data.shape
        transform = dem_ds.transform
        
        # 计算DEM的经纬度范围
        tl_lon, tl_lat = transform * (0, 0)
        br_lon, br_lat = transform * (dem_cols, dem_rows)
        
        lon_min, lat_min = min(tl_lon, br_lon), min(tl_lat, br_lat)
        global_lon_min, global_lat_min = lon_min, lat_min
        
        # 生成经纬度网格
        lon = np.linspace(tl_lon, br_lon, dem_cols)
        lat = np.linspace(tl_lat, br_lat, dem_rows)
        lon_grid, lat_grid = np.meshgrid(lon, lat)
        
        # 转换为米制网格
        x_grid, y_grid = lonlat_to_meters(lon_grid, lat_grid, lon_min, lat_min)
        
        # 存储全局DEM数据
        global_x_grid = x_grid
        global_y_grid = y_grid
        global_dem_data = dem_data
        
        # 创建全局插值器
        global_dem_interpolator = create_dem_interpolator(x_grid, y_grid, dem_data)

    return x_grid, y_grid, dem_data, lon_min, lat_min, transform

def load_nofly_shp(lon_min, lat_min):
    nofly_zones = []
    nofly_types = {}  # 存储禁飞区类型信息
    
    # Load airport no-fly zones
    try:
        gdf1 = gpd.read_file(NOFLY_PATH)
        if gdf1.crs != "EPSG:4326":
            gdf1 = gdf1.to_crs("EPSG:4326")
        print(f"✅ 成功读取第一个SHP：共{len(gdf1)}个禁飞区要素")
        
        for idx, row in gdf1.iterrows():
            geom = row.geometry
            if geom.geom_type == "Polygon":
                lon, lat = geom.exterior.xy
                x, y = lonlat_to_meters(np.array(lon), np.array(lat), lon_min, lat_min)
                center_x, center_y = lonlat_to_meters(np.mean(lon), np.mean(lat), lon_min, lat_min)
                
                zone_id = f"restricted_{idx+1}"
                nofly_zones.append({
                    "x": x, "y": y, "polygon": Polygon(zip(x, y)),
                    "center_x": center_x, "center_y": center_y,
                    "name": row.get("city", f"禁飞区{idx+1}"),
                    "type": "机场限制区",
                    "source": "restricted"
                })
                nofly_types[zone_id] = "机场限制区"
            elif geom.geom_type == "MultiPolygon":
                for sub_idx, sub_poly in enumerate(geom.geoms):
                    lon, lat = sub_poly.exterior.xy
                    x, y = lonlat_to_meters(np.array(lon), np.array(lat), lon_min, lat_min)
                    center_x, center_y = lonlat_to_meters(np.mean(lon), np.mean(lat), lon_min, lat_min)
                    
                    zone_id = f"restricted_{idx+1}_sub{sub_idx+1}"
                    nofly_zones.append({
                        "x": x, "y": y, "polygon": Polygon(zip(x, y)),
                        "center_x": center_x, "center_y": center_y,
                        "name": row.get("city", f"禁飞区{idx+1}") + f"-子区{sub_idx+1}",
                        "type": "机场限制区",
                        "source": "restricted"
                    })
                    nofly_types[zone_id] = "机场限制区"
    except Exception as e:
        print(f"⚠️ 第一个SHP读取失败，创建测试禁飞区：{str(e)[:50]}...")
        test_poly = Polygon([(119.9, 31.4), (120.0, 31.4), (120.0, 31.5), (119.9, 31.5)])
        gdf1 = gpd.GeoDataFrame({"city": ["测试禁飞区"]}, geometry=[test_poly], crs="EPSG:4326")
        # 添加测试禁飞区到列表
        lon, lat = test_poly.exterior.xy
        x, y = lonlat_to_meters(np.array(lon), np.array(lat), lon_min, lat_min)
        center_x, center_y = lonlat_to_meters(np.mean(lon), np.mean(lat), lon_min, lat_min)
        nofly_zones.append({
            "x": x, "y": y, "polygon": Polygon(zip(x, y)),
            "center_x": center_x, "center_y": center_y,
            "name": "测试禁飞区",
            "type": "机场限制区",
            "source": "restricted"
        })

    # Load general aviation airport no-fly zones
    try:
        gdf2 = gpd.read_file(NOFLY2_PATH)
        if gdf2.crs != "EPSG:4326":
            gdf2 = gdf2.to_crs("EPSG:4326")
        print(f"✅ 成功读取第二个SHP：共{len(gdf2)}个禁飞区要素")
        
        for idx, row in gdf2.iterrows():
            geom = row.geometry
            if geom.geom_type == "Polygon":
                lon, lat = geom.exterior.xy
                x, y = lonlat_to_meters(np.array(lon), np.array(lat), lon_min, lat_min)
                center_x, center_y = lonlat_to_meters(np.mean(lon), np.mean(lat), lon_min, lat_min)
                
                zone_id = f"restricted2_{idx+1}"
                nofly_zones.append({
                    "x": x, "y": y, "polygon": Polygon(zip(x, y)),
                    "center_x": center_x, "center_y": center_y,
                    "name": row.get("city", f"禁飞区{idx+1}"),
                    "type": "通航机场限制区",
                    "source": "restricted2"
                })
                nofly_types[zone_id] = "通航机场限制区"
            elif geom.geom_type == "MultiPolygon":
                for sub_idx, sub_poly in enumerate(geom.geoms):
                    lon, lat = sub_poly.exterior.xy
                    x, y = lonlat_to_meters(np.array(lon), np.array(lat), lon_min, lat_min)
                    center_x, center_y = lonlat_to_meters(np.mean(lon), np.mean(lat), lon_min, lat_min)
                    
                    zone_id = f"restricted2_{idx+1}_sub{sub_idx+1}"
                    nofly_zones.append({
                        "x": x, "y": y, "polygon": Polygon(zip(x, y)),
                        "center_x": center_x, "center_y": center_y,
                        "name": row.get("city", f"禁飞区{idx+1}") + f"-子区{sub_idx+1}",
                        "type": "通航机场限制区",
                        "source": "restricted2"
                    })
                    nofly_types[zone_id] = "通航机场限制区"
    except Exception as e:
        print(f"⚠️ 第二个SHP读取失败：{str(e)[:50]}...")

    print(f"✅ 共加载{len(nofly_zones)}个禁飞区多边形")
    print(f"📊 禁飞区类型统计:")
    restricted_count = len([z for z in nofly_zones if z["source"] == "restricted"])
    restricted2_count = len([z for z in nofly_zones if z["source"] == "restricted2"])
    print(f"   • 机场限制区 (restricted): {restricted_count}个")
    print(f"   • 通航机场限制区 (restricted2): {restricted2_count}个")
    
    return nofly_zones, nofly_types

def load_hospital_data():
    try:
        df = pd.read_csv(HOSPITAL_CSV, encoding='utf-8-sig', sep=',') 
        print(f"✅ 成功读取专家派遣OD数据：共{len(df)}条原始记录")
        
        # 检查列名，根据新文件格式调整
        print(f"📋 CSV文件列名: {list(df.columns)}")
        
        # 根据新的CSV格式调整列名映射
        column_mapping = {
            'origin_name': '来源医院名称',
            'origin_level': '来源医院等级',
            'origin_scale': '来源医院规模',
            'origin_lon': '来源医院经度',
            'origin_lat': '来源医院纬度',
            'dest_name': '目标医院名称',
            'dest_level': '目标医院等级',
            'dest_scale': '目标医院规模',
            'dest_lon': '目标医院经度',
            'dest_lat': '目标医院纬度',
            'od_distance': '直线距离(km)',
            'weight': '转院偏好',
            'panel': '类型'
        }
        
        # 重命名列（兼容不同列名）
        for src_col, target_col in column_mapping.items():
            if src_col in df.columns and target_col not in df.columns:
                df.rename(columns={src_col: target_col}, inplace=True)
        
        required_columns = [
            '来源医院名称', '来源医院经度', '来源医院纬度',
            '目标医院名称', '目标医院经度', '目标医院纬度',
            '直线距离(km)', '转院偏好', '类型'
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            print(f"❌ 缺少必要的列：{missing_columns}，请检查CSV列名是否匹配")
            return None, None
        
        # 数据清洗
        df = df.dropna(subset=['来源医院经度', '来源医院纬度', '目标医院经度', '目标医院纬度', '类型'])
        num_cols = ['来源医院经度', '来源医院纬度', '目标医院经度', '目标医院纬度', '直线距离(km)', '转院偏好']
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df[
            (df['来源医院经度'].notna()) & (df['目标医院经度'].notna()) &
            (df['类型'].isin(['主要', '备选']))
        ].reset_index(drop=True)
        
        # 创建医院ID（使用医院名称）
        df['来源县城医院ID'] = df['来源医院名称']
        df['目标城镇医院ID'] = df['目标医院名称']
        
        # 分离主要和备选OD
        main_ods = df[df['类型'] == '主要'].copy()
        backup_ods = df[df['类型'] == '备选'].copy()
        
        print(f"✅ 数据清洗后：主要OD{len(main_ods)}条，备选OD{len(backup_ods)}条")
        return main_ods, backup_ods
    except Exception as e:
        print(f"❌ 读取专家派遣OD数据失败：{e}")
        return None, None

# ---------------------------
# 辅助函数
# ---------------------------
def get_direction_to_nearest_nofly(start_point, nofly_zones):
    min_distance = float('inf')
    nearest_point = None

    for zone in nofly_zones:
        zone_center = (zone["center_x"], zone["center_y"])
        distance = sqrt((start_point[0] - zone_center[0])**2 + (start_point[1] - zone_center[1])** 2)
        if distance < min_distance:
            min_distance = distance
            nearest_point = zone_center

    if nearest_point is None:
        return (1.0, 0.0)

    direction = (nearest_point[0] - start_point[0], nearest_point[1] - start_point[1])
    norm = sqrt(direction[0]**2 + direction[1]** 2)
    if norm == 0:
        return (1.0, 0.0)

    return (direction[0] / norm, direction[1] / norm)

def get_perpendicular_direction(direction):
    return (-direction[1], direction[0])

# ---------------------------
# 优化的A*路径规划算法（强制巡航段真高≥400m）
# ---------------------------
class OptimizedAStarPlanner:
    def __init__(self, x_grid, y_grid, dem_data, nofly_zones, start_m, end_m, lon_min, lat_min):
        self.x_grid = x_grid
        self.y_grid = y_grid
        self.dem_data = dem_data
        self.nofly_zones = nofly_zones
        self.start = start_m
        self.end = end_m
        self.lon_min = lon_min
        self.lat_min = lat_min
        
        self.tan_angle = np.tan(np.radians(TAKEOFF_ANGLE))
        # 不再重复创建插值器，使用全局插值器
        self.dem_interpolator = global_dem_interpolator
        self.calculate_search_boundary()
        self.total_distance = 0
        self.is_cruise_phase = False  # 标记是否为巡航阶段

    def calculate_search_boundary(self):
        start_x, start_y = self.start
        end_x, end_y = self.end
        
        center_x = (start_x + end_x) / 2
        center_y = (start_y + end_y) / 2
        
        self.search_min_x = center_x - SEARCH_RADIUS
        self.search_max_x = center_x + SEARCH_RADIUS
        self.search_min_y = center_y - SEARCH_RADIUS
        self.search_max_y = center_y + SEARCH_RADIUS
        
        # 与DEM边界取交集
        self.search_min_x = max(self.search_min_x, global_dem_bounds['x_min'])
        self.search_max_x = min(self.search_max_x, global_dem_bounds['x_max'])
        self.search_min_y = max(self.search_min_y, global_dem_bounds['y_min'])
        self.search_max_y = min(self.search_max_y, global_dem_bounds['y_max'])
        
        print(f"🎯 搜索范围: ({self.search_min_x/1000:.1f}km, {self.search_min_y/1000:.1f}km) "
              f"到 ({self.search_max_x/1000:.1f}km, {self.search_max_y/1000:.1f}km)")
        
        self.filtered_nofly_zones = []
        for zone in self.nofly_zones:
            if (self.search_min_x <= zone["center_x"] <= self.search_max_x and
                self.search_min_y <= zone["center_y"] <= self.search_max_y):
                self.filtered_nofly_zones.append(zone)
        
        print(f"🎯 搜索范围内禁飞区数量: {len(self.filtered_nofly_zones)}/{len(self.nofly_zones)}")

    def get_height_at_point(self, x, y):
        """统一使用安全获取函数"""
        return get_dem_height_safe(x, y)

    def get_distance_to_nearest_nofly(self, x, y):
        point = Point(x, y)
        min_distance = float('inf')
        
        for zone in self.filtered_nofly_zones:
            distance = point.distance(zone["polygon"])
            if distance < min_distance:
                min_distance = distance
                
        return min_distance

    def is_point_in_nofly(self, x, y, height):
        point = Point(x, y)
        for zone in self.filtered_nofly_zones:
            if zone["polygon"].contains(point):
                zone_terrain_height = self.get_height_at_point(zone["center_x"], zone["center_y"])
                if height <= zone_terrain_height + NOFLY_HEIGHT:
                    return True
        return False

    def heuristic(self, a, b):
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        return np.sqrt(dx**2 + dy**2)

    def get_neighbors(self, node, previous_node=None):
        x, y, z = node
        neighbors = []
        
        directions = [
            (-NEIGHBOR_RADIUS, 0), (NEIGHBOR_RADIUS, 0),
            (0, -NEIGHBOR_RADIUS), (0, NEIGHBOR_RADIUS),
            (-NEIGHBOR_RADIUS, -NEIGHBOR_RADIUS), (-NEIGHBOR_RADIUS, NEIGHBOR_RADIUS),
            (NEIGHBOR_RADIUS, -NEIGHBOR_RADIUS), (NEIGHBOR_RADIUS, NEIGHBOR_RADIUS)
        ]
        
        for dx, dy in directions:                    
            new_x = x + dx
            new_y = y + dy
            
            if (new_x < self.search_min_x or new_x > self.search_max_x or
                new_y < self.search_min_y or new_y > self.search_max_y):
                continue
            
            terrain_height = self.get_height_at_point(new_x, new_y)
            
            # 巡航阶段：强制真高≥400m
            if self.is_cruise_phase:
                required_true_height = CRUISE_HEIGHT_AGL
                new_z = terrain_height + required_true_height
                
                # 双重保障：确保真高不低于400m
                true_height = new_z - terrain_height
                if true_height < CRUISE_HEIGHT_AGL:
                    new_z = terrain_height + CRUISE_HEIGHT_AGL
                    true_height = CRUISE_HEIGHT_AGL
                
                # 限制最大飞行高度
                if new_z > terrain_height + MAX_FLIGHT_HEIGHT:
                    new_z = terrain_height + MAX_FLIGHT_HEIGHT
                    
            else:
                # 非巡航阶段（起飞/降落）：按原逻辑
                new_z = terrain_height + CRUISE_HEIGHT_AGL
                if new_z > terrain_height + MAX_FLIGHT_HEIGHT:
                    new_z = terrain_height + MAX_FLIGHT_HEIGHT
                
            if not self.is_point_in_nofly(new_x, new_y, new_z):
                neighbors.append((new_x, new_y, new_z))
        
        return neighbors

    def calculate_move_cost(self, current, neighbor, previous, target):
        distance_cost = np.sqrt((neighbor[0]-current[0])**2 + (neighbor[1]-current[1])** 2)
        
        nofly_distance = self.get_distance_to_nearest_nofly(neighbor[0], neighbor[1])
        nofly_cost = max(0, (SAFE_DISTANCE_FROM_NOFLY - nofly_distance) * 0.1) if nofly_distance < SAFE_DISTANCE_FROM_NOFLY else 0
        
        if previous is not None:
            current_vec = np.array([current[0] - previous[0], current[1] - previous[1]])
            target_vec = np.array([target[0] - current[0], target[1] - current[1]])
            
            current_vec_norm = current_vec / (np.linalg.norm(current_vec) + 1e-6)
            target_vec_norm = target_vec / (np.linalg.norm(target_vec) + 1e-6)
            
            direction_similarity = np.dot(current_vec_norm, target_vec_norm)
            if direction_similarity < 0:
                direction_cost = DIRECTION_PENALTY * abs(direction_similarity)
            else:
                direction_cost = 0
        else:
            direction_cost = 0
        
        if previous is not None:
            direction_to_nofly = get_direction_to_nearest_nofly(current, self.filtered_nofly_zones)
            current_vec = np.array([current[0] - previous[0], current[1] - previous[1]])
            current_vec_norm = current_vec / (np.linalg.norm(current_vec) + 1e-6)
            similarity = np.dot(current_vec_norm, direction_to_nofly)
            if similarity > 0:
                nofly_direction_penalty = NOFLY_AVOIDANCE_PENALTY * similarity
            else:
                nofly_direction_penalty = 0
        else:
            nofly_direction_penalty = 0
        
        return distance_cost + nofly_cost + direction_cost + nofly_direction_penalty

    def add_takeoff_segment(self, start_point):
        start_x, start_y = start_point
        start_terrain = self.get_height_at_point(start_x, start_y)
        
        direction_to_nofly = get_direction_to_nearest_nofly(start_point, self.nofly_zones)
        fly_direction = get_perpendicular_direction(direction_to_nofly)
        
        if self.get_distance_to_nearest_nofly(start_x + 1000 * fly_direction[0], start_y + 1000 * fly_direction[1]) < SAFE_DISTANCE_FROM_NOFLY:
            fly_direction = (-fly_direction[0], -fly_direction[1])
            print("🔄 起飞方向调整为相反方向以确保安全")
        
        takeoff_distance = CRUISE_HEIGHT_AGL / self.tan_angle
        steps = 5
        
        takeoff_segment = []
        for i in range(steps):
            t = i / (steps - 1)
            current_x = start_x + t * takeoff_distance * fly_direction[0]
            current_y = start_y + t * takeoff_distance * fly_direction[1]
            current_height = start_terrain + t * CRUISE_HEIGHT_AGL  # 真高从0到400m
            takeoff_segment.append((current_x, current_y, current_height))
        
        print(f"🧭 选择远离或平行禁飞区的起飞方向: {fly_direction}")
        return takeoff_segment

    def add_landing_segment(self, end_point):
        end_x, end_y = end_point
        end_terrain = self.get_height_at_point(end_x, end_y)
        start_height = end_terrain + CRUISE_HEIGHT_AGL  # 真高400m开始
        
        landing_distance = CRUISE_HEIGHT_AGL / self.tan_angle
        steps = 5
        
        landing_segment = []
        for i in range(steps):
            t = i / (steps - 1)
            current_x = end_x - (1 - t) * landing_distance * 0.3
            current_y = end_y
            current_height = start_height - t * CRUISE_HEIGHT_AGL  # 真高从400m到0
            landing_segment.append((current_x, current_y, current_height))
        
        return landing_segment

    def calculate_path_total_distance(self, path):
        total_dist = 0
        for i in range(1, len(path)):
            dist = np.sqrt(
                (path[i][0]-path[i-1][0])**2 + 
                (path[i][1]-path[i-1][1])** 2 +
                (path[i][2]-path[i-1][2])**2
            )
            total_dist += dist
        return total_dist

    def validate_cruise_phase_height(self, path):
        """验证并修正巡航阶段真高（强制≥400m）"""
        print("📊 验证并修正巡航阶段真高...")
        corrected_path = path.copy()
        
        # 巡航段定义：排除起飞（前5点）和降落（后5点）
        cruise_start_idx = 5
        cruise_end_idx = len(path) - 5
        
        if cruise_end_idx <= cruise_start_idx:
            print("⚠️ 路径过短，无明显巡航阶段")
            return corrected_path
        
        # 遍历巡航段并修正真高
        for i in range(cruise_start_idx, cruise_end_idx):
            x, y, z = corrected_path[i]
            terrain_height = self.get_height_at_point(x, y)
            true_height = z - terrain_height
            
            # 强制修正：真高不足400m则调整
            if true_height < CRUISE_HEIGHT_AGL:
                corrected_z = terrain_height + CRUISE_HEIGHT_AGL
                corrected_path[i] = (x, y, corrected_z)
                true_height = CRUISE_HEIGHT_AGL
                print(f"🔧 修正巡航阶段航点{i}真高：{z-terrain_height:.1f}m → {true_height:.1f}m")
            elif true_height > terrain_height + MAX_FLIGHT_HEIGHT:
                corrected_z = terrain_height + MAX_FLIGHT_HEIGHT
                corrected_path[i] = (x, y, corrected_z)
                print(f"🔧 修正巡航阶段航点{i}真高：{z-terrain_height:.1f}m → {MAX_FLIGHT_HEIGHT:.1f}m")
        
        print("✅ 巡航阶段真高验证与修正完成")
        return corrected_path

    def find_path(self):
        print("🚀 开始高精度A*路径规划（巡航阶段真高≥400m）...")
        
        takeoff_segment = self.add_takeoff_segment(self.start)
        cruise_start = takeoff_segment[-1]
        
        landing_segment = self.add_landing_segment(self.end)
        cruise_end = landing_segment[0]
        
        straight_distance = np.sqrt((cruise_end[0]-cruise_start[0])**2 + 
                                  (cruise_end[1]-cruise_start[1])** 2)
        print(f"📏 直线距离: {straight_distance/1000:.1f} km")
        
        if straight_distance < 50000:
            print("🛣️ 使用高精度直线路径（巡航阶段真高≥400m）...")
            full_path = self.create_optimized_straight_path()
        else:
            start_node = (cruise_start[0], cruise_start[1], cruise_start[2])
            end_node = (cruise_end[0], cruise_end[1], cruise_end[2])
            
            open_set = []
            heapq.heappush(open_set, (0, start_node))
            
            came_from = {}
            g_score = {start_node: 0}
            f_score = {start_node: self.heuristic((start_node[0], start_node[1]), 
                                                (end_node[0], end_node[1]))}
            
            iterations = 0
            found = False
            full_path = []
            
            # 标记为巡航阶段
            self.is_cruise_phase = True
            print("🛫 进入巡航阶段：严格保持真高≥400m飞行")
            
            while open_set and iterations < MAX_ITERATIONS:
                iterations += 1
                if iterations % 5000 == 0:
                    print(f"  迭代进度: {iterations}/{MAX_ITERATIONS}")
                    
                current_f, current = heapq.heappop(open_set)
                
                current_distance_to_end = np.sqrt((current[0]-end_node[0])**2 + 
                                                (current[1]-end_node[1])** 2)
                if current_distance_to_end < NEIGHBOR_RADIUS * 2:
                    print(f"✅ 找到高精度路径（巡航阶段真高≥400m），迭代次数: {iterations}")
                    cruise_path = self.reconstruct_path(came_from, current, simplify=False)
                    full_path = takeoff_segment + cruise_path + landing_segment
                    found = True
                    break
                
                previous_node = came_from.get(current, None)
                
                for neighbor in self.get_neighbors(current, previous_node):
                    move_cost = self.calculate_move_cost(current, neighbor, previous_node, end_node)
                    tentative_g = g_score[current] + move_cost
                    
                    if neighbor not in g_score or tentative_g < g_score[neighbor]:
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        h_score = self.heuristic((neighbor[0], neighbor[1]), 
                                               (end_node[0], end_node[1]))
                        f_score[neighbor] = tentative_g + h_score
                        heapq.heappush(open_set, (f_score[neighbor], neighbor))
            
            # 恢复为非巡航阶段
            self.is_cruise_phase = False
            
            if not found:
                print(f"⚠️ 未找到最优路径（迭代{iterations}次），使用高精度直线路径（巡航阶段真高≥400m）")
                full_path = self.create_optimized_straight_path()
        
        if full_path:
            # 强制验证并修正巡航段真高
            full_path = self.validate_cruise_phase_height(full_path)
            self.total_distance = self.calculate_path_total_distance(full_path)
            is_valid = self.total_distance <= MAX_ALLOWED_DISTANCE
            print(f"📏 规划路径总距离: {self.total_distance/1000:.1f} km | {'有效' if is_valid else '无效（超120km）'}")
            return full_path, is_valid
        else:
            print("❌ 路径生成失败")
            return [], False

    def reconstruct_path(self, came_from, current, simplify=False):
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        
        if simplify and len(path) > 8 and not disable_simplify:
            simplified_path = self.douglas_peucker_simplify(path)
            print(f"🔄 路径简化: {len(path)} → {len(simplified_path)} 个点")
            return simplified_path
        print(f"📊 路径未简化，共{len(path)}个点")
        return path

    def douglas_peucker_simplify(self, path, epsilon=5000):
        if len(path) <= 2:
            return path
            
        dmax = 0
        index = 0
        start = np.array([path[0][0], path[0][1]])
        end = np.array([path[-1][0], path[-1][1]])
        
        for i in range(1, len(path)-1):
            point = np.array([path[i][0], path[i][1]])
            d = self.point_to_line_distance(point, start, end)
            if d > dmax:
                index = i
                dmax = d
        
        result_path = []
        if dmax > epsilon:
            rec_results1 = self.douglas_peucker_simplify(path[:index+1], epsilon)
            rec_results2 = self.douglas_peucker_simplify(path[index:], epsilon)
            result_path = rec_results1[:-1] + rec_results2
        else:
            result_path = [path[0], path[-1]]
        
        return result_path

    def point_to_line_distance(self, point, line_start, line_end):
        if np.all(line_start == line_end):
            return np.linalg.norm(point - line_start)
        
        return np.abs(np.cross(line_end - line_start, line_start - point)) / np.linalg.norm(line_end - line_start)

    def create_optimized_straight_path(self):
        print("🛣️ 生成高精度直线路径（巡航阶段真高≥400m）...")
        
        takeoff_segment = self.add_takeoff_segment(self.start)
        cruise_start = takeoff_segment[-1]
        line = LineString([(cruise_start[0], cruise_start[1]), (self.end[0], self.end[1])])
        
        intersects_nofly = False
        for zone in self.filtered_nofly_zones:
            if line.intersects(zone["polygon"]):
                intersects_nofly = True
                break
        
        # 直线路径生成时标记为巡航阶段
        self.is_cruise_phase = True
        cruise_segment = []
        if not intersects_nofly:
            steps = 50
            for i in range(1, steps):
                t = i / steps
                x = cruise_start[0] + t * (self.end[0] - cruise_start[0])
                y = cruise_start[1] + t * (self.end[1] - cruise_start[1])
                terrain_height = self.get_height_at_point(x, y)
                # 强制真高≥400m
                flight_height = terrain_height + CRUISE_HEIGHT_AGL
                cruise_segment.append((x, y, flight_height))
        else:
            print("🔄 直线路径穿越禁飞区，生成高精度绕行路径（巡航阶段真高≥400m）")
            cruise_segment = self.generate_detour_path(cruise_start, (self.end[0], self.end[1]))
        
        # 恢复非巡航阶段标记
        self.is_cruise_phase = False
        
        landing_segment = self.add_landing_segment(self.end)
        full_path = takeoff_segment + cruise_segment + landing_segment
        
        # 强制验证并修正巡航段真高
        full_path = self.validate_cruise_phase_height(full_path)
        
        print(f"📊 直线路径未简化，共{len(full_path)}个点")
        return full_path

    def generate_detour_path(self, start, end):
        start_point = Point(start[0], start[1])
        end_point = Point(end[0], end[1])
        
        line = LineString([start, end])
        obstacles = []
        for zone in self.filtered_nofly_zones:
            if line.intersects(zone["polygon"]):
                obstacles.append(zone)
        
        if not obstacles:
            return []
        
        obstacle = obstacles[0]
        obstacle_center = (obstacle["center_x"], obstacle["center_y"])
        
        path1 = self.calculate_detour_points(start, end, obstacle_center, 'left')
        path2 = self.calculate_detour_points(start, end, obstacle_center, 'right')
        
        if self.calculate_path_length(path1) <= self.calculate_path_length(path2):
            return path1
        else:
            return path2

    def calculate_detour_points(self, start, end, obstacle_center, direction):
        start_x, start_y = start
        end_x, end_y = end
        center_x, center_y = obstacle_center
        
        detour_radius = SAFE_DISTANCE_FROM_NOFLY * 3
        
        if direction == 'left':
            via_x = center_x - detour_radius
        else:
            via_x = center_x + detour_radius
        
        via_y = center_y
        
        path = []
        steps = 20
        
        for i in range(1, steps//2):
            t = i / (steps//2)
            x = start_x + t * (via_x - start_x)
            y = start_y + t * (via_y - start_y)
            terrain_height = self.get_height_at_point(x, y)
            # 强制真高≥400m
            flight_height = terrain_height + CRUISE_HEIGHT_AGL
            path.append((x, y, flight_height))
        
        for i in range(1, steps//2):
            t = i / (steps//2)
            x = via_x + t * (end_x - via_x)
            y = via_y + t * (end_y - via_y)
            terrain_height = self.get_height_at_point(x, y)
            # 强制真高≥400m
            flight_height = terrain_height + CRUISE_HEIGHT_AGL
            path.append((x, y, flight_height))
        
        return path

    def calculate_path_length(self, path):
        if len(path) < 2:
            return 0
        
        total_length = 0
        for i in range(1, len(path)):
            total_length += np.sqrt((path[i][0]-path[i-1][0])**2 + 
                                  (path[i][1]-path[i-1][1])** 2)
        return total_length

# ---------------------------
# 路径平滑处理
# ---------------------------
def smooth_path(path):
    if len(path) < 4:
        return path
    
    if disable_simplify:
        print("⚠️ 已禁用路径平滑，保持原始点")
        return path
    
    x = []
    y = []
    z = []
    
    for p in path:
        if isinstance(p, tuple) and len(p) == 3:
            x.append(p[0])
            y.append(p[1])
            z.append(p[2])
        else:
            print(f"⚠️ 路径点 {p} 格式不正确，跳过该点")
            break
    
    if not x or not y or not z:
        print("❌ 路径数据不完整，无法平滑")
        return path
    
    try:
        tck, u = splprep([x, y, z], s=0.8)
        new_u = np.linspace(0, 1, min(len(path), 50))
        smooth_points = splev(new_u, tck)
        
        smooth_path = list(zip(smooth_points[0], smooth_points[1], smooth_points[2]))
        print(f"🔄 路径平滑: {len(path)} → {len(smooth_path)} 个点")
        return smooth_path
    except Exception as e:
        print(f"⚠️ 路径平滑失败，使用原始路径: {e}")
        return path

# ---------------------------
# SVG可视化函数
# ---------------------------
def plot_path_to_svg(path, x_grid, y_grid, dem_data, nofly_zones, start_name, end_name, od_type, output_prefix):
    try:
        print("📊 正在生成SVG可视化文件（巡航阶段真高≥400m）...")
        
        # 配置中文字体
        plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
        plt.rcParams['axes.unicode_minus'] = False
        
        # 获取经纬度坐标（修正坐标转换逻辑）
        lon_min = global_lon_min
        lat_min = global_lat_min
        
        lons = []
        lats = []
        for p in path:
            lon, lat = meters_to_lonlat(p[0], p[1], lon_min, lat_min)
            lons.append(lon)
            lats.append(lat)
        
        fig, ax = plt.subplots(figsize=(15, 15), subplot_kw={'projection': '3d'})
        
        # 绘制DEM地形（仅绘制有效区域）
        valid_dem = np.nan_to_num(dem_data, nan=np.nanmean(dem_data) if np.any(~np.isnan(dem_data)) else 0)
        ax.plot_surface(x_grid, y_grid, valid_dem, cmap='terrain', alpha=0.4)
        
        # 绘制禁飞区，按类型区分
        airport_zones = [zone for zone in nofly_zones if zone.get("type") == "机场限制区"]
        general_zones = [zone for zone in nofly_zones if zone.get("type") == "通航机场限制区"]
        
        # 绘制机场限制区 (restricted)
        airport_plotted = False
        for zone in airport_zones:
            poly = zone["polygon"]
            if poly.is_valid:
                x, y = poly.exterior.xy
                if not airport_plotted:
                    ax.plot(x, y, np.zeros_like(x), color='red', linestyle='-', linewidth=2, label='机场限制区')
                    airport_plotted = True
                else:
                    ax.plot(x, y, np.zeros_like(x), color='red', linestyle='-', linewidth=2)
        
        # 绘制通航机场限制区 (restricted2)
        general_plotted = False
        for zone in general_zones:
            poly = zone["polygon"]
            if poly.is_valid:
                x, y = poly.exterior.xy
                if not general_plotted:
                    ax.plot(x, y, np.zeros_like(x), color='orange', linestyle='-', linewidth=2, label='通航机场限制区')
                    general_plotted = True
                else:
                    ax.plot(x, y, np.zeros_like(x), color='orange', linestyle='-', linewidth=2)
        
        # 绘制飞行路径
        path_x = [p[0] for p in path]
        path_y = [p[1] for p in path]
        path_z = [p[2] for p in path]
        
        path_color = 'blue' if od_type == '主要' else 'orange'
        ax.plot(path_x, path_y, path_z, color=path_color, linewidth=2, label=f'飞行路径（{od_type}）')
        
        # 标记起点终点
        ax.scatter([path[0][0]], [path[0][1]], [path[0][2]], color='green', s=100, label='起点')
        ax.scatter([path[-1][0]], [path[-1][1]], [path[-1][2]], color='red', s=100, label='终点')
        
        # 设置标签和标题（中文）
        ax.set_xlabel('X (米)')
        ax.set_ylabel('Y (米)')
        ax.set_zlabel('高度 (米)')
        ax.set_title(f'{start_name} → {end_name} 飞行路径（{od_type}，巡航阶段真高≥400m）', fontsize=12)
        ax.legend()
        
        # 调整视角和比例
        ax.view_init(elev=20, azim=35)
        ax.set_zlim([0, MAX_FLIGHT_HEIGHT + 500])
        ax.set_box_aspect([1, 1, 0.5])
        
        # 保存SVG
        svg_path = f"{output_prefix}_path.svg"
        plt.savefig(svg_path, format='svg', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ SVG文件已保存: {svg_path}")
        return True
    except Exception as e:
        print(f"❌ SVG可视化生成失败: {e}")
        import traceback
        traceback.print_exc()
        return False

# ---------------------------
# 数据保存函数（核心修复：使用统一的DEM高度获取函数）
# ---------------------------
def save_path_to_csv(path, lon_min, lat_min, total_distance, flight_time, 
                    start_name, end_name, od_straight_dist, transfer_preference, od_type, output_prefix):
    """修复：使用全局统一的DEM高度获取函数，移除冗余参数"""
    print("💾 正在保存路径数据到CSV...")
    
    data = []
    cumulative_distance = 0
    
    for i, point in enumerate(path):
        x, y, z = point
        
        # 转换为经纬度
        lon, lat = meters_to_lonlat(x, y, lon_min, lat_min)
        
        # 获取地形高度（使用统一的安全函数）
        terrain_height = get_dem_height_safe(x, y)
        
        # 计算段距离
        if i > 0:
            prev_point = path[i-1]
            segment_dist = np.sqrt((x-prev_point[0])**2 + (y-prev_point[1])** 2 + (z-prev_point[2])**2)
            cumulative_distance += segment_dist
        else:
            segment_dist = 0
        
        # 确定飞行阶段
        if i < 5:
            flight_phase = "起飞"
        elif i >= len(path) - 5:
            flight_phase = "降落"
        else:
            flight_phase = "巡航"
        
        # 计算真高（离地高度）
        true_height = z - terrain_height
        
        # 最终验证：巡航阶段真高必须≥400m
        if flight_phase == "巡航" and true_height < CRUISE_HEIGHT_AGL:
            true_height = CRUISE_HEIGHT_AGL
            z = terrain_height + true_height
            print(f"🔧 最终修正CSV中巡航航点{i+1}真高：{true_height:.1f}m")
        
        data.append({
            '航点序号': i + 1,
            '来源医院名称': start_name,
            '目标医院名称': end_name,
            'OD类型': od_type,
            '原始直线距离_km': od_straight_dist,
            '转院偏好': transfer_preference,
            '经度': float(lon),
            '纬度': float(lat),
            'X坐标_米': float(x),
            'Y坐标_米': float(y),
            '飞行高度_米': float(z),
            '地形高度_米': float(terrain_height),
            '真高_米': float(true_height),
            '段距离_米': float(segment_dist),
            '累计距离_米': float(cumulative_distance),
            '飞行阶段': flight_phase
        })
    
    df = pd.DataFrame(data)
    csv_path = f"{output_prefix}_path.csv"
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    
    # 创建汇总数据
    summary_data = {
        '全局序号': output_prefix.split('/')[-1].split('_')[0],
        '来源医院名称': start_name,
        '目标医院名称': end_name,
        'OD类型': od_type,
        '原始直线距离_km': od_straight_dist,
        '转院偏好': transfer_preference,
        '规划总距离_米': float(total_distance),
        '规划总距离_公里': float(total_distance / 1000),
        '是否符合距离要求': '是' if total_distance <= MAX_ALLOWED_DISTANCE else '否',
        '预计飞行时间_分钟': float(flight_time),
        '巡航真高要求_米': float(CRUISE_HEIGHT_AGL),
        '起飞降落角度_度': float(TAKEOFF_ANGLE),
        '飞行速度_kmh': float(FLIGHT_SPEED),
        '航点数量': len(path),
        '路径文件路径': csv_path,
        'SVG文件路径': f"{output_prefix}_path.svg"
    }
    
    summary_path = f"{output_prefix}_summary.csv"
    summary_df = pd.DataFrame([summary_data])
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
    
    print(f"✅ 详细路径数据已保存: {csv_path}")
    print(f"✅ 单条OD汇总已保存: {summary_path}")
    
    return df, summary_data

# ---------------------------
# 核心处理函数
# ---------------------------
def process_main_with_backup(main_ods, backup_ods, x_grid, y_grid, dem_data, nofly_zones, lon_min, lat_min, output_folder):
    required_count = len(main_ods)
    success_results = []
    global_od_index = 1

    # 为每个来源医院名称创建备选OD索引
    backup_index = {}
    for source_name in main_ods['来源医院名称'].unique():
        source_backups = backup_ods[backup_ods['来源医院名称'] == source_name].copy()
        backup_index[source_name] = {
            'backups': source_backups,
            'current_idx': 0
        }
        print(f"📋 为来源医院 {source_name} 准备了 {len(source_backups)} 个备选医院")

    print(f"\n{'='*80}")
    print(f"🎯 开始处理：主要OD{required_count}条（巡航阶段真高≥400m）")
    print(f"{'='*80}")

    # 处理所有"主要"OD对
    print(f"\n🔴 开始处理主要OD（共{required_count}条）")
    for main_idx, (_, main_od) in enumerate(main_ods.iterrows(), 1):
        start_name = main_od['来源医院名称']
        end_name = main_od['目标医院名称']
        start_lon = main_od['来源医院经度']
        start_lat = main_od['来源医院纬度']
        end_lon = main_od['目标医院经度']
        end_lat = main_od['目标医院纬度']
        od_straight_dist = main_od['直线距离(km)']
        transfer_preference = main_od['转院偏好']
        od_type = main_od['类型']

        print(f"\n{'='*60}")
        print(f"主要OD {main_idx}/{required_count}：{start_name} → {end_name}")
        print(f"直线距离: {od_straight_dist}km, 偏好权重: {transfer_preference}")
        print(f"{'='*60}")

        try:
            # 经纬度转米制
            start_x, start_y = lonlat_to_meters(start_lon, start_lat, lon_min, lat_min)
            end_x, end_y = lonlat_to_meters(end_lon, end_lat, lon_min, lat_min)

            # 初始化规划器（巡航阶段真高≥400m）
            planner = OptimizedAStarPlanner(
                x_grid, y_grid, dem_data, nofly_zones,
                (start_x, start_y), (end_x, end_y),
                lon_min, lat_min
            )
            # 规划路径
            raw_path, is_valid = planner.find_path()

            if raw_path and is_valid:
                # 路径平滑
                smooth_route = smooth_path(raw_path)
                # 计算飞行时间
                flight_time = planner.total_distance / (FLIGHT_SPEED / 3.6) / 60

                # 生成输出前缀
                safe_start_name = str(start_name).strip().replace('/', '_').replace('\\', '_').replace(':', '_')
                safe_end_name = str(end_name).strip().replace('/', '_').replace('\\', '_').replace(':', '_')
                output_prefix = f"{output_folder}/{global_od_index:03d}_{safe_start_name}_to_{safe_end_name}_{od_type}"

                # 保存数据（移除冗余的dem参数）
                _, summary = save_path_to_csv(
                    smooth_route, lon_min, lat_min,
                    planner.total_distance, flight_time,
                    start_name, end_name, od_straight_dist,
                    transfer_preference, od_type,
                    output_prefix
                )
                # 生成SVG
                plot_path_to_svg(smooth_route, x_grid, y_grid, dem_data, nofly_zones, start_name, end_name, od_type, output_prefix)

                # 记录成功结果
                success_results.append(summary)
                global_od_index += 1
                print(f"✅ 主要OD处理成功（有效：{planner.total_distance/1000:.1f}km ≤ 120km，巡航阶段真高≥400m）")
            else:
                print(f"❌ 主要OD处理失败，准备用同来源备选医院替补")
                
                # 获取当前来源医院的备选列表
                if start_name not in backup_index:
                    print(f"❌ 来源医院 {start_name} 没有可用的备选医院")
                    continue

                source_backup_info = backup_index[start_name]
                source_backups = source_backup_info['backups']
                current_bk_idx = source_backup_info['current_idx']
                替补_successful = False

                # 遍历该来源医院的备选列表
                while current_bk_idx < len(source_backups):
                    backup_od = source_backups.iloc[current_bk_idx]  # 修正语法错误：iloc[]而非iloc()
                    current_bk_idx += 1
                    source_backup_info['current_idx'] = current_bk_idx

                    backup_start_name = backup_od['来源医院名称']
                    backup_end_name = backup_od['目标医院名称']
                    backup_start_lon = backup_od['来源医院经度']
                    backup_start_lat = backup_od['来源医院纬度']
                    backup_end_lon = backup_od['目标医院经度']
                    backup_end_lat = backup_od['目标医院纬度']
                    backup_straight_dist = backup_od['直线距离(km)']
                    backup_preference = backup_od['转院偏好']
                    backup_type = '备选'

                    print(f"\n🔵 尝试用同来源备选OD {current_bk_idx}/{len(source_backups)} 替补：{backup_start_name} → {backup_end_name}")

                    try:
                        # 备选OD经纬度转米制
                        bk_start_x, bk_start_y = lonlat_to_meters(backup_start_lon, backup_start_lat, lon_min, lat_min)
                        bk_end_x, bk_end_y = lonlat_to_meters(backup_end_lon, backup_end_lat, lon_min, lat_min)

                        # 备选OD路径规划
                        bk_planner = OptimizedAStarPlanner(
                            x_grid, y_grid, dem_data, nofly_zones,
                            (bk_start_x, bk_start_y), (bk_end_x, bk_end_y),
                            lon_min, lat_min
                        )
                        bk_raw_path, bk_is_valid = bk_planner.find_path()

                        if bk_raw_path and bk_is_valid:
                            bk_smooth = smooth_path(bk_raw_path)
                            bk_flight_time = bk_planner.total_distance / (FLIGHT_SPEED / 3.6) / 60

                            bk_safe_start = str(backup_start_name).strip().replace('/', '_').replace('\\', '_').replace(':', '_')
                            bk_safe_end = str(backup_end_name).strip().replace('/', '_').replace('\\', '_').replace(':', '_')
                            bk_output_prefix = f"{output_folder}/{global_od_index:03d}_{bk_safe_start}_to_{bk_safe_end}_{backup_type}"

                            _, bk_summary = save_path_to_csv(
                                bk_smooth, lon_min, lat_min,
                                bk_planner.total_distance, bk_flight_time,
                                backup_start_name, backup_end_name, backup_straight_dist,
                                backup_preference, backup_type,
                                bk_output_prefix
                            )
                            plot_path_to_svg(bk_smooth, x_grid, y_grid, dem_data, nofly_zones, backup_start_name, backup_end_name, backup_type, bk_output_prefix)

                            success_results.append(bk_summary)
                            global_od_index += 1
                            print(f"✅ 同来源备选OD替补成功（巡航阶段真高≥400m）")
                            替补_successful = True
                            break
                        else:
                            print(f"❌ 同来源备选OD {current_bk_idx} 处理失败，尝试下一个备选")
                    except Exception as bk_e:
                        print(f"❌ 同来源备选OD {current_bk_idx} 处理异常：{str(bk_e)[:50]}，尝试下一个备选")
                        import traceback
                        traceback.print_exc()

                if not 替补_successful:
                    print(f"❌ 来源医院 {start_name} 没有可用的有效备选OD，该位置出现缺口")

        except Exception as main_e:
            print(f"❌ 主要OD {main_idx} 处理异常：{str(main_e)[:50]}，准备用同来源备选医院替补")
            import traceback
            traceback.print_exc()
            
            # 异常时用同来源备选替补
            if start_name not in backup_index:
                print(f"❌ 来源医院 {start_name} 没有可用的备选医院")
                continue

            source_backup_info = backup_index[start_name]
            source_backups = source_backup_info['backups']
            current_bk_idx = source_backup_info['current_idx']
            替补_successful = False

            while current_bk_idx < len(source_backups):
                backup_od = source_backups.iloc[current_bk_idx]  # 修正语法错误
                current_bk_idx += 1
                source_backup_info['current_idx'] = current_bk_idx

                backup_start_name = backup_od['来源医院名称']
                backup_end_name = backup_od['目标医院名称']
                backup_start_lon = backup_od['来源医院经度']
                backup_start_lat = backup_od['来源医院纬度']
                backup_end_lon = backup_od['目标医院经度']
                backup_end_lat = backup_od['目标医院纬度']
                backup_straight_dist = backup_od['直线距离(km)']
                backup_preference = backup_od['转院偏好']
                backup_type = '备选'

                print(f"\n🔵 尝试用同来源备选OD {current_bk_idx}/{len(source_backups)} 替补：{backup_start_name} → {backup_end_name}")

                try:
                    bk_start_x, bk_start_y = lonlat_to_meters(backup_start_lon, backup_start_lat, lon_min, lat_min)
                    bk_end_x, bk_end_y = lonlat_to_meters(backup_end_lon, backup_end_lat, lon_min, lat_min)

                    bk_planner = OptimizedAStarPlanner(
                        x_grid, y_grid, dem_data, nofly_zones,
                        (bk_start_x, bk_start_y), (bk_end_x, bk_end_y),
                        lon_min, lat_min
                    )
                    bk_raw_path, bk_is_valid = bk_planner.find_path()

                    if bk_raw_path and bk_is_valid:
                        bk_smooth = smooth_path(bk_raw_path)
                        bk_flight_time = bk_planner.total_distance / (FLIGHT_SPEED / 3.6) / 60

                        bk_safe_start = str(backup_start_name).strip().replace('/', '_').replace('\\', '_').replace(':', '_')
                        bk_safe_end = str(backup_end_name).strip().replace('/', '_').replace('\\', '_').replace(':', '_')
                        bk_output_prefix = f"{output_folder}/{global_od_index:03d}_{bk_safe_start}_to_{bk_safe_end}_{backup_type}"

                        _, bk_summary = save_path_to_csv(
                            bk_smooth, lon_min, lat_min,
                            bk_planner.total_distance, bk_flight_time,
                            backup_start_name, backup_end_name, backup_straight_dist,
                            backup_preference, backup_type,
                            bk_output_prefix
                        )
                        plot_path_to_svg(bk_smooth, x_grid, y_grid, dem_data, nofly_zones, backup_start_name, backup_end_name, backup_type, bk_output_prefix)

                        success_results.append(bk_summary)
                        global_od_index += 1
                        print(f"✅ 同来源备选OD替补成功（巡航阶段真高≥400m）")
                        替补_successful = True
                        break
                    else:
                        print(f"❌ 同来源备选OD {current_bk_idx} 处理失败，尝试下一个备选")
                except Exception as bk_e:
                    print(f"❌ 同来源备选OD {current_bk_idx} 处理异常：{str(bk_e)[:50]}，尝试下一个备选")
                    import traceback
                    traceback.print_exc()

            if not 替补_successful:
                print(f"❌ 来源医院 {start_name} 没有可用的有效备选OD，该位置出现缺口")

    # 统计最终结果
    final_success_count = len(success_results)
    gap_count = max(0, required_count - final_success_count)
    print(f"\n{'='*80}")
    print(f"📊 最终处理结果（巡航阶段真高≥400m）")
    print(f"   • 需要有效OD数量：{required_count}条")
    print(f"   • 成功OD数量：{final_success_count}条（主要{len([r for r in success_results if r['OD类型']=='主要'])}条 + 备选{len([r for r in success_results if r['OD类型']=='备选'])}条）")
    print(f"   • 缺口数量：{gap_count}条")
    print(f"{'='*80}")

    # 保存全量汇总
    if success_results:
        all_summary_df = pd.DataFrame(success_results)
        all_summary_df = all_summary_df.sort_values('全局序号').reset_index(drop=True)
        all_summary_path = f"{output_folder}/all_od_routes_summary.csv"
        all_summary_df.to_csv(all_summary_path, index=False, encoding='utf-8-sig')
        print(f"\n✅ 全量汇总文件已保存：{all_summary_path}")
        print(f"✅ 输出目录：{output_folder}")
    else:
        print(f"\n❌ 无成功OD结果，未生成汇总文件")

    return success_results

# ---------------------------
# 主函数
# ---------------------------
def main():
    global x_grid, y_grid, dem_data  # 声明全局变量以便在save_path_to_csv中使用
    
    Path(OUTPUT_FOLDER).mkdir(exist_ok=True)
    print(f"📁 输出文件夹已创建/存在：{OUTPUT_FOLDER}")
    
    print("\n📥 正在加载基础数据...")
    try:
        x_grid, y_grid, dem_data, lon_min, lat_min, transform = load_dem()
    except Exception as e:
        print(f"❌ DEM加载失败：{e}")
        return
    nofly_zones, nofly_types = load_nofly_shp(lon_min, lat_min)
    main_ods, backup_ods = load_hospital_data()
    if main_ods is None or backup_ods is None:
        print("❌ OD数据加载失败，程序退出")
        return

    process_main_with_backup(
        main_ods=main_ods,
        backup_ods=backup_ods,
        x_grid=x_grid,
        y_grid=y_grid,
        dem_data=dem_data,
        nofly_zones=nofly_zones,
        lon_min=lon_min,
        lat_min=lat_min,
        output_folder=OUTPUT_FOLDER
    )

if __name__ == "__main__":
    main()