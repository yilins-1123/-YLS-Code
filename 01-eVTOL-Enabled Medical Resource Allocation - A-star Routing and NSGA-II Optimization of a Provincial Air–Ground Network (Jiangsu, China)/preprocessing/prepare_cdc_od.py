import csv
import os
import math

# ---------------------- 核心工具函数 ----------------------
def haversine_distance(lon1, lat1, lon2, lat2):
    """
    计算两点经纬度的球面距离（Haversine公式），返回公里数（保留2位小数）
    :param lon1/lat1: 起点经纬度（WGS84）
    :param lon2/lat2: 终点经纬度（WGS84）
    :return: 两点距离（km）
    """
    # 经纬度转弧度（处理空值/非数值）
    try:
        lon1, lat1, lon2, lat2 = map(math.radians, [float(lon1), float(lat1), float(lon2), float(lat2)])
    except (ValueError, TypeError):
        return None  # 坐标异常返回None
    # 地球半径（km）
    R = 6371.0
    # 差值计算
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    # Haversine公式核心
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    distance = R * c
    return round(distance, 2)

def read_csv(file_path, encoding_list=['utf-8-sig', 'utf-8', 'gbk']):
    """
    读取CSV文件（适应实际列名），返回字典列表
    注意：使用utf-8-sig处理BOM字符
    :param file_path: CSV路径
    :return: 字典列表（key为列名，value为字段值）
    """
    for encoding in encoding_list:
        try:
            with open(file_path, 'r', encoding=encoding, newline='') as f:
                # 尝试读取文件内容进行检查
                content = f.read()
                if not content.strip():
                    print(f"⚠️  {file_path} 文件为空")
                    return []
                
                # 重置文件指针并重新读取
                f.seek(0)
                
                # 尝试多种分隔符
                try:
                    reader = csv.DictReader(f)
                except:
                    print(f"尝试使用其他分隔符读取 {file_path}")
                    f.seek(0)
                    content = f.read()
                    # 尝试分号分隔符
                    if ';' in content and ',' in content and content.count(';') > content.count(','):
                        f.seek(0)
                        reader = csv.DictReader(f, delimiter=';')
                    else:
                        # 默认使用逗号
                        f.seek(0)
                        reader = csv.DictReader(f)
                
                # 获取实际列名并清理BOM字符
                fieldnames = reader.fieldnames
                if fieldnames is None:
                    print(f"❌ {file_path} 文件无列名")
                    return []
                
                # 清理列名中的BOM字符和空白
                cleaned_fieldnames = []
                for field in fieldnames:
                    cleaned_field = field.strip()
                    # 移除BOM字符（\ufeff）
                    if cleaned_field.startswith('\ufeff'):
                        cleaned_field = cleaned_field.replace('\ufeff', '')
                    cleaned_fieldnames.append(cleaned_field)
                
                print(f"📋 {file_path} 原始列名：{fieldnames}")
                print(f"📋 {file_path} 清理后列名：{cleaned_fieldnames}")
                
                # 设置清理后的列名
                reader.fieldnames = cleaned_fieldnames
                
                # 读取数据
                data = []
                row_count = 0
                for row in reader:
                    row_count += 1
                    # 检查name字段是否为空
                    name = row.get('name', '')
                    if not name or not str(name).strip():
                        print(f"⚠️  {file_path} 第{row_count}行name字段为空，跳过")
                        continue
                    
                    # 清理行数据中的空白
                    cleaned_row = {}
                    for key, value in row.items():
                        if isinstance(value, str):
                            cleaned_row[key] = value.strip()
                        else:
                            cleaned_row[key] = value
                    
                    data.append(cleaned_row)
                
                print(f"📥 {file_path} 成功读取 {len(data)} 条记录（共处理{row_count}行）")
                
                # 显示前几条数据用于调试
                if len(data) > 0:
                    print(f"📝 {file_path} 前3条记录示例：")
                    for i in range(min(3, len(data))):
                        print(f"   第{i+1}条: {data[i]}")
                
                return data
        except FileNotFoundError:
            print(f"❌ 未找到文件：{file_path}")
            return []
        except UnicodeDecodeError as e:
            print(f"❌ {file_path} 编码{encoding}不兼容：{e}")
            continue
        except Exception as e:
            print(f"❌ 读取{file_path}时出错：{e}")
            return []
    print(f"❌ {file_path} 所有编码尝试失败")
    return []

# ---------------------- 核心业务逻辑 ----------------------
def generate_vaccine_od():
    """
    生成疫苗分发OD对：
    0. 省疾控（location=3）→ 市疾控（location=2），距离40-120km
    1. 市疾控（location=2）→ 区疾控（同city+location=1），距离40-120km
    2. 区疾控（location=1）→ 社区/乡镇卫生院（同district），距离40-120km
    """
    # 1. 读取所有数据源
    print("📥 读取数据源...")
    cdc_data = read_csv("疾控中心.csv")  # 疾控中心数据
    community_data = read_csv("社区卫生服务中心.csv")  # 社区卫生服务中心
    township_data = read_csv("乡镇卫生院.csv")  # 乡镇卫生院
    
    # 如果读取失败，尝试直接读取文件内容
    if not cdc_data:
        print("\n⚠️ 尝试直接查看疾控中心.csv内容...")
        try:
            with open("疾控中心.csv", 'r', encoding='utf-8-sig') as f:
                lines = f.readlines()
                print(f"文件总行数：{len(lines)}")
                print("前5行内容：")
                for i in range(min(5, len(lines))):
                    print(f"  第{i+1}行: {lines[i].strip()}")
        except Exception as e:
            print(f"无法读取文件：{e}")
    
    # 合并社区+乡镇卫生院数据
    hospital_data = community_data + township_data

    if not cdc_data:
        print("❌ 疾控中心数据为空，终止程序")
        return
    
    if not hospital_data:
        print("⚠️  社区/乡镇卫生院数据为空，仅处理疾控中心间分发")

    # 2. 定义输出列名（严格匹配要求）
    od_header = [
        "origin_name", "origin_level", "origin_scale", "origin_lon", "origin_lat",
        "dest_name", "dest_level", "dest_scale", "dest_lon", "dest_lat",
        "od_distance", "panel"
    ]
    od_result = []

    # ===================== 步骤0：省疾控（location=3）→ 市疾控（location=2） =====================
    print("\n🔄 处理：省疾控 → 市疾控...")
    # 筛选省疾控（location=3）
    province_cdc_list = [row for row in cdc_data if str(row.get("location", "")).strip() == "3"]
    # 筛选市疾控（location=2）
    city_cdc_list = [row for row in cdc_data if str(row.get("location", "")).strip() == "2"]
    
    print(f"  找到省疾控数量：{len(province_cdc_list)}")
    print(f"  找到市疾控数量：{len(city_cdc_list)}")
    
    # 显示location字段的所有值（新增省疾控的展示）
    location_values = set()
    for row in cdc_data:
        location = str(row.get("location", "")).strip()
        if location:
            location_values.add(location)
    print(f"  location字段所有值：{list(location_values)}")

    if not province_cdc_list:
        print("⚠️  未找到location=3的省疾控数据")
    else:
        for province_cdc in province_cdc_list:
            # 提取省疾控核心信息
            origin_name = province_cdc.get("name", "").strip()
            origin_province = province_cdc.get("province", "").strip() or "江苏省"  # 默认江苏省
            origin_level = province_cdc.get("level", "").strip()
            origin_scale = province_cdc.get("scale", "").strip()
            origin_lon = province_cdc.get("lon", "").strip()
            origin_lat = province_cdc.get("lat", "").strip()

            print(f"\n处理省疾控: {origin_name}, 省份: {origin_province}, 坐标: {origin_lon}, {origin_lat}")

            # 跳过空坐标/空省份
            if not origin_province:
                print(f"⚠️  跳过省疾控 {origin_name}：省份为空")
                continue
            if not origin_lon or not origin_lat:
                print(f"⚠️  跳过省疾控 {origin_name}：坐标为空")
                continue

            # 匹配同省份的市疾控（江苏省内的市疾控）
            matched_count = 0
            for city_cdc in city_cdc_list:
                dest_province = city_cdc.get("province", "").strip() or "江苏省"  # 默认江苏省
                if dest_province != origin_province:
                    continue  # 仅匹配同省份的市疾控

                # 提取市疾控核心信息
                dest_name = city_cdc.get("name", "").strip()
                dest_level = city_cdc.get("level", "").strip()
                dest_scale = city_cdc.get("scale", "").strip()
                dest_lon = city_cdc.get("lon", "").strip()
                dest_lat = city_cdc.get("lat", "").strip()

                # 跳过空坐标
                if not dest_lon or not dest_lat:
                    print(f"⚠️  跳过市疾控 {dest_name}：坐标为空")
                    continue

                print(f"  匹配到市疾控: {dest_name}, 坐标: {dest_lon}, {dest_lat}")

                # 计算距离
                distance = haversine_distance(origin_lon, origin_lat, dest_lon, dest_lat)
                if distance is None:
                    print(f"⚠️  跳过OD {origin_name}→{dest_name}：坐标格式错误")
                    continue

                print(f"  计算距离: {distance}km")

                # 筛选40-120km
                if 40 <= distance <= 120:
                    od_result.append({
                        "origin_name": origin_name,
                        "origin_level": origin_level,
                        "origin_scale": origin_scale,
                        "origin_lon": origin_lon,
                        "origin_lat": origin_lat,
                        "dest_name": dest_name,
                        "dest_level": dest_level,
                        "dest_scale": dest_scale,
                        "dest_lon": dest_lon,
                        "dest_lat": dest_lat,
                        "od_distance": distance,
                        "panel": "省疾控分发"  # 新增panel标注
                    })
                    matched_count += 1
                    print(f"✅ 保留OD：{origin_name} → {dest_name}（距离：{distance}km）")
                else:
                    print(f"❌ 过滤OD：{origin_name} → {dest_name}（距离：{distance}km，超出40-120km）")
            
            if matched_count == 0 and len(city_cdc_list) > 0:
                print(f"ℹ️  省疾控 {origin_name} 未匹配到同省份的市疾控或距离不符合要求")

    # ===================== 步骤1：市疾控（location=2）→ 区疾控（同city+location=1） =====================
    print("\n🔄 处理：市疾控 → 区疾控...")
    # 重新筛选市疾控（避免变量覆盖）
    city_cdc_list_step1 = [row for row in cdc_data if str(row.get("location", "")).strip() == "2"]
    # 筛选区疾控（location=1）
    district_cdc_list = [row for row in cdc_data if str(row.get("location", "")).strip() == "1"]
    
    print(f"  找到市疾控数量：{len(city_cdc_list_step1)}")
    print(f"  找到区疾控数量：{len(district_cdc_list)}")

    if not city_cdc_list_step1:
        print("⚠️  未找到location=2的市疾控数据")
    else:
        for city_cdc in city_cdc_list_step1:
            # 提取市疾控核心信息
            origin_name = city_cdc.get("name", "").strip()
            origin_city = city_cdc.get("city", "").strip()
            
            # 处理疾控中心的level和scale字段
            origin_level = city_cdc.get("level", "").strip()
            origin_scale = city_cdc.get("scale", "").strip()
                
            origin_lon = city_cdc.get("lon", "").strip()
            origin_lat = city_cdc.get("lat", "").strip()

            print(f"\n处理市疾控: {origin_name}, 城市: {origin_city}, 坐标: {origin_lon}, {origin_lat}")

            # 跳过空坐标/空城市
            if not origin_city:
                print(f"⚠️  跳过市疾控 {origin_name}：城市为空")
                continue
            if not origin_lon or not origin_lat:
                print(f"⚠️  跳过市疾控 {origin_name}：坐标为空")
                continue

            # 匹配同城市的区疾控
            matched_count = 0
            for district_cdc in district_cdc_list:
                dest_city = district_cdc.get("city", "").strip()
                if dest_city != origin_city:
                    continue  # 仅匹配同市的区疾控

                # 提取区疾控核心信息
                dest_name = district_cdc.get("name", "").strip()
                
                # 处理疾控中心的level和scale字段
                dest_level = district_cdc.get("level", "").strip()
                dest_scale = district_cdc.get("scale", "").strip()
                    
                dest_lon = district_cdc.get("lon", "").strip()
                dest_lat = district_cdc.get("lat", "").strip()

                # 跳过空坐标
                if not dest_lon or not dest_lat:
                    print(f"⚠️  跳过区疾控 {dest_name}：坐标为空")
                    continue

                print(f"  匹配到区疾控: {dest_name}, 坐标: {dest_lon}, {dest_lat}")

                # 计算距离
                distance = haversine_distance(origin_lon, origin_lat, dest_lon, dest_lat)
                if distance is None:
                    print(f"⚠️  跳过OD {origin_name}→{dest_name}：坐标格式错误")
                    continue

                print(f"  计算距离: {distance}km")

                # 筛选40-120km
                if 40 <= distance <= 120:
                    od_result.append({
                        "origin_name": origin_name,
                        "origin_level": origin_level,
                        "origin_scale": origin_scale,
                        "origin_lon": origin_lon,
                        "origin_lat": origin_lat,
                        "dest_name": dest_name,
                        "dest_level": dest_level,
                        "dest_scale": dest_scale,
                        "dest_lon": dest_lon,
                        "dest_lat": dest_lat,
                        "od_distance": distance,
                        "panel": "市疾控分发"
                    })
                    matched_count += 1
                    print(f"✅ 保留OD：{origin_name} → {dest_name}（距离：{distance}km）")
                else:
                    print(f"❌ 过滤OD：{origin_name} → {dest_name}（距离：{distance}km，超出40-120km）")
            
            if matched_count == 0 and len(district_cdc_list) > 0:
                print(f"ℹ️  市疾控 {origin_name} 未匹配到同城市的区疾控或距离不符合要求")

    # ===================== 步骤2：区疾控（location=1）→ 社区/乡镇卫生院（同district） =====================
    print("\n🔄 处理：区疾控 → 社区/乡镇卫生院...")
    if not district_cdc_list:
        print("⚠️  未找到location=1的区疾控数据")
    elif not hospital_data:
        print("⚠️  社区/乡镇卫生院数据为空，跳过此步骤")
    else:
        for district_cdc in district_cdc_list:
            # 提取区疾控核心信息
            origin_name = district_cdc.get("name", "").strip()
            origin_district = district_cdc.get("district", "").strip()
            
            # 处理疾控中心的level和scale字段
            origin_level = district_cdc.get("level", "").strip()
            origin_scale = district_cdc.get("scale", "").strip()
                
            origin_lon = district_cdc.get("lon", "").strip()
            origin_lat = district_cdc.get("lat", "").strip()

            print(f"\n处理区疾控: {origin_name}, 区县: {origin_district}, 坐标: {origin_lon}, {origin_lat}")

            # 跳过空坐标/空区县
            if not origin_district:
                print(f"⚠️  跳过区疾控 {origin_name}：区县为空")
                continue
            if not origin_lon or not origin_lat:
                print(f"⚠️  跳过区疾控 {origin_name}：坐标为空")
                continue

            # 匹配同区县的社区/乡镇卫生院
            matched_count = 0
            for hospital in hospital_data:
                dest_district = hospital.get("district", "").strip()
                if dest_district != origin_district:
                    continue  # 仅匹配同区县的医院

                # 提取医院核心信息
                dest_name = hospital.get("name", "").strip()
                dest_level = hospital.get("level", "").strip()
                dest_scale = hospital.get("scale", "").strip()
                dest_lon = hospital.get("lon", "").strip()
                dest_lat = hospital.get("lat", "").strip()

                # 跳过空坐标
                if not dest_lon or not dest_lat:
                    print(f"⚠️  跳过医院 {dest_name}：坐标为空")
                    continue

                print(f"  匹配到医院: {dest_name}, 坐标: {dest_lon}, {dest_lat}")

                # 计算距离
                distance = haversine_distance(origin_lon, origin_lat, dest_lon, dest_lat)
                if distance is None:
                    print(f"⚠️  跳过OD {origin_name}→{dest_name}：坐标格式错误")
                    continue

                print(f"  计算距离: {distance}km")

                # 筛选40-120km
                if 40 <= distance <= 120:
                    od_result.append({
                        "origin_name": origin_name,
                        "origin_level": origin_level,
                        "origin_scale": origin_scale,
                        "origin_lon": origin_lon,
                        "origin_lat": origin_lat,
                        "dest_name": dest_name,
                        "dest_level": dest_level,
                        "dest_scale": dest_scale,
                        "dest_lon": dest_lon,
                        "dest_lat": dest_lat,
                        "od_distance": distance,
                        "panel": "区疾控分发"
                    })
                    matched_count += 1
                    print(f"✅ 保留OD：{origin_name} → {dest_name}（距离：{distance}km）")
                else:
                    print(f"❌ 过滤OD：{origin_name} → {dest_name}（距离：{distance}km，超出40-120km）")
            
            if matched_count == 0 and len(hospital_data) > 0:
                print(f"ℹ️  区疾控 {origin_name} 未匹配到同区县的医院或距离不符合要求")

    # 3. 写入OD结果到CSV（UTF8-SIG编码，Excel打开无乱码）
    output_file = "疫苗分发OD对列表.csv"
    with open(output_file, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=od_header)
        writer.writeheader()
        writer.writerows(od_result)

    # 输出统计信息
    print("\n" + "="*50)
    print("📊 处理完成！")
    print("="*50)
    print(f"📄 输出文件：{os.path.abspath(output_file)}")
    print(f"📈 有效OD对总数：{len(od_result)}")
    
    # 统计各类OD对数量（新增省疾控分发统计）
    province_cdc_count = len([od for od in od_result if od['panel'] == '省疾控分发'])
    city_cdc_count = len([od for od in od_result if od['panel'] == '市疾控分发'])
    district_cdc_count = len([od for od in od_result if od['panel'] == '区疾控分发'])
    
    print(f"   - 省疾控分发OD对：{province_cdc_count}")
    print(f"   - 市疾控分发OD对：{city_cdc_count}")
    print(f"   - 区疾控分发OD对：{district_cdc_count}")
    
    if len(od_result) == 0:
        print("\n⚠️  警告：未生成任何OD对，可能原因：")
        print("   1. 距离不符合40-120km范围")
        print("   2. 数据中没有匹配的省/市/区关系")
        print("   3. 坐标数据有问题")
        print("   4. 没有符合条件的location字段（1=区疾控，2=市疾控，3=省疾控）")
        
        # 检查数据示例
        print("\n🔍 数据检查：")
        if cdc_data:
            print(f"疾控中心数据第一条：{cdc_data[0]}")
            print(f"疾控中心location字段值示例：{[row.get('location') for row in cdc_data[:5]]}")
        if hospital_data:
            print(f"医院数据第一条：{hospital_data[0]}")

# ---------------------- 执行程序 ----------------------
if __name__ == "__main__":
    # 检查必要文件
    required_files = ["疾控中心.csv", "社区卫生服务中心.csv", "乡镇卫生院.csv"]
    missing_files = [f for f in required_files if not os.path.exists(f)]
    if missing_files:
        print(f"⚠️  缺失文件（部分功能可能不可用）：{', '.join(missing_files)}")
    else:
        print("✅ 所有必要文件都存在")
    
    # 执行OD生成
    generate_vaccine_od()