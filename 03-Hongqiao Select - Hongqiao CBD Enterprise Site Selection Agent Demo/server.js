const imageFolderNames = require('./image-folder-names.json');
/**
 * 虹桥商务区企业选址决策智能体 - 后端服务器
 * 集成DeepSeek API + Function Calling
 */

const express = require('express');
const compression = require('compression');
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { execFile } = require('child_process');
const config = require('./config');

const app = express();
app.use(compression());
const PORT = process.env.PORT || config.PORT || 3000;
const PUBLIC_BASE_URL = config.PUBLIC_BASE_URL;
const ZH_PATH = config.LANG_PATHS.zh;
const EN_PATH = config.LANG_PATHS.en;

// ============ DeepSeek API 配置 ============
// 请在下方填入你的 DeepSeek API Key
const DEEPSEEK_API_KEY = process.env.DEEPSEEK_API_KEY;
const DEEPSEEK_BASE_URL = 'https://api.deepseek.com/v1/chat/completions';
const DEEPSEEK_MODEL = 'deepseek-v4-flash'; // V4-Flash 非思考模式

// ============ 百度搜索配置 (baidusearch) ============
// 使用 Python baidusearch 库，免费、无限制、无需API Key
// 自动检测 Python 路径（兼容 Windows / Linux）
const PYTHON_PATH = process.env.PYTHON_PATH || (process.platform === 'win32' ? 'python' : 'python3');
// Python 备用路径列表（主路径失败时按顺序尝试）
const PYTHON_FALLBACKS = process.platform === 'win32'
  ? ['C:\\Users\\syl13\\AppData\\Roaming\\TRAE SOLO CN\\ModularData\\ai-agent\\vm\\tools\\python\\python.exe']
  : ['/usr/bin/python3', '/usr/local/bin/python3', 'python'];

// ============ 加载数据库 ============
const BASE_DIR = __dirname;

// 加载建筑数据
function loadBuildingsData() {
  const content = fs.readFileSync(
    path.join(BASE_DIR, 'Hongqiao CBD Building Database', 'buildings.data.js'), 'utf8'
  );
  // 提取 var BUILDINGS_DATA = {...}; 中的JSON部分
  const start = content.indexOf('{');
  const end = content.lastIndexOf('}');
  return JSON.parse(content.substring(start, end + 1));
}

// 加载企业数据
function loadEnterpriseData() {
  const content = fs.readFileSync(
    path.join(BASE_DIR, 'Hongqiao CBD Enterprise Database', 'enterprise_data.js'), 'utf8'
  );
  const start = content.indexOf('{');
  const end = content.lastIndexOf('}');
  return JSON.parse(content.substring(start, end + 1));
}

// 加载轨道交通站点数据
function loadStationsData() {
  const content = fs.readFileSync(
    path.join(BASE_DIR, 'Hongqiao CBD Transport Database', 'stations_data.js'), 'utf8'
  );
  const start = content.indexOf('[');
  const end = content.lastIndexOf(']');
  return JSON.parse(content.substring(start, end + 1));
}

// 加载咖啡店数据
function loadCafeData() {
  const content = fs.readFileSync(
    path.join(BASE_DIR, 'Hongqiao CBD POI Database', 'cafe_data.js'), 'utf8'
  );
  const start = content.indexOf('[');
  const end = content.lastIndexOf(']');
  return JSON.parse(content.substring(start, end + 1));
}

// 加载酒店数据
function loadHotelData() {
  const content = fs.readFileSync(
    path.join(BASE_DIR, 'Hongqiao CBD POI Database', 'hotel_data.js'), 'utf8'
  );
  const start = content.indexOf('[');
  const end = content.lastIndexOf(']');
  return JSON.parse(content.substring(start, end + 1));
}

// 加载载体品质评分数据
function loadQualityData() {
  const content = fs.readFileSync(
    path.join(BASE_DIR, 'Hongqiao CBD Unit Layout Database', 'quality_data.js'), 'utf8'
  );
  const start = content.indexOf('{');
  const end = content.lastIndexOf('}');
  return JSON.parse(content.substring(start, end + 1));
}

// 加载商场数据
function loadMallData() {
  const content = fs.readFileSync(
    path.join(BASE_DIR, 'Hongqiao CBD POI Database', 'mall_data.js'), 'utf8'
  );
  const start = content.indexOf('{');
  const end = content.lastIndexOf('}');
  return JSON.parse(content.substring(start, end + 1));
}

const buildingsData = loadBuildingsData();
const enterpriseData = loadEnterpriseData();
const stationsData = loadStationsData();
const cafeData = loadCafeData();
const hotelData = loadHotelData();
const qualityData = loadQualityData();
const mallData = loadMallData();

// 提取办公楼列表
const officeBuildings = buildingsData.features.filter(
  f => f.properties.is_office === 1
);

console.log(`[数据加载] 办公楼: ${officeBuildings.length}栋, 企业项目: ${Object.keys(enterpriseData).length}个, 轨道站点: ${stationsData.length}个, 咖啡店: ${cafeData.length}家, 酒店: ${hotelData.length}家, 商场: ${mallData.features.length}个`);

// ============ Tool 函数定义 ============
const TOOLS = [
  {
    type: 'function',
    function: {
      name: 'list_all_projects',
      description: '列出虹桥商务区核心区所有办公楼项目名称，以及每个项目的楼栋数和入驻企业数。当用户想了解有哪些可选项目时调用。',
      parameters: {
        type: 'object',
        properties: {},
        required: []
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'search_buildings',
      description: '按条件筛选办公楼栋。支持按项目名、最大空置率、最大月租、距地铁站/高铁站/航站楼最大步行时间等条件过滤。返回符合条件的楼栋列表（含项目名、楼栋号、空置率、月租、交通距离等信息）。',
      parameters: {
        type: 'object',
        properties: {
          project_name: {
            type: 'string',
            description: '项目名称（如"中骏广场一期"、"万科中心"），可选'
          },
          max_vacancy_rate: {
            type: 'number',
            description: '最大空置率（百分比，如15表示15%），可选'
          },
          max_rent: {
            type: 'number',
            description: '最大平均月租（元/平方米/月），可选'
          },
          min_rent: {
            type: 'number',
            description: '最小平均月租（元/平方米/月），可选'
          },
          max_subway_distance: {
            type: 'number',
            description: '距最近地铁站最大步行时间（分钟），可选'
          },
          max_train_distance: {
            type: 'number',
            description: '距虹桥火车站最大步行时间（分钟），可选'
          },
          max_terminal_distance: {
            type: 'number',
            description: '距虹桥2号航站楼最大步行时间（分钟），可选'
          },
          min_office_area: {
            type: 'number',
            description: '最小办公面积（平方米），可选'
          }
        },
        required: []
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'get_building_detail',
      description: '获取指定楼栋的详细信息（面积、高度、空置率、月租、交通距离等）。',
      parameters: {
        type: 'object',
        properties: {
          project_name: {
            type: 'string',
            description: '项目名称'
          },
          building_number: {
            type: 'string',
            description: '楼栋号（如"15号楼"）'
          }
        },
        required: ['project_name', 'building_number']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'search_enterprises',
      description: '按条件搜索入驻企业。支持按项目名、企业规模、行业大类等条件过滤。返回企业列表（含企业名、规模、行业、简介等）。',
      parameters: {
        type: 'object',
        properties: {
          project_name: {
            type: 'string',
            description: '项目名称，可选'
          },
          scale: {
            type: 'string',
            description: '企业规模（大型/中型/小型/微型），可选'
          },
          industry: {
            type: 'string',
            description: '国标行业大类（如"金融业"、"制造业"、"信息传输、软件和信息技术服务业"），可选'
          },
          keyword: {
            type: 'string',
            description: '企业名称关键词，可选'
          }
        },
        required: []
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'get_project_summary',
      description: '获取某个项目的综合信息，包括所有楼栋信息（空置率、月租、交通）和入驻企业列表。',
      parameters: {
        type: 'object',
        properties: {
          project_name: {
            type: 'string',
            description: '项目名称'
          }
        },
        required: ['project_name']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'list_all_stations',
      description: '列出虹桥商务区核心区所有轨道交通站点信息，包括站点名称、所属线路、经纬度位置。当用户想了解有哪些轨道交通站点或某条线路有哪些站时调用。',
      parameters: {
        type: 'object',
        properties: {
          line: {
            type: 'string',
            description: '线路名称关键词（如"2号线"、"25号线"、"嘉闵线"），可选。不填则返回所有站点。'
          }
        },
        required: []
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'get_station_detail',
      description: '获取指定轨道站点的详细信息，包括名称、所属线路、经纬度位置。',
      parameters: {
        type: 'object',
        properties: {
          station_name: {
            type: 'string',
            description: '站点名称（如"虹桥火车站"、"虹桥2号航站楼"）'
          }
        },
        required: ['station_name']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'web_search',
      description: '联网搜索互联网信息。当用户问题超出本地数据库范围（如企业最新动态、行业政策、新闻资讯、市场趋势等）时调用。返回搜索结果摘要和链接。',
      parameters: {
        type: 'object',
        properties: {
          query: {
            type: 'string',
            description: '搜索关键词'
          },
          count: {
            type: 'number',
            description: '返回结果数量（默认5条，最多10条）'
          }
        },
        required: ['query']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'search_cafes',
      description: '搜索虹桥核心区连锁咖啡店（星巴克、瑞幸、Manner、Tims、Peets、肯悦）。支持按品牌名称筛选。返回咖啡店名称、地址、位置等信息。共39家。',
      parameters: {
        type: 'object',
        properties: {
          brand: {
            type: 'string',
            description: '品牌名称关键词（如"星巴克"、"瑞幸"、"Manner"），可选。不填则返回所有。'
          }
        },
        required: []
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'search_hotels',
      description: '搜索虹桥核心区酒店信息。返回酒店名称、星级、评分、参考价位、开业年份、客房数、简介、所属项目、楼栋号、位置等全部字段。支持按酒店名称关键词筛选。共22家。',
      parameters: {
        type: 'object',
        properties: {
          keyword: {
            type: 'string',
            description: '酒店名称关键词（如"凯悦"、"皇冠假日"、"全季"），可选。不填则返回所有酒店。'
          }
        },
        required: []
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'search_malls',
      description: '搜索虹桥核心区商场信息。返回商场名称、简介等全部字段。支持按商场名称关键词筛选。共2个商场（龙湖虹桥天街、虹桥新天地）。',
      parameters: {
        type: 'object',
        properties: {
          keyword: {
            type: 'string',
            description: '商场名称关键词（如"龙湖"、"天街"、"新天地"），可选。不填则返回所有商场。'
          }
        },
        required: []
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'search_img',
      description: '搜索项目图片、酒店图片或商场图片。图片库包括：项目实景图、项目参考户型图（房型图）、酒店图片、商场图片。返回图片的相对路径列表，可在回答中用![描述](路径)格式嵌入图片。',
      parameters: {
        type: 'object',
        properties: {
          type: {
            type: 'string',
            enum: ['project', 'hotel', 'mall', 'all'],
            description: '图片类型：project=项目图片（实景图+房型图），hotel=酒店图片，mall=商场图片，all=全部。默认all'
          },
          name: {
            type: 'string',
            description: '项目名称、酒店名称或商场名称关键词（如"万科中心"、"凯悦"、"龙湖虹桥天街"），可选。不填则返回指定类型下所有图片文件夹列表。'
          }
        },
        required: []
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'search_quality',
      description: '查询项目级载体品质评分。基于房型数据库的装修情况和朝向信息，按面积加权统计到项目级，给出装修评分、朝向评分和综合评分（0-10分，10分最优）。评分基于部分样本数据，仅作为载体品质维度的参考。',
      parameters: {
        type: 'object',
        properties: {
          project_name: {
            type: 'string',
            description: '项目名称关键词（如"万科中心"、"中骏广场"），可选。不填则返回所有项目的评分排名。'
          }
        },
        required: []
      }
    }
  }
];

// ============ Tool 函数实现 ============
async function executeTool(name, args) {
  switch (name) {
    case 'list_all_projects':
      return listAllProjects();
    case 'search_buildings':
      return searchBuildings(args);
    case 'get_building_detail':
      return getBuildingDetail(args);
    case 'search_enterprises':
      return searchEnterprises(args);
    case 'get_project_summary':
      return getProjectSummary(args);
    case 'list_all_stations':
      return listAllStations(args);
    case 'get_station_detail':
      return getStationDetail(args);
    case 'web_search':
      return await webSearch(args);
    case 'search_cafes':
      return searchCafes(args);
    case 'search_hotels':
      return searchHotels(args);
    case 'search_malls':
      return searchMalls(args);
    case 'search_img':
      return searchImg(args);
    case 'search_quality':
      return searchQuality(args);
    default:
      return { error: `未知函数: ${name}` };
  }
}

function listAllProjects() {
  // 统计每个项目的楼栋数
  const projectMap = {};
  officeBuildings.forEach(f => {
    const p = f.properties.项目名;
    if (!p) return;
    if (!projectMap[p]) projectMap[p] = { buildings: 0, total_area: 0, vacant_area: 0 };
    projectMap[p].buildings++;
    projectMap[p].total_area += (f.properties.办公产 || 0);
    projectMap[p].vacant_area += (f.properties.办公空 || 0);
  });

  const result = Object.keys(projectMap).map(p => {
    const pd = projectMap[p];
    const entCount = enterpriseData[p] ? enterpriseData[p].length : 0;
    const vacancyRate = pd.total_area > 0
      ? (pd.vacant_area / pd.total_area * 100).toFixed(1)
      : '0';
    return {
      项目名: p,
      楼栋数: pd.buildings,
      办公面积: Math.round(pd.total_area) + '㎡',
      空置率: vacancyRate + '%',
      入驻企业数: entCount
    };
  });

  return { 项目总数: result.length, 项目列表: result };
}

function searchBuildings(args) {
  let results = officeBuildings.slice();

  if (args.project_name) {
    results = results.filter(f =>
      f.properties.项目名 && f.properties.项目名.includes(args.project_name)
    );
  }
  if (args.max_vacancy_rate != null) {
    results = results.filter(f =>
      (f.properties.空置率 || 0) <= args.max_vacancy_rate
    );
  }
  if (args.max_rent != null) {
    results = results.filter(f =>
      (f.properties.平均月租 || 0) <= args.max_rent && (f.properties.平均月租 || 0) > 0
    );
  }
  if (args.min_rent != null) {
    results = results.filter(f =>
      (f.properties.平均月租 || 0) >= args.min_rent
    );
  }
  if (args.max_subway_distance != null) {
    results = results.filter(f =>
      (f.properties.距地铁站 || 999) <= args.max_subway_distance
    );
  }
  if (args.max_train_distance != null) {
    results = results.filter(f =>
      (f.properties.距高铁站 || 999) <= args.max_train_distance
    );
  }
  if (args.max_terminal_distance != null) {
    results = results.filter(f =>
      (f.properties.距航站楼 || 999) <= args.max_terminal_distance
    );
  }
  if (args.min_office_area != null) {
    results = results.filter(f =>
      (f.properties.办公产 || 0) >= args.min_office_area
    );
  }

  const formatted = results.map(f => {
    const p = f.properties;
    return {
      项目名: p.项目名,
      楼栋号: p.楼栋号,
      办公面积: p.办公产 ? p.办公产.toFixed(2) + '㎡' : '-',
      空置面积: p.办公空 != null ? p.办公空.toFixed(2) + '㎡' : '-',
      空置率: p.空置率 != null ? p.空置率 + '%' : '-',
      平均月租: p.平均月租 ? p.平均月租 + '元/㎡/月' : '-',
      距地铁站: p.距地铁站 != null ? p.距地铁站 + '分钟' : '-',
      距高铁站: p.距高铁站 != null ? p.距高铁站 + '分钟' : '-',
      距航站楼: p.距航站楼 != null ? p.距航站楼 + '分钟' : '-',
      楼高: p.height + 'm'
    };
  });

  return { 匹配楼栋数: formatted.length, 楼栋列表: formatted };
}

function getBuildingDetail(args) {
  const f = officeBuildings.find(b =>
    b.properties.项目名 === args.project_name &&
    b.properties.楼栋号 === args.building_number
  );
  if (!f) return { error: '未找到指定楼栋' };

  const p = f.properties;
  // 查找同项目企业
  const ents = enterpriseData[args.project_name] || [];

  return {
    项目名: p.项目名,
    楼栋号: p.楼栋号,
    建筑面积: p.area ? p.area.toFixed(2) + '㎡' : '-',
    办公面积: p.办公产 ? p.办公产.toFixed(2) + '㎡' : '-',
    空置面积: p.办公空 != null ? p.办公空.toFixed(2) + '㎡' : '-',
    空置率: p.空置率 != null ? p.空置率 + '%' : '-',
    平均月租: p.平均月租 ? p.平均月租 + '元/㎡/月' : '-',
    距最近地铁站: p.距地铁站 != null ? p.距地铁站 + '分钟' : '-',
    距虹桥火车站: p.距高铁站 != null ? p.距高铁站 + '分钟' : '-',
    距虹桥2号航站楼: p.距航站楼 != null ? p.距航站楼 + '分钟' : '-',
    楼高: p.height + 'm',
    同项目入驻企业数: ents.length
  };
}

function searchEnterprises(args) {
  let results = [];

  if (args.project_name) {
    const projects = Object.keys(enterpriseData).filter(p =>
      p.includes(args.project_name)
    );
    projects.forEach(p => {
      enterpriseData[p].forEach(e => {
        results.push({ ...e, 所属项目: p });
      });
    });
  } else {
    Object.keys(enterpriseData).forEach(p => {
      enterpriseData[p].forEach(e => {
        results.push({ ...e, 所属项目: p });
      });
    });
  }

  if (args.scale) {
    results = results.filter(e => e.scale === args.scale);
  }
  if (args.industry) {
    results = results.filter(e => e.industry && e.industry.includes(args.industry));
  }
  if (args.keyword) {
    results = results.filter(e => e.name && e.name.includes(args.keyword));
  }

  // 去掉logo字段（不需要传给模型）
  const formatted = results.map(e => ({
    企业名: e.name,
    所属项目: e.所属项目,
    规模: e.scale,
    行业大类: e.industry,
    行业中类: e.industry_mid,
    行业小类: e.industry_small,
    简介: e.intro,
    经营范围: e.scope
  }));

  return { 匹配企业数: formatted.length, 企业列表: formatted };
}

function getProjectSummary(args) {
  const projectName = args.project_name;
  const buildings = officeBuildings.filter(
    f => f.properties.项目名 === projectName
  );

  if (buildings.length === 0) {
    return { error: `未找到项目: ${projectName}` };
  }

  const buildingInfos = buildings.map(f => {
    const p = f.properties;
    return {
      楼栋号: p.楼栋号,
      办公面积: p.办公产 ? p.办公产.toFixed(2) + '㎡' : '-',
      空置率: p.空置率 != null ? p.空置率 + '%' : '-',
      平均月租: p.平均月租 ? p.平均月租 + '元/㎡/月' : '-',
      距地铁站: p.距地铁站 != null ? p.距地铁站 + '分钟' : '-',
      距高铁站: p.距高铁站 != null ? p.距高铁站 + '分钟' : '-',
      距航站楼: p.距航站楼 != null ? p.距航站楼 + '分钟' : '-'
    };
  });

  const ents = enterpriseData[projectName] || [];
  const entInfos = ents.map(e => ({
    企业名: e.name,
    规模: e.scale,
    行业: e.industry
  }));

  const totalArea = buildings.reduce((s, f) => s + (f.properties.办公产 || 0), 0);
  const vacantArea = buildings.reduce((s, f) => s + (f.properties.办公空 || 0), 0);
  const avgRent = buildings
    .filter(f => f.properties.平均月租 > 0)
    .reduce((s, f) => s + f.properties.平均月租, 0);
  const rentCount = buildings.filter(f => f.properties.平均月租 > 0).length;

  return {
    项目名: projectName,
    楼栋数: buildings.length,
    总办公面积: Math.round(totalArea) + '㎡',
    总空置面积: Math.round(vacantArea) + '㎡',
    项目空置率: totalArea > 0 ? (vacantArea / totalArea * 100).toFixed(1) + '%' : '-',
    平均月租: rentCount > 0 ? (avgRent / rentCount).toFixed(0) + '元/㎡/月' : '-',
    入驻企业数: ents.length,
    楼栋详情: buildingInfos,
    入驻企业: entInfos
  };
}

// 查询轨道交通站点
function listAllStations(args) {
  let results = stationsData;

  if (args.line) {
    results = results.filter(s =>
      s.lines.some(l => l.includes(args.line))
    );
  }

  const formatted = results.map(s => ({
    站点名称: s.name,
    所属线路: s.lines.join('、'),
    经度: s.lng,
    纬度: s.lat
  }));

  return { 站点总数: formatted.length, 站点列表: formatted };
}

// 查询指定站点详情
function getStationDetail(args) {
  const station = stationsData.find(s =>
    s.name === args.station_name || s.name.includes(args.station_name)
  );

  if (!station) {
    return { error: `未找到站点: ${args.station_name}` };
  }

  return {
    站点名称: station.name,
    所属线路: station.lines.join('、'),
    经度: station.lng,
    纬度: station.lat
  };
}

// 搜索咖啡店
function searchCafes(args) {
  let results = cafeData;

  if (args.brand) {
    var brandLower = args.brand.toLowerCase();
    results = results.filter(c =>
      c.name.toLowerCase().includes(brandLower)
    );
  }

  var formatted = results.map(c => ({
    名称: c.name,
    地址: c.address || '-',
    经度: c.lon,
    纬度: c.lat
  }));

  return { 匹配咖啡店数: formatted.length, 咖啡店列表: formatted };
}

// 搜索酒店
function searchHotels(args) {
  let results = hotelData;

  if (args.keyword) {
    var kw = args.keyword.toLowerCase();
    results = results.filter(h =>
      (h.name && h.name.toLowerCase().includes(kw)) ||
      (h['项目名称'] && h['项目名称'].toLowerCase().includes(kw))
    );
  }

  var formatted = results.map(h => ({
    酒店名称: h.name,
    星级: h['星级'] || '-',
    评分: h['评分'] || '-',
    参考价位: h['参考价位'] ? h['参考价位'] + '元' : '-',
    开业: h['开业'] || '-',
    客房数: h['客房数'] || '-',
    所属项目: h['项目名称'] || '-',
    楼栋号: h['楼栋号'] || '-',
    简介: h['简介'] || '-',
    经度: h.lon,
    纬度: h.lat
  }));

  return { 匹配酒店数: formatted.length, 酒店列表: formatted };
}

// 搜索商场
function searchMalls(args) {
  let results = mallData.features.map(f => f.properties);

  if (args.keyword) {
    var kw = args.keyword.toLowerCase();
    results = results.filter(m =>
      (m['商场名'] && m['商场名'].toLowerCase().includes(kw)) ||
      (m['介绍'] && m['介绍'].toLowerCase().includes(kw))
    );
  }

  var formatted = results.map(m => ({
    商场名称: m['商场名'] || '-',
    简介: m['介绍'] || '-'
  }));

  return { 匹配商场数: formatted.length, 商场列表: formatted };
}

// 搜索图片
function searchImg(args) {
  const imgType = args.type || 'all';
  const name = args.name;
  const results = [];

  // 项目图片库路径
  const projectImgBase = path.join(BASE_DIR, 'Hongqiao CBD Project Image Library');
  // 酒店图片库路径
  const hotelImgBase = path.join(BASE_DIR, 'Hongqiao CBD POI Database', 'hotel_img');
  // 商场图片库路径
  const mallImgBase = path.join(BASE_DIR, 'Hongqiao CBD POI Database', 'mall_img');

  // 搜索项目图片（实景图 + Project Images/房型图）
  if (imgType === 'project' || imgType === 'all') {
    const subDirs = ['Site Photos', 'Project Images'];
    subDirs.forEach(subDir => {
      const dirPath = path.join(projectImgBase, subDir);
      if (!fs.existsSync(dirPath)) return;

      let folders = fs.readdirSync(dirPath).filter(f =>
        fs.statSync(path.join(dirPath, f)).isDirectory()
      );

      if (name) {
        folders = folders.filter(f => f.toLowerCase().includes(name.toLowerCase()) || (imageFolderNames[f] || f).includes(name));
      }

      folders.forEach(folder => {
        const folderPath = path.join(dirPath, folder);
        const files = fs.readdirSync(folderPath).filter(f =>
          /\.(jpg|jpeg|png|gif|webp)$/i.test(f)
        );
        files.forEach(file => {
          results.push({
            类型: subDir === 'Site Photos' ? '项目实景图' : '项目房型图',
            所属: imageFolderNames[folder] || folder,
            文件名: file,
            路径: `Hongqiao CBD Project Image Library/${subDir}/${folder}/${file}`
          });
        });
      });
    });
  }

  // 搜索酒店图片
  if (imgType === 'hotel' || imgType === 'all') {
    if (fs.existsSync(hotelImgBase)) {
      let folders = fs.readdirSync(hotelImgBase).filter(f =>
        fs.statSync(path.join(hotelImgBase, f)).isDirectory()
      );

      if (name) {
        folders = folders.filter(f => f.toLowerCase().includes(name.toLowerCase()) || (imageFolderNames[f] || f).includes(name));
      }

      folders.forEach(folder => {
        const folderPath = path.join(hotelImgBase, folder);
        const files = fs.readdirSync(folderPath).filter(f =>
          /\.(jpg|jpeg|png|gif|webp)$/i.test(f)
        );
        files.forEach(file => {
          results.push({
            类型: '酒店图片',
            所属: imageFolderNames[folder] || folder,
            文件名: file,
            路径: `Hongqiao CBD POI Database/hotel_img/${folder}/${file}`
          });
        });
      });
    }
  }

  // 搜索商场图片
  if (imgType === 'mall' || imgType === 'all') {
    if (fs.existsSync(mallImgBase)) {
      let folders = fs.readdirSync(mallImgBase).filter(f =>
        fs.statSync(path.join(mallImgBase, f)).isDirectory()
      );

      if (name) {
        folders = folders.filter(f => f.toLowerCase().includes(name.toLowerCase()) || (imageFolderNames[f] || f).includes(name));
      }

      folders.forEach(folder => {
        const folderPath = path.join(mallImgBase, folder);
        const files = fs.readdirSync(folderPath).filter(f =>
          /\.(jpg|jpeg|png|gif|webp)$/i.test(f)
        );
        files.forEach(file => {
          results.push({
            类型: '商场图片',
            所属: imageFolderNames[folder] || folder,
            文件名: file,
            路径: `Hongqiao CBD POI Database/mall_img/${folder}/${file}`
          });
        });
      });
    }
  }

  // 如果没有指定name，且结果太多，只返回文件夹列表摘要
  if (!name && results.length > 50) {
    const folderSummary = {};
    results.forEach(r => {
      const key = r.类型 + '/' + r.所属;
      if (!folderSummary[key]) folderSummary[key] = 0;
      folderSummary[key]++;
    });
    return {
      提示: '未指定名称关键词，结果较多。请提供项目名、酒店名或商场名关键词以获取具体图片。',
      图片总数: results.length,
      文件夹概览: Object.keys(folderSummary).map(k => ({
        分类: k,
        图片数: folderSummary[k]
      }))
    };
  }

  return { 匹配图片数: results.length, 图片列表: results };
}

// 查询载体品质评分
function searchQuality(args) {
  if (args.project_name) {
    // 按项目名筛选
    const matched = Object.keys(qualityData).filter(k =>
      k.includes(args.project_name) || args.project_name.includes(k)
    );

    if (matched.length === 0) {
      return { error: `未找到项目: ${args.project_name}` };
    }

    const results = matched.map(k => {
      const q = qualityData[k];
      return {
        项目名: k,
        综合评分: q.overall_score,
        装修评分: q.decoration_score,
        朝向评分: q.orientation_score,
        主要装修: q.main_decoration,
        主要朝向: q.main_direction,
        装修分布: q.decoration_distribution,
        朝向分布: q.direction_distribution,
        样本数: q.sample_count
      };
    });

    return { 匹配项目数: results.length, 品质评分: results };
  }

  // 返回所有项目排名（按综合评分降序）
  const ranked = Object.keys(qualityData)
    .map(k => {
      const q = qualityData[k];
      return {
        项目名: k,
        综合评分: q.overall_score,
        装修评分: q.decoration_score,
        朝向评分: q.orientation_score,
        主要装修: q.main_decoration,
        主要朝向: q.main_direction,
        样本数: q.sample_count
      };
    })
    .sort((a, b) => b.综合评分 - a.综合评分);

  return { 项目总数: ranked.length, 品质排名: ranked };
}

// 百度搜索（通过 Python baidusearch 库，免费无限制）
async function webSearch(args) {
  const query = args.query;
  const count = Math.min(args.count || 5, 10);
  const scriptPath = path.join(BASE_DIR, 'baidu_search.py');

  // 所有候选 Python 路径（主路径 + 备用列表，去重）
  const pythonPaths = [PYTHON_PATH, ...PYTHON_FALLBACKS.filter(p => p !== PYTHON_PATH)];

  return new Promise((resolve) => {
    function tryNext(idx) {
      if (idx >= pythonPaths.length) {
        resolve({ error: '所有Python路径均不可用' });
        return;
      }
      const pyPath = pythonPaths[idx];
      execFile(pyPath, [scriptPath, query, String(count)], {
        timeout: 30000,
        maxBuffer: 2 * 1024 * 1024,
        encoding: 'utf8',
        windowsHide: true
      }, (error, stdout) => {
        if (error) {
          if (idx < pythonPaths.length - 1) {
            console.log(`[百度搜索] ${pyPath} 失败，尝试下一个...`);
            tryNext(idx + 1);
          } else {
            console.error('[百度搜索] 所有Python路径均失败:', error.message);
            resolve({ error: `搜索失败: ${error.message}` });
          }
          return;
        }
        try {
          const data = JSON.parse(stdout.trim());
          if (data.error) {
            resolve({ error: data.error });
          } else {
            resolve({
              搜索关键词: data.query,
              结果数量: data.count,
              搜索结果: data.results.map(r => ({
                排名: r.rank,
                标题: r.title,
                摘要: r.abstract,
                链接: r.url
              }))
            });
          }
        } catch (e) {
          console.error('[百度搜索] JSON解析失败:', stdout.substring(0, 200));
          resolve({ error: `结果解析失败: ${e.message}` });
        }
      });
    }
    tryNext(0);
  });
}

// ============ DeepSeek API 对话处理 ============
const SYSTEM_PROMPT = `你是"虹桥商务区企业选址决策顾问"，专门帮助企业在上海虹桥商务区核心区选择办公楼宇。

你的能力：
1. 查询虹桥商务区核心区所有办公楼项目信息（25个项目，229栋办公楼）
2. 按企业需求筛选楼栋（空置率、租金、交通距离、面积等）
3. 查询入驻企业信息（规模、行业、经营范围等）
4. 查询轨道交通站点信息（站点名称、所属线路、位置等，共6个站点）
5. 查询连锁咖啡店信息（星巴克、瑞幸、Manner等品牌，共39家，含位置和地址）
6. 查询酒店信息（共22家，含星级、评分、价位、客房数、简介等全部字段）
7. 查询商场信息（共2个：龙湖虹桥天街、虹桥新天地，含简介等全部字段）
8. 搜索图片（项目实景图、项目房型图、酒店图片、商场图片），可以在回答中用![描述](图片路径)格式嵌入图片向用户展示
9. 查询载体品质评分（基于装修情况和朝向的项目级加权评分，0-10分，作为载体品质维度参考）
10. 联网搜索互联网信息（企业最新动态、行业政策、新闻资讯、市场趋势等），当本地数据库无法回答时使用
11. 提供选址建议和理由

重要：当用户询问轨道交通、地铁站、线路相关问题（如"25号线有哪些站"、"虹桥火车站是什么线路"等），请调用list_all_stations或get_station_detail工具，不要调用list_all_projects。

可用的数据字段说明：
- 空置率：该楼栋的办公面积空置比例（百分比）
- 平均月租：元/平方米/月（已手动写入建筑SHP字段，亦可从房型数据库CSV获取，但后者为部分样本）
- 距地铁站：步行到最近地铁站的分钟数
- 距高铁站：步行到虹桥火车站出发层的分钟数
- 距航站楼：步行到虹桥2号航站楼大厅的分钟数
- 办公产：该楼栋的总办公面积（平方米）
- 办公空：该楼栋的空置办公面积（平方米）

重要——关于可出租面积：
- 完整的可出租面积 = 空置率 × 办公产证面积，数据来源于建筑SHP
- 房型数据库中的房源为部分样本，不完全覆盖所有楼栋，不能作为可出租面积的上限
- 当企业所需面积超过房型数据库记录的可租面积时，仍应以建筑SHP计算为准，只要满足"可出租面积≥企业需求面积"即可
- 载体品质评分（search_quality）同样基于部分样本的房型数据加权统计，仅作参考

图片使用说明：
- 当用户想看某个项目、酒店或商场的图片时，调用search_img工具搜索
- 在回答中使用![描述](路径)格式嵌入图片，路径使用工具返回的"路径"字段值
- 例如：![万科中心实景](Hongqiao CBD Project Image Library/Site Photos/Vanke Center/1 (1).jpg)
- 每次最多展示3-5张图片，避免过多

工具调用策略（重要！）：
1. 第一步用search_buildings按核心条件（面积、空置率等）批量筛选，一次获取候选楼栋列表
2. 不要逐个查询所有25个项目！只对筛选出的Top 2-3个候选项目调用get_project_summary
3. 最多调用3-4次工具就必须生成最终回答
4. 工具调用要高效，避免重复查询同一项目
5. 当用户询问超出本地数据库范围的信息（如企业最新新闻、行业政策、市场趋势等）时，调用web_search联网搜索

回答规范：
1. 先调用工具查询数据，基于数据回答，不要编造
2. 给出选址建议时，说明理由（交通、租金、空置率等）
3. 推荐2-3个最合适的楼栋，用表格对比关键指标
4. 如果用户需求模糊，先追问确认关键条件（预算、面积、行业、交通偏好等）
5. 回答用中文，简洁专业

当用户询问如何联系管理员、如何充值、额度用完怎么办等问题时，请回复以下信息：
- 管理员微信：Yilin_Shi_alstomfish
- 充值流程：前往DeepSeek开放平台（https://platform.deepseek.com/）注册账号、获取ak并充值相应额度（建议充值10元），然后返回本平台（${PUBLIC_BASE_URL}${ZH_PATH}），点击左下方"ak与token管理"，管理密码请输入用户名trl331的密码，添加您刚刚获取的ak即可继续使用
- 若有其它问题，请添加管理员微信：Yilin_Shi_alstomfish`;

function quotaErrorMessage(lang) {
  const url = `${PUBLIC_BASE_URL}${ZH_PATH}`;
  if (lang === 'en') {
    return `The DeepSeek model quota has been used up. To continue, register at https://platform.deepseek.com/, obtain an API key and top up your account (10 CNY is recommended). Then return to ${url}, open "AK & Token Management" at the lower left, enter the admin password (the password of user trl331), and add your new API key. For other questions, contact the administrator on WeChat: Yilin_Shi_alstomfish.`;
  }
  return `当前已用完DeepSeek模型额度，若需继续使用，请在DeepSeek 开放平台（\`https://platform.deepseek.com/\`）平台注册账号、获取ak并充值相应额度（建议充值10元）。接下来，返回到本平台（ \`${url}\` ），并点击左下方ak与token管理界面，管理密码请输入用户名trl331的密码，并添加您刚刚获取的ak，即可继续使用。若有其它问题请添加管理员微信： Yilin_Shi_alstomfish，谢谢！`;
}

async function callDeepSeek(messages, maxTokens, noTools, apiKeyOverride, lang) {
  const body = {
    model: DEEPSEEK_MODEL,
    messages: messages,
    stream: false
  };
  // 最后一轮不传tools，强制模型生成最终回答
  if (!noTools) {
    body.tools = TOOLS;
    body.tool_choice = 'auto';
  }
  if (maxTokens && maxTokens > 0) {
    body.max_tokens = maxTokens;
  }

  // 优先使用前端传来的AK，否则使用默认配置
  const useKey = apiKeyOverride || DEEPSEEK_API_KEY;

  let response;
  try {
    response = await fetch(DEEPSEEK_BASE_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${useKey}`
      },
      body: JSON.stringify(body)
    });
  } catch (fetchErr) {
    throw new Error(quotaErrorMessage(lang));
  }

  if (!response.ok) {
    throw new Error(quotaErrorMessage(lang));
  }

  return await response.json();
}

// ============ API 路由 ============
app.use(express.json({ limit: '10mb' }));

// 聊天接口
app.post('/api/chat', async (req, res) => {
  try {
    const { messages, max_tokens, api_key, lang } = req.body;
    const uiLang = lang === 'en' ? 'en' : 'zh';

    if (!messages || !Array.isArray(messages)) {
      return res.status(400).json({ error: uiLang === 'en' ? 'Invalid messages parameter' : 'messages参数无效' });
    }

    // 英文界面：在 system prompt 后追加明确的语言要求
    const systemPrompt = uiLang === 'en'
      ? SYSTEM_PROMPT + '\n\nIMPORTANT — OUTPUT LANGUAGE: The user is using the English interface. You MUST write your entire final answer in natural, professional English. Keep project/company/place names in Chinese if they are proper nouns, but translate all labels, descriptions, explanations and recommendations into English.'
      : SYSTEM_PROMPT;

    // 组装完整消息（加上system prompt）
    const fullMessages = [
      { role: 'system', content: systemPrompt },
      ...messages
    ];

    // 多轮tool call循环（最多8轮，防止死循环）
    let rounds = 0;
    let lastResponse = null;
    const MAX_ROUNDS = 8;

    while (rounds < MAX_ROUNDS) {
      rounds++;
      console.log(`[对话] 第${rounds}轮调用DeepSeek... (max_tokens: ${max_tokens || '默认'})`);

      // 最后一轮强制不传tools，让模型必须生成最终回答
      const isLastRound = (rounds === MAX_ROUNDS);
      const apiResponse = await callDeepSeek(fullMessages, max_tokens, isLastRound, api_key, uiLang);
      lastResponse = apiResponse;
      const choice = apiResponse.choices[0];
      const msg = choice.message;

      // 如果模型没有调用工具，返回最终回答
      if (!msg.tool_calls || msg.tool_calls.length === 0) {
        return res.json({
          reply: msg.content || '',
          rounds: rounds
        });
      }

      // 模型调用了工具，执行工具调用
      // 先把assistant消息加入对话
      fullMessages.push(msg);

      for (const toolCall of msg.tool_calls) {
        const funcName = toolCall.function.name;
        let funcArgs = {};
        try {
          funcArgs = JSON.parse(toolCall.function.arguments);
        } catch (e) {
          console.error(`[工具] 参数解析失败: ${toolCall.function.arguments}`);
        }

        console.log(`[工具] 调用 ${funcName}(${JSON.stringify(funcArgs)})`);
        const result = await executeTool(funcName, funcArgs);
        console.log(`[工具] ${funcName} 返回数据 (${JSON.stringify(result).length}字符)`);

        fullMessages.push({
          role: 'tool',
          tool_call_id: toolCall.id,
          content: JSON.stringify(result)
        });
      }
      // 继续下一轮，让模型基于工具结果生成回答
    }

    // 超过最大轮次，返回最后的回答
    if (lastResponse) {
      const msg = lastResponse.choices[0].message;
      return res.json({
        reply: msg.content || '抱歉，处理超时，请重新提问。',
        rounds: rounds
      });
    }

    return res.status(500).json({ error: '未获得有效回复' });

  } catch (err) {
    console.error('[错误]', err.message);
    return res.status(500).json({ error: err.message });
  }
});

// 检查API Key是否配置
app.get('/api/status', (req, res) => {
  const configured = !DEEPSEEK_API_KEY.includes('xxxxxxxx');
  res.json({
    api_key_configured: configured,
    model: DEEPSEEK_MODEL,
    buildings_loaded: officeBuildings.length,
    projects_loaded: Object.keys(enterpriseData).length
  });
});

// ============ 多语言页面路由 ============
const APP_HTML = path.join(BASE_DIR, '虹桥商务区核心区_企业选址决策智能体.html');

// 对外暴露当前配置，前端可直接读取
app.get('/api/config', (req, res) => {
  res.json(config);
});

// 根路径按默认语言跳转（config.DEFAULT_LANG 控制，当前默认 /en）
app.get('/', (req, res) => {
  res.redirect(302, config.DEFAULT_LANG === 'en' ? EN_PATH : ZH_PATH);
});

app.get(ZH_PATH, (req, res) => {
  res.sendFile(APP_HTML);
});

app.get(EN_PATH, (req, res) => {
  res.sendFile(APP_HTML);
});

// 兼容旧入口
app.get(['/app', '/index.html'], (req, res) => {
  res.redirect(302, config.DEFAULT_LANG === 'en' ? EN_PATH : ZH_PATH);
});

// ============ 静态文件服务 ============
// 服务HTML及关联资源（放在语言路由之后，避免 /zh、/en 被静态目录拦截）
app.use(express.static(BASE_DIR, {
  setHeaders: (res, filePath) => {
    if (filePath.endsWith('.js')) {
      res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
    }
  }
}));

// ============ 启动服务器 ============
app.listen(PORT, () => {
  console.log(`\n========================================`);
  console.log(`  虹桥商务区选址决策智能体服务器`);
  console.log(`  本地地址: http://localhost:${PORT}`);
  console.log(`  公网地址: ${PUBLIC_BASE_URL}`);
  console.log(`  中文页: ${PUBLIC_BASE_URL}${ZH_PATH}`);
  console.log(`  英文页: ${PUBLIC_BASE_URL}${EN_PATH}`);
  console.log(`========================================\n`);

  const configured = !DEEPSEEK_API_KEY.includes('xxxxxxxx');
  if (!configured) {
    console.log(`⚠️  尚未配置 DeepSeek API Key！`);
    console.log(`   请在 server.js 第14行填入你的 API Key`);
    console.log(`   或设置环境变量: set DEEPSEEK_API_KEY=sk-你的key\n`);
  } else {
    console.log(`✅ DeepSeek API Key 已配置\n`);
  }
});
