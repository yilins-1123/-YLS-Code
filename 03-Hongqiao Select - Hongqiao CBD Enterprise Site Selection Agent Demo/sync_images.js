const imageFolderNames = require('./image-folder-names.json');
/**
 * 图片自动同步脚本
 * 扫描"实景图"和"项目图"文件夹，自动重新生成 project_images.js 和 reference_images.js
 * 
 * 使用方法：双击 sync_images.bat 即可运行
 */
const fs = require('fs');
const path = require('path');

// 基础路径
const BASE_DIR = path.resolve(__dirname);
const IMG_BASE = path.join(BASE_DIR, 'Hongqiao CBD Project Image Library');
const SHIYI_DIR = path.join(IMG_BASE, 'Site Photos');   // 实景环境图片 → project_images.js
const HUXING_DIR = path.join(IMG_BASE, 'Project Images');   // 参考户型图片 → reference_images.js
const BUILDING_JS = path.join(BASE_DIR, 'Hongqiao CBD Building Database', 'buildings.data.js');
const OUTPUT_DIR = path.join(BASE_DIR, 'Hongqiao CBD Building Database');

// 支持的图片扩展名
const IMG_EXTS = ['.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp'];

// 相对路径前缀
const SHIYI_PREFIX = 'Hongqiao CBD Project Image Library/Site Photos/';
const HUXING_PREFIX = 'Hongqiao CBD Project Image Library/Project Images/';

/**
 * 读取 buildings.data.js 中所有项目名
 */
function getProjectNames() {
  const content = fs.readFileSync(BUILDING_JS, 'utf8');
  const regex = /项目名":\s*"([^"]+)"/g;
  let m;
  const names = new Set();
  while ((m = regex.exec(content)) !== null) {
    names.add(m[1]);
  }
  return [...names];
}

/**
 * 扫描目录下的图片文件（仅文件名，不递归子目录）
 */
function scanImages(dir) {
  if (!fs.existsSync(dir)) return [];
  const files = fs.readdirSync(dir);
  const images = files
    .filter(f => {
      const ext = path.extname(f).toLowerCase();
      return IMG_EXTS.includes(ext) && fs.statSync(path.join(dir, f)).isFile();
    })
    .sort((a, b) => a.localeCompare(b, 'zh-CN', { numeric: true }));
  return images;
}

/**
 * 扫描图片根目录下的所有项目子文件夹
 * 返回: { 项目名: [图片相对路径, ...], ... }
 */
function scanAllProjects(imgRootDir, pathPrefix) {
  const result = {};
  if (!fs.existsSync(imgRootDir)) {
    console.log('  [警告] 目录不存在:', imgRootDir);
    return result;
  }
  const subdirs = fs.readdirSync(imgRootDir)
    .filter(f => fs.statSync(path.join(imgRootDir, f)).isDirectory())
    .sort((a, b) => a.localeCompare(b, 'zh-CN'));
  
  for (const subdir of subdirs) {
    const fullDir = path.join(imgRootDir, subdir);
    const images = scanImages(fullDir);
    if (images.length > 0) {
      result[imageFolderNames[subdir] || subdir] = images.map(f => pathPrefix + subdir + '/' + f);
    }
  }
  return result;
}

/**
 * 生成 JS 文件内容
 */
function generateJsContent(varName, data) {
  let lines = [`var ${varName} = {`];
  const keys = Object.keys(data).sort((a, b) => a.localeCompare(b, 'zh-CN'));
  for (const key of keys) {
    const imgs = data[key];
    const imgLines = imgs.map(img => `    "${img}",`).join('\n');
    lines.push(`  "${key}": [`);
    lines.push(imgLines);
    lines.push(`  ],`);
  }
  // 移除最后一个逗号
  if (lines[lines.length - 1] === `  ],`) {
    lines[lines.length - 1] = `  ]`;
  }
  lines.push('};');
  return lines.join('\n');
}

/**
 * 主函数
 */
function main() {
  console.log('========================================');
  console.log('  图片自动同步脚本');
  console.log('========================================\n');
  
  // 获取项目名
  const projectNames = getProjectNames();
  console.log(`[1] 从 buildings.data.js 读取到 ${projectNames.length} 个项目名:`);
  console.log('    ' + projectNames.join(', ') + '\n');
  
  // 扫描实景图
  console.log('[2] 扫描"实景图"文件夹 (→ project_images.js)...');
  const shiyingData = scanAllProjects(SHIYI_DIR, SHIYI_PREFIX);
  const shiyingCount = Object.keys(shiyingData).length;
  const shiyingImgTotal = Object.values(shiyingData).reduce((s, a) => s + a.length, 0);
  console.log(`    找到 ${shiyingCount} 个项目, 共 ${shiyingImgTotal} 张图片\n`);
  
  // 扫描项目图
  console.log('[3] 扫描"项目图"文件夹 (→ reference_images.js)...');
  const huxingData = scanAllProjects(HUXING_DIR, HUXING_PREFIX);
  const huxingCount = Object.keys(huxingData).length;
  const huxingImgTotal = Object.values(huxingData).reduce((s, a) => s + a.length, 0);
  console.log(`    找到 ${huxingCount} 个项目, 共 ${huxingImgTotal} 张图片\n`);
  
  // 检查是否有项目名不匹配的情况
  console.log('[4] 检查项目名匹配...');
  const allImgProjects = new Set([...Object.keys(shiyingData), ...Object.keys(huxingData)]);
  const unmatched = [...allImgProjects].filter(p => !projectNames.includes(p));
  if (unmatched.length > 0) {
    console.log('    [注意] 以下图片文件夹名在 buildings.data.js 中未找到对应项目名:');
    unmatched.forEach(p => console.log(`      - ${p}`));
    console.log('    (这些项目仍会保留在JS中，但HTML中可能不会显示)\n');
  } else {
    console.log('    所有图片文件夹名都与项目名匹配 ✓\n');
  }
  
  // 检查 buildings.data.js 中有项目名但没有图片的
  const noShiying = projectNames.filter(p => !shiyingData[p]);
  const noHuxing = projectNames.filter(p => !huxingData[p]);
  if (noShiying.length > 0) {
    console.log('    [提示] 以下项目没有实景图:');
    noShiying.forEach(p => console.log(`      - ${p}`));
    console.log('');
  }
  if (noHuxing.length > 0) {
    console.log('    [提示] 以下项目没有参考户型图:');
    noHuxing.forEach(p => console.log(`      - ${p}`));
    console.log('');
  }
  
  // 生成文件
  console.log('[5] 生成 JS 文件...');
  
  const projectJsPath = path.join(OUTPUT_DIR, 'project_images.js');
  const referenceJsPath = path.join(OUTPUT_DIR, 'reference_images.js');
  
  const projectContent = generateJsContent('PROJECT_IMAGES', shiyingData);
  const referenceContent = generateJsContent('REFERENCE_IMAGES', huxingData);
  
  fs.writeFileSync(projectJsPath, projectContent, 'utf8');
  console.log(`    ✓ project_images.js 已更新 (${shiyingCount} 个项目, ${shiyingImgTotal} 张图)`);
  
  fs.writeFileSync(referenceJsPath, referenceContent, 'utf8');
  console.log(`    ✓ reference_images.js 已更新 (${huxingCount} 个项目, ${huxingImgTotal} 张图)`);
  
  console.log('\n========================================');
  console.log('  同步完成！请刷新 HTML 页面查看效果。');
  console.log('========================================');
}

main();
