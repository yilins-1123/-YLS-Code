import aiohttp
import asyncio
import json
import csv
import base64
import os
from typing import List, Dict, Optional

# 配置参数
model = "Qwen3-VL-235B-A22B-Instruct"
api_key = os.environ["DASHSCOPE_API_KEY"]
headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}
IMAGE_FOLDER = os.environ["MACAO_SCORING_IMAGE_DIR"]
SUPPORTED_FORMATS = (".jpg", ".jpeg", ".png", ".bmp")
CSV_PATH = os.environ.get("MACAO_QWEN_OUTPUT", "qwen.csv")
MAX_CONCURRENT = 10  # 最大并发数（10条）

# 评分提示词（固定不变，提前定义）
PROMPT_CONTENT = [
    {
        "type": "text",
        "text": """请对街景图进行六维评分给出第一感觉就行打分分差拉大些，1-5分,1位小数
1. 魅力感：画面越美观分越高
2. 活力感：场景越有生机分越高
3. 安全感：环境越安全分越高
4. 富裕感：越像富人区分越高
5. 压抑感：越压抑分越高，反之越低
6. 无聊感：越单调分越高，反之越低
输出格式严格遵循JSON不要添加任何额外内容，例如
{"图片名称": "xxx.jpg", "魅力感": x.x, "活力感": x.x, "安全感": x.x, "富裕感": x.x, "压抑感": x.x, "无聊感": x.x}
"""
    }
]

# 本地图片转Base64编码（同步函数，图片转换不耗时）
def image_to_base64(image_path: str) -> str:
    """将本地图片转换为Base64编码字符串"""
    with open(image_path, "rb") as f:
        base64_data = base64.b64encode(f.read()).decode("utf-8")
    image_format = os.path.splitext(image_path)[1].lower().replace(".", "")
    return f"data:image/{image_format};base64,{base64_data}"

# 异步获取单张图片评分（核心并发函数）
async def async_get_image_score(
    session: aiohttp.ClientSession,
    image_name: str,
    image_base64: str
) -> Optional[Dict]:
    """异步提交图片评分请求，返回评分结果"""
    message_content = PROMPT_CONTENT.copy()
    message_content.append({
        "type": "image_url",
        "image_url": {"url": image_base64}
    })
    
    data = {
        "model": model,
        "messages": [{"role": "user", "content": message_content}],
        "stream": False,
        "temperature": 0.1
    }
    
    try:
        async with session.post(
            "https://api.probex.top/v1/chat/completions",
            headers=headers,
            json=data,
            timeout=aiohttp.ClientTimeout(total=300)
        ) as response:
            if response.status == 200:
                result = await response.json()
                if "choices" in result and len(result["choices"]) > 0:
                    content = result["choices"][0]["message"]["content"].strip()
                    try:
                        score_data = json.loads(content)
                        score_data["图片名称"] = image_name  # 统一图片名称
                        print(f"✅ {image_name}：评分成功")
                        return score_data
                    except json.JSONDecodeError:
                        print(f"❌ {image_name}：模型返回格式错误，内容：{content[:100]}...")
                        return None
                else:
                    print(f"❌ {image_name}：未获取到有效评分")
                    return None
            else:
                error_text = await response.text()
                print(f"❌ {image_name}：请求失败，状态码{response.status}，错误：{error_text[:100]}...")
                return None
    except Exception as e:
        print(f"❌ {image_name}：处理出错，原因：{str(e)}")
        return None

# 初始化CSV文件
def init_csv():
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as csvfile:
            fieldnames = ["图片名称", "魅力感", "活力感", "安全感", "富裕感", "压抑感", "无聊感"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
        print(f"✅ 初始化CSV文件成功：{os.path.abspath(CSV_PATH)}")
    else:
        print(f"✅ CSV文件已存在，将追加评分结果：{os.path.abspath(CSV_PATH)}")

# 保存评分结果到CSV（线程安全，避免并发写入冲突）
def save_score_to_csv(score_data: Dict):
    """线程安全的CSV写入函数"""
    try:
        with open(CSV_PATH, "a", newline="", encoding="utf-8") as csvfile:
            fieldnames = ["图片名称", "魅力感", "活力感", "安全感", "富裕感", "压抑感", "无聊感"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writerow(score_data)
        print(f"📥 已保存评分：{score_data['图片名称']}")
    except Exception as e:
        print(f"❌ 保存{score_data['图片名称']}到CSV失败：{str(e)}")

# 检查图片是否已评分
def is_image_scored(image_name: str) -> bool:
    if not os.path.exists(CSV_PATH):
        return False
    try:
        with open(CSV_PATH, "r", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                if row["图片名称"] == image_name:
                    return True
        return False
    except Exception as e:
        print(f"⚠️ 检查重复评分时出错：{str(e)}，默认继续处理")
        return False

# 并发处理图片评分
async def main():
    # 初始化CSV和图片列表
    init_csv()
    if not os.path.exists(IMAGE_FOLDER):
        print(f"❌ 文件夹不存在：{IMAGE_FOLDER}")
        return
    
    # 收集未评分的图片（提前转换Base64，避免并发时IO冲突）
    image_tasks: List[Dict] = []
    for filename in os.listdir(IMAGE_FOLDER):
        if filename.lower().endswith(SUPPORTED_FORMATS) and not is_image_scored(filename):
            image_path = os.path.join(IMAGE_FOLDER, filename)
            try:
                image_base64 = image_to_base64(image_path)
                image_tasks.append({
                    "name": filename,
                    "base64": image_base64
                })
            except Exception as e:
                print(f"❌ {filename}：Base64转换失败，跳过，原因：{str(e)}")
    
    if not image_tasks:
        print(f"✅ 所有支持的图片均已完成评分，无需重复处理")
        return
    
    print(f"✅ 找到{len(image_tasks)}张未评分图片，启动{MAX_CONCURRENT}条并发评分...")
    
    # 限制并发数，创建异步任务
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)  # 控制最大并发数
    async with aiohttp.ClientSession() as session:
        tasks = []
        
        async def bounded_task(image_info: Dict):
            """受信号量限制的异步任务"""
            async with semaphore:
                score_data = await async_get_image_score(
                    session, image_info["name"], image_info["base64"]
                )
                if score_data:
                    save_score_to_csv(score_data)  # 评分成功后立即保存
        
        # 创建所有任务
        for img in image_tasks:
            tasks.append(bounded_task(img))
        
        # 等待所有任务完成
        await asyncio.gather(*tasks)
    
    print(f"\n🎉 所有图片处理完成！最终结果已保存到：{os.path.abspath(CSV_PATH)}")

# 兼容Windows系统的异步运行入口
if __name__ == "__main__":
    # 解决Windows下asyncio事件循环问题
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())