# -*- coding: utf-8 -*-
"""
百度搜索脚本 - 供 server.js 调用
使用 baidusearch 库实现免费无限制的百度搜索
用法: python baidu_search.py "搜索关键词" [结果数量]
输出: JSON 格式的搜索结果
"""
import sys
import json

def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "缺少搜索关键词"}, ensure_ascii=False))
        sys.exit(1)

    query = sys.argv[1]
    num_results = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    # 限制最大结果数
    if num_results > 10:
        num_results = 10

    try:
        from baidusearch.baidusearch import search
        results = search(query, num_results=num_results)

        cleaned = []
        for r in results:
            title = r.get("title", "").strip()
            abstract = r.get("abstract", "").strip()
            url = r.get("url", "")
            rank = r.get("rank", 0)

            # 清理标题中的百度标记
            if title.endswith("百科"):
                title = title[:-2].strip()

            cleaned.append({
                "rank": rank,
                "title": title,
                "abstract": abstract[:300] if len(abstract) > 300 else abstract,
                "url": url
            })

        output = {
            "query": query,
            "count": len(cleaned),
            "results": cleaned
        }
        print(json.dumps(output, ensure_ascii=False))

    except ImportError:
        print(json.dumps({"error": "baidusearch库未安装，请运行: pip install baidusearch"}, ensure_ascii=False))
        sys.exit(1)
    except Exception as e:
        print(json.dumps({"error": f"搜索失败: {str(e)}"}, ensure_ascii=False))
        sys.exit(1)

if __name__ == "__main__":
    main()
