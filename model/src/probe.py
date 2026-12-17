# -*- coding: utf-8 -*-
"""试爬探针：一小时定生死。

用法（在 model/ 目录下）：
    python -m src.probe            # 只测 1 只股票（600519）
    python -m src.probe 601318     # 换一只

它做四件事：
1. 读 robots.txt 并打印（合规留痕）
2. 依次尝试几种已知的页面/接口形态，报告哪种能解析出「标题 + 时间」
3. 把每次响应的原始内容存到 data/probe/，解析失败时把文件发我，我照着改
4. 打印明确结论：A 路线（爬股吧）可行 / 不可行 / 建议改 B 路线

注意：全程限速，最多 3 页，不做压力测试。
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

import requests
from lxml import html as LH

from config import DATA_PROBE, MAX_RETRY, PROBE_PAGES, REQUEST_INTERVAL, TIMEOUT, UA

BASE_HEADERS = {
    "User-Agent": UA,
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Referer": "https://guba.eastmoney.com/",
}

TIME_RE = re.compile(r"(\d{2}-\d{2}\s+\d{2}:\d{2}|\d{4}-\d{2}-\d{2}(\s+\d{2}:\d{2})?)")


def _sleep():
    time.sleep(random.uniform(*REQUEST_INTERVAL))


def get(url: str, tries: int = MAX_RETRY) -> requests.Response | None:
    for i in range(tries):
        try:
            r = requests.get(url, headers=BASE_HEADERS, timeout=TIMEOUT)
            if r.status_code == 200 and r.content:
                return r
            print(f"    [warn] HTTP {r.status_code}  {url[:90]}")
        except Exception as e:                      # noqa: BLE001
            print(f"    [warn] {type(e).__name__}: {e}  {url[:90]}")
        time.sleep(1.5 * (i + 1))
    return None


def save(name: str, content: bytes | str, suffix: str):
    p = DATA_PROBE / f"{name}.{suffix}"
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_text(content, encoding="utf-8")
    print(f"    [saved] {p}  ({p.stat().st_size/1024:.1f} KB)")


# ---------------------------------------------------------------- 解析器
def parse_articleh(doc) -> list[dict]:
    """最常见的形态：每行是 div.articleh，里面若干子 div（阅读数/评论数/标题/作者/时间）。"""
    rows = []
    for div in doc.xpath('//div[contains(@class,"articleh")]'):
        txt = " ".join(div.text_content().split())
        anchors = [a.text_content().strip() for a in div.xpath(".//a") if a.text_content().strip()]
        if not anchors:
            continue
        title = max(anchors, key=len)              # 最长的那个 a 一般是标题
        m = TIME_RE.search(txt)
        nums = re.findall(r"\b(\d+)\b", txt)
        rows.append(
            {
                "title": title,
                "ts_raw": m.group(1) if m else "",
                "read_cnt": int(nums[0]) if nums else -1,
                "comment_cnt": int(nums[1]) if len(nums) > 1 else -1,
            }
        )
    return rows


def parse_tr_listitem(doc) -> list[dict]:
    """备用形态：表格行 tr.listitem / tr.listitemodd。"""
    rows = []
    for tr in doc.xpath('//tr[contains(@class,"listitem")]'):
        txt = " ".join(tr.text_content().split())
        anchors = [a.text_content().strip() for a in tr.xpath(".//a") if a.text_content().strip()]
        if not anchors:
            continue
        m = TIME_RE.search(txt)
        rows.append(
            {
                "title": max(anchors, key=len),
                "ts_raw": m.group(1) if m else "",
                "read_cnt": -1,
                "comment_cnt": -1,
            }
        )
    return rows


def parse_json_list(obj) -> list[dict]:
    """接口形态：在 JSON 里递归找含 title 的 dict 列表。"""
    found: list[dict] = []

    def walk(node):
        if isinstance(node, dict):
            t = node.get("post_title") or node.get("title") or node.get("TITLE")
            if isinstance(t, str) and t.strip():
                found.append(
                    {
                        "title": t.strip(),
                        "ts_raw": str(
                            node.get("post_publish_time")
                            or node.get("publish_time")
                            or node.get("date")
                            or ""
                        ),
                        "read_cnt": node.get("post_click_count", -1),
                        "comment_cnt": node.get("post_comment_count", -1),
                    }
                )
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(obj)
    return found


# ---------------------------------------------------------------- 候选来源
def candidates(code: str):
    """返回 (名字, url, 期望类型)。带 ? 的是我的猜测，允许失败。"""
    return [
        ("guba_html_p1", f"https://guba.eastmoney.com/list,{code}.html", "html"),
        ("guba_html_p2", f"https://guba.eastmoney.com/list,{code},f_2.html", "html"),
        (
            "gbapi_json",
            f"https://gbapi.eastmoney.com/webarticlelist/api/Article/Articlelist"
            f"?code={code}&type=0&pageindex=1&pagesize=50",
            "json",
        ),
    ]


def main():
    code = sys.argv[1] if len(sys.argv) > 1 else "600519"
    print(f"=== 试爬探针：{code} ===\n")

    # 1) robots.txt
    print("[1/4] 检查 robots.txt")
    r = get("https://guba.eastmoney.com/robots.txt")
    if r is not None:
        txt = r.text[:800]
        save("robots", txt, "txt")
        print("    " + txt.replace("\n", "\n    ")[:800])
    print()

    # 2) 逐个候选试
    print("[2/4] 尝试各候选来源")
    results: list[tuple[str, int]] = []
    for name, url, kind in candidates(code):
        print(f"  · {name}: {url[:110]}")
        resp = get(url)
        if resp is None:
            print("    -> 请求失败")
            results.append((name, 0))
            continue

        ctype = resp.headers.get("Content-Type", "")
        print(f"    -> HTTP 200, {len(resp.content)/1024:.1f} KB, {ctype}")

        if kind == "html":
            save(name, resp.content, "html")
            doc = LH.fromstring(resp.content)
            rows = parse_articleh(doc) or parse_tr_listitem(doc)
        else:
            save(name, resp.text, "json")
            rows = []
            try:
                rows = parse_json_list(json.loads(resp.text))
            except Exception as e:                  # noqa: BLE001
                print(f"    -> JSON 解析失败：{e}")

        print(f"    -> 解析出 {len(rows)} 行")
        for row in rows[:5]:
            print(f"       {row['ts_raw']:<18} {row['title'][:40]}")
        results.append((name, len(rows)))
        _sleep()
        if len(rows) >= 5:
            break
    print()

    # 3) 翻页能力
    print("[3/4] 翻页检查（最多 3 页，只测能用的那个源）")
    best = max(results, key=lambda x: x[1]) if results else ("", 0)
    if best[1] >= 5 and best[0].startswith("guba_html"):
        seen = set()
        for page in range(1, PROBE_PAGES + 1):
            url = (
                f"https://guba.eastmoney.com/list,{code}.html"
                if page == 1
                else f"https://guba.eastmoney.com/list,{code},f_{page}.html"
            )
            resp = get(url)
            if resp is None:
                print(f"    第 {page} 页失败")
                continue
            doc = LH.fromstring(resp.content)
            rows = parse_articleh(doc) or parse_tr_listitem(doc)
            new = [x for x in rows if x["title"] not in seen]
            seen.update(x["title"] for x in rows)
            print(f"    第 {page} 页：{len(rows)} 行，其中新 {len(new)} 行")
            _sleep()
    else:
        print("    跳过（没有可用的列表源）")
    print()

    # 4) 结论
    print("[4/4] 结论")
    ok = best[1] >= 5
    if ok:
        print(f"    ✅ A 路线可行，用来源：{best[0]}（{best[1]} 行）")
        print("    下一步：python -m src.spider 600519 --pages 3   # 先小批量试")
    else:
        print("    ❌ 三个候选都没解析出数据。别急，按下面走：")
        print("    1) data/probe/ 里的 .html 用浏览器打开，看帖子的行是什么结构")
        print("    2) F12 → Network → 筛选 Fetch/XHR → 点下一页 → 看新出现的请求")
        print("    3) 把那个请求的 URL 和前 2000 字符响应发我，我照着改解析器")
        print("    4) 或者直接回我一句「走 B」，我用 akshare 新闻 + 千股千评，不爬了")
    print("\n（data/probe/ 下的文件都可以直接发我，别删）")


if __name__ == "__main__":
    main()
