# -*- coding: utf-8 -*-
"""matplotlib 中文显示。所有画图前都调用 setup()，否则中文会变成方块。"""

from __future__ import annotations

CJK_CANDIDATES = [
    "Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC",
    "Source Han Sans SC", "WenQuanYi Zen Hei", "Arial Unicode MS",
]


def setup():
    """挑一个系统里存在的中文字体，并关掉负号乱码。"""
    import matplotlib
    from matplotlib import font_manager

    matplotlib.use("Agg")
    installed = {f.name for f in font_manager.fontManager.ttflist}
    picked = [n for n in CJK_CANDIDATES if n in installed]
    if not picked:
        print("[warn] 系统里没找到中文字体，图上的中文可能显示为方块")
        picked = ["DejaVu Sans"]

    matplotlib.rcParams["font.sans-serif"] = picked + ["DejaVu Sans"]
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["axes.unicode_minus"] = False   # 负号不要变成方块
    return picked[0]
