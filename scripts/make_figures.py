"""从 runs/ 与 data/ 生成报告用图（PNG）。运行：python scripts/make_figures.py"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 1400, 800
BG = "white"
FG = "#1f2937"
MUTED = "#64748b"
GRID = "#e2e8f0"
BLUE = "#2563eb"
TEAL = "#0d9488"
ORANGE = "#d97706"
RED = "#dc2626"
PURPLE = "#7c3aed"


def font(size, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc", size)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def title(draw, text, sub=None):
    draw.text((60, 30), text, font=font(34, True), fill=FG)
    if sub:
        draw.text((62, 78), sub, font=font(19), fill=MUTED)


def bar_chart(filename, title_text, categories, values, errors=None, ymax=None,
              highlight=None, ylabel="Macro-F1", colors=None, subtitle=None):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    title(draw, title_text, subtitle)
    left, top, right, bottom = 95, 150, W - 70, H - 140
    plot_w, plot_h = right - left, bottom - top
    ymax = ymax if ymax is not None else (max(values) * 1.25)
    for i in range(6):
        y = top + plot_h * i / 5
        draw.line((left, y, right, y), fill=GRID, width=1)
        draw.text((left - 60, y - 12), f"{ymax * (1 - i / 5):.3f}", font=font(16), fill=MUTED)
    colors = colors or [BLUE] * len(categories)
    step = plot_w / max(len(categories), 1)
    bar_w = step * 0.56
    for i, (cat, value) in enumerate(zip(categories, values)):
        x0 = left + step * i + (step - bar_w) / 2
        x1 = x0 + bar_w
        y0 = bottom - plot_h * value / ymax
        color = ORANGE if highlight == i else colors[i % len(colors)]
        draw.rounded_rectangle((x0, y0, x1, bottom), radius=10, fill=color)
        draw.text(((x0 + x1) / 2, bottom + 18), str(cat), font=font(20), fill=FG, anchor="ma")
        err = errors[i] if errors else 0
        label_y = y0 - (err / ymax * plot_h if err else 0) - 30
        draw.text(((x0 + x1) / 2, label_y), f"{value:.4f}", font=font(18, True), fill=FG, anchor="ma")
        if errors:
            if err:
                cxx = (x0 + x1) / 2
                draw.line((cxx, y0 - err / ymax * plot_h, cxx, y0 + err / ymax * plot_h),
                          fill=FG, width=3)
                draw.line((cxx - 14, y0 - err / ymax * plot_h, cxx + 14, y0 - err / ymax * plot_h),
                          fill=FG, width=3)
                draw.line((cxx - 14, y0 + err / ymax * plot_h, cxx + 14, y0 + err / ymax * plot_h),
                          fill=FG, width=3)
    draw.text((left, H - 65), ylabel, font=font(18), fill=MUTED)
    image.save(OUT / filename)
    return image


def line_chart(filename, title_text, series, ylabel, xlabel, ymax=None, subtitle=None):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    title(draw, title_text, subtitle)
    left, top, right, bottom = 100, 150, W - 70, H - 140
    plot_w, plot_h = right - left, bottom - top
    all_y = [v for points, *_ in series for _, v in points]
    ymax = ymax or max(all_y) * 1.12
    all_x = [x for points, *_ in series for x, _ in points]
    xmin, xmax = min(all_x), max(all_x)
    for i in range(6):
        y = top + plot_h * i / 5
        draw.line((left, y, right, y), fill=GRID, width=1)
        draw.text((left - 74, y - 12), f"{ymax * (1 - i / 5):.2f}", font=font(16), fill=MUTED)
    colors = [BLUE, TEAL, ORANGE, PURPLE, RED]
    for idx, (points, label, color) in enumerate(series):
        coords = []
        for x, y in points:
            cx = left + (x - xmin) / (xmax - xmin + 1e-9) * plot_w
            cy = bottom - y / ymax * plot_h
            coords.append((cx, cy))
        if len(coords) > 1:
            draw.line(coords, fill=color, width=4)
        lx = coords[-1][0]
        draw.text((lx + 8, coords[-1][1] - 12), label, font=font(18, True), fill=color)
    draw.text((left, H - 65), xlabel, font=font(18), fill=MUTED)
    draw.text((left, top - 38), ylabel, font=font(18), fill=MUTED)
    image.save(OUT / filename)
    return image


def architecture():
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    title(draw, "系统模块图", "单进程 FastAPI + 离线 mock 后端 + 可复现实验层")

    def box(xy, text, color=BLUE, font_size=21, width=2):
        draw.rounded_rectangle(xy, radius=18, fill="#f8fafc", outline=color, width=width)
        x0, y0, x1, y1 = xy
        lines = text.split("\n")
        total = len(lines) * (font_size + 8)
        y = (y0 + y1) / 2 - total / 2
        for line in lines:
            draw.text(((x0 + x1) / 2, y), line, font=font(font_size, True), fill=FG, anchor="ma")
            y += font_size + 8

    def arrow(x1, y1, x2, y2, color=MUTED):
        draw.line((x1, y1, x2, y2), fill=color, width=4)
        if abs(x2 - x1) > abs(y2 - y1):
            d = 1 if x2 > x1 else -1
            draw.polygon([(x2, y2), (x2 - 15 * d, y2 - 8), (x2 - 15 * d, y2 + 8)], fill=color)
        else:
            d = 1 if y2 > y1 else -1
            draw.polygon([(x2, y2), (x2 - 8, y2 - 15 * d), (x2 + 8, y2 - 15 * d)], fill=color)

    box((440, 150, 960, 255), "浏览器单页前端\n登录 · 发布 · 推荐流 · 审核记录")
    box((440, 330, 960, 455), "FastAPI 后端\n/api/login · /api/publish · /api/recommend\n/api/recommend_batch · /api/audit · /api/stats", TEAL)
    box((90, 540, 470, 690), "推荐引擎\nItemKNN · MF · SocialMF\n结果缓存 · 批处理 · 打分预热", ORANGE)
    box((510, 540, 890, 690), "审核与解释模块\nmock / OpenAI 兼容\n重试 · 降级 · 证据 span", PURPLE)
    box((930, 540, 1310, 690), "数据与实验层\nD1-D4 CSV · R/W 矩阵\nconfigs/ · runs/ · reports/", BLUE)
    arrow(700, 255, 700, 330)
    arrow(590, 455, 380, 540)
    arrow(700, 455, 700, 540)
    arrow(810, 455, 1010, 540)
    box((90, 730, 1310, 780), "所有实验均保存 config.json / metrics.json / log.txt；报告数字可回溯到 runs/ 与 reports/numbers.csv", MUTED, 18, 1)
    image.save(OUT / "fig_architecture.png")


def lr_charts():
    path = ROOT / "runs" / "lr_grid"
    rows = list(csv.DictReader(open(path / "curve_grid.csv", encoding="utf-8")))
    categories = [row["C"] for row in rows]
    values = [float(row["macro_f1_mean"]) for row in rows]
    errors = [float(row["macro_f1_std"]) for row in rows]
    best_idx = max(range(len(values)), key=lambda i: values[i])
    chosen_idx = categories.index("0.1") if "0.1" in categories else 0
    bar_chart("fig_lr_grid.png", "逻辑回归网格搜索：Macro-F1",
              categories, values, errors, ymax=1.0, highlight=chosen_idx,
              ylabel="5 折 × 3 次重复的 Macro-F1 均值 ± 标准差",
              subtitle=f"最优 C={categories[best_idx]}；按 1-SE 规则选择 C={categories[chosen_idx]}")
    loss_rows = list(csv.DictReader(open(path / "curve_loss.csv", encoding="utf-8")))
    series = []
    for c in ["0.1", "1.0", "10.0"]:
        pts = [(int(r["epoch"]), float(r["loss"])) for r in loss_rows if r["C"] == c]
        series.append((pts, f"C={c}", [BLUE, TEAL, ORANGE][["0.1", "1.0", "10.0"].index(c)]))
    line_chart("fig_lr_loss.png", "逻辑回归全量训练损失曲线", series,
               "交叉熵 + 0.5·l2·||w||²", "epoch", ymax=1.4,
               subtitle="不同 C（C=1/l2）下的训练损失；均从同一特征矩阵、固定种子出发")


def kmeans_chart():
    rows = list(csv.DictReader(open(ROOT / "runs" / "kmeans_grid" / "curve_silhouette.csv", encoding="utf-8")))
    cats = [row["k"] for row in rows]
    vals = [float(row["silhouette_mean"]) for row in rows]
    errs = [float(row["silhouette_std"]) for row in rows]
    best = max(range(len(vals)), key=lambda i: vals[i])
    bar_chart("fig_kmeans.png", "K-Means 轮廓系数随 k 的变化", cats, vals, errs,
              ymax=0.35, highlight=best, ylabel="5 个 seed 的轮廓系数均值 ± 标准差",
              subtitle="4 维用户画像特征（活跃度/停留/晚间/Web 占比）")


def rec_charts():
    metrics = read_json(ROOT / "runs" / "rec_compare" / "metrics.json")["metrics"]["models"]
    names = ["popularity", "itemknn", "mf", "socialmf"]
    p = [metrics[n]["p@10"] for n in names]
    cold = [metrics[n]["cold_p@10"] for n in names]
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    title(draw, "修复后推荐算法对比", "按用户 8:2 留出；候选排除训练集已交互物品")
    # simple two-panel bars
    panels = [("P@10", p, 0.25, 0), ("冷启动 P@10", cold, 0.06, 1)]
    for label, vals, ymax, panel in panels:
        px0 = 80 + panel * 660
        py0, py1 = 160, 640
        draw.text((px0, 120), label, font=font(26, True), fill=FG)
        for i in range(5):
            yy = py0 + (py1 - py0) * i / 4
            draw.line((px0, yy, px0 + 560, yy), fill=GRID, width=1)
        step = 560 / len(names)
        for i, (n, v) in enumerate(zip(names, vals)):
            x0 = px0 + step * i + 25
            x1 = x0 + step - 50
            y0 = py1 - (py1 - py0) * v / ymax
            draw.rounded_rectangle((x0, y0, x1, py1), radius=10, fill=BLUE if n == "itemknn" else TEAL)
            draw.text(((x0 + x1) / 2, py1 + 16), n, font=font(17), fill=FG, anchor="ma")
            draw.text(((x0 + x1) / 2, y0 - 26), f"{v:.4f}", font=font(18, True), fill=FG, anchor="ma")
    image.save(OUT / "fig_recommend.png")


def cold_chart():
    metrics = read_json(ROOT / "runs" / "socialmf_cold" / "metrics.json")["metrics"]
    data = metrics["forced_cold"]
    names = ["socialmf", "neighbor_profile", "neighbor_item_diffusion"]
    labels = ["SocialMF\n基线", "社交邻居\n兴趣画像", "邻居兴趣\nitem-item扩散"]
    vals = [data[n]["mean"] for n in names]
    errs = [data[n]["std"] for n in names]
    bar_chart("fig_cold.png", "强制全冷协议下的冷启动改进", labels, vals, errs,
              ymax=0.12, ylabel="P@10（20 用户 × 5 seed）",
              subtitle=f"自然冷启动 SocialMF={metrics['natural_cold']['socialmf_p10']}；"
                       f"给定基线 cold P@10=0.01")


def audit_chart():
    baseline = read_json(ROOT / "reports" / "llm.json")
    audit = read_json(ROOT / "runs" / "audit_eval" / "metrics.json")["metrics"]
    robust = read_json(ROOT / "runs" / "robustness" / "metrics.json")["metrics"]
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    title(draw, "审核模块修复与扰动测试", "离线 mock 规则后端；非真实 Qwen/DeepSeek 在线模型成绩")
    panels = [
        ("准确率 / Macro-F1", ["基线准确率", "修复准确率", "基线F1", "修复F1"],
         [baseline["accuracy"], audit["accuracy"], baseline["macro_f1"], audit["macro_f1"]], 1.0),
        ("扰动鲁棒性（准确率）", ["干净", "插入空格", "去空格恢复"],
         [robust["clean"]["accuracy"], robust["attacked"]["accuracy"],
          robust["defended_normalize_spaces"]["accuracy"]], 1.0),
    ]
    for pi, (label, cats, vals, ymax) in enumerate(panels):
        x0 = 80 + pi * 650
        y0, y1 = 160, 630
        draw.text((x0, 120), label, font=font(25, True), fill=FG)
        for j in range(6):
            yy = y0 + (y1 - y0) * j / 5
            draw.line((x0, yy, x0 + 560, yy), fill=GRID, width=1)
        step = 560 / len(cats)
        for i, (cat, val) in enumerate(zip(cats, vals)):
            bx0 = x0 + step * i + 18
            bx1 = bx0 + step - 36
            by0 = y1 - (y1 - y0) * val / ymax
            color = [BLUE, TEAL, ORANGE, PURPLE][i % 4]
            draw.rounded_rectangle((bx0, by0, bx1, y1), radius=10, fill=color)
            draw.text(((bx0 + bx1) / 2, y1 + 16), cat, font=font(16), fill=FG, anchor="ma")
            draw.text(((bx0 + bx1) / 2, by0 - 26), f"{val:.3f}", font=font(17, True), fill=FG, anchor="ma")
    image.save(OUT / "fig_audit.png")


def bench_chart():
    m = read_json(ROOT / "runs" / "bench" / "metrics.json")["metrics"]
    vals = [m["before_recompute"]["p95_ms"], m["after_compute"]["p95_ms"],
            m["after_cache_hit"]["p95_ms"]]
    bar_chart("fig_bench.png", "推荐接口服务端 P95 耗时",
              ["优化前\n每请求重算", "优化后\n首次构建", "优化后\n缓存命中"], vals,
              ymax=0.8, ylabel="P95 / ms",
              subtitle=f"缓存命中相对重算路径 P95 约 {m['p95_speedup_recompute_to_cache_hit']}×；"
                       "不含浏览器与网络传输")


def data_chart():
    texts = list(csv.DictReader(open(ROOT / "data" / "texts.csv", encoding="utf-8")))
    inter = list(csv.DictReader(open(ROOT / "data" / "interactions.csv", encoding="utf-8")))
    labels = ["normal", "ad", "abuse", "privacy"]
    counts = [sum(1 for t in texts if t["label"] == l) for l in labels]
    per_user = {}
    for row in inter:
        per_user[row["user_id"]] = per_user.get(row["user_id"], 0) + 1
    counts_user = [per_user.get(f"u{i + 1:04d}", 0) for i in range(320)]
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    title(draw, "数据概览", "D2 文本标签分布与 D1 用户交互数分布")
    # left labels
    x0, y0, y1 = 80, 170, 620
    draw.text((x0, 120), "D2 文本标签", font=font(25, True), fill=FG)
    ymax = max(counts) * 1.2
    for j in range(5):
        yy = y0 + (y1 - y0) * j / 4
        draw.line((x0, yy, x0 + 560, yy), fill=GRID, width=1)
    step = 560 / 4
    for i, (label, val) in enumerate(zip(labels, counts)):
        bx0 = x0 + step * i + 20
        bx1 = bx0 + step - 40
        by0 = y1 - (y1 - y0) * val / ymax
        draw.rounded_rectangle((bx0, by0, bx1, y1), radius=10, fill=BLUE)
        draw.text(((bx0 + bx1) / 2, y1 + 16), label, font=font(18), fill=FG, anchor="ma")
        draw.text(((bx0 + bx1) / 2, by0 - 26), str(val), font=font(18, True), fill=FG, anchor="ma")
    # right histogram
    x0 = 760
    draw.text((x0, 120), "D1 每用户交互数", font=font(25, True), fill=FG)
    bins = list(range(0, 61, 5))
    hist = np.histogram(counts_user, bins=bins)[0]
    ymax = max(hist) * 1.2
    for j in range(5):
        yy = y0 + (y1 - y0) * j / 4
        draw.line((x0, yy, x0 + 560, yy), fill=GRID, width=1)
    step = 560 / len(hist)
    for i, (val, n) in enumerate(zip(hist, range(len(hist)))):
        bx0 = x0 + step * i + 8
        bx1 = bx0 + step - 16
        by0 = y1 - (y1 - y0) * val / ymax
        draw.rounded_rectangle((bx0, by0, bx1, y1), radius=5, fill=TEAL)
    for i in range(0, len(hist), 2):
        draw.text((x0 + step * i + step / 2, y1 + 16), str(bins[i]), font=font(14), fill=MUTED, anchor="ma")
    draw.text((x0 + 280, y1 + 50), "交互数（每 5 条一组）", font=font(17), fill=MUTED, anchor="ma")
    image.save(OUT / "fig_data.png")


def main():
    lr_charts()
    kmeans_chart()
    rec_charts()
    cold_chart()
    audit_chart()
    bench_chart()
    data_chart()
    architecture()
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
