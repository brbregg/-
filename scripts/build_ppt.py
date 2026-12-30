"""生成答辩 PPT（16:9）。"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "docs" / "figures"
TARGET = ROOT / "report" / "答辩PPT_黄琮淇_李尚锦.pptx"

NAVY = RGBColor(0x10, 0x2A, 0x43)
BLUE = RGBColor(0x25, 0x63, 0xEB)
TEAL = RGBColor(0x0D, 0x94, 0x88)
AMBER = RGBColor(0xD9, 0x77, 0x06)
RED = RGBColor(0xDC, 0x26, 0x26)
SLATE = RGBColor(0x47, 0x55, 0x69)
LIGHT = RGBColor(0xF7, 0xF9, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LINE = RGBColor(0xE2, 0xE8, 0xF0)


def rgb_hex(color):
    return "%02X%02X%02X" % (color[0], color[1], color[2])


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text(slide, text, left, top, width, height, size=18, color=NAVY,
             bold=False, align=PP_ALIGN.LEFT, font="Microsoft YaHei",
             anchor=MSO_ANCHOR.TOP, italic=False):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return box


def add_title(slide, title, subtitle=None, number=None):
    # 顶部细色条
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.09))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    add_text(slide, title, 0.55, 0.38, 12.2, 0.62, size=27, color=NAVY, bold=True)
    if subtitle:
        add_text(slide, subtitle, 0.57, 0.98, 12.2, 0.36, size=13, color=SLATE)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0.55, 1.37, Inches(12.2), Inches(0.01))
    line.fill.solid()
    line.fill.fore_color.rgb = LINE
    line.line.fill.background()
    if number is not None:
        add_text(slide, f"{number:02d}", 12.25, 7.07, 0.55, 0.25, size=10, color=SLATE,
                 align=PP_ALIGN.RIGHT)
    add_text(slide, "人工智能课程综合项目 · 2026", 0.55, 7.07, 5.0, 0.25, size=9, color=SLATE)


def add_bullets(slide, items, left, top, width, height, size=16, color=NAVY, space=8):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for index, item in enumerate(items):
        if isinstance(item, tuple):
            text, level = item[:2]
            bold = item[2] if len(item) > 2 else False
        else:
            text, level, bold = item, 0, False
        p = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        p.level = level
        p.space_after = Pt(space)
        r = p.add_run()
        r.text = ("• " if level == 0 else "– ") + text
        r.font.name = "Microsoft YaHei"
        r.font.size = Pt(size if level == 0 else size - 2)
        r.font.bold = bold
        r.font.color.rgb = color if level == 0 else SLATE


def add_picture_fit(slide, path, left, top, width, height):
    image = Image.open(path)
    iw, ih = image.size
    scale = min(width / iw, height / ih)
    new_w, new_h = iw * scale, ih * scale
    x = left + (width - new_w) / 2
    y = top + (height - new_h) / 2
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(new_w), Inches(new_h))


def note(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def card(slide, left, top, width, height, heading, body, accent=BLUE, heading_size=15, body_size=12):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = WHITE
    shape.line.color.rgb = accent
    shape.line.width = Pt(1.2)
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.1)
    tf.margin_bottom = Inches(0.08)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = heading
    r.font.name = "Microsoft YaHei"
    r.font.size = Pt(heading_size)
    r.font.bold = True
    r.font.color.rgb = accent
    p2 = tf.add_paragraph()
    p2.space_before = Pt(4)
    r2 = p2.add_run()
    r2.text = body
    r2.font.name = "Microsoft YaHei"
    r2.font.size = Pt(body_size)
    r2.font.color.rgb = NAVY


def add_table(slide, rows, left, top, width, height, col_widths=None):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    table = shape.table
    for r_idx, row in enumerate(rows):
        for c_idx, value in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.text = ""
            tf = cell.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx > 1 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(value)
            r.font.name = "Microsoft YaHei"
            r.font.size = Pt(12 if r_idx else 13)
            r.font.bold = r_idx == 0
            r.font.color.rgb = WHITE if r_idx == 0 else NAVY
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r_idx == 0 else (LIGHT if r_idx % 2 == 0 else WHITE)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.05)
            cell.margin_bottom = Inches(0.03)
    if col_widths:
        for idx, width in enumerate(col_widths):
            table.columns[idx].width = Inches(width)
    return table


def make():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1 封面
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, NAVY)
    # 装饰
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.0), Inches(1.15), Inches(4.4), Inches(0.08))
    accent.fill.solid()
    accent.fill.fore_color.rgb = RGBColor(0x60, 0xA5, 0xFA)
    accent.line.fill.background()
    add_text(slide, "人工智能课程综合项目", 0.75, 0.62, 8.0, 0.4, 16, RGBColor(0xBF, 0xDB, 0xFE))
    add_text(slide, "面向校园社群的大模型\n推荐与内容审核平台", 0.75, 1.55, 11.8, 1.75, 36, WHITE, True)
    add_text(slide, "设计与优化答辩", 0.77, 3.55, 8.0, 0.55, 22, RGBColor(0x93, 0xC5, 0xFD))
    add_text(slide, "黄琮淇  2025404030615\n李尚锦  2025404030621", 0.77, 4.55, 7.2, 0.85, 16, WHITE)
    add_text(slide, "2026 年 12 月 30 日  ·  代码仓库 github.com/brbregg/-", 0.77, 6.25, 11.0, 0.35, 11,
             RGBColor(0x94, 0xA3, 0xB8))
    note(slide, "开场：介绍题目、两名成员和项目定位。强调默认离线 mock，不把离线结果说成真实在线大模型成绩。")

    # 2 目录
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "汇报结构", "问题 → 系统 → 实验 → 结论", 2)
    items = [
        "01  任务、数据与系统",
        "02  基线问题与修正",
        "03  必做实验：LR / K-Means / 推荐 / 冷启动 / 审核 / 性能",
        "04  选做实验与系统演示",
        "05  分工、结论与复现",
    ]
    for idx, text in enumerate(items):
        y = 1.75 + idx * 0.95
        add_text(slide, text, 1.15, y, 11.2, 0.55, 19, NAVY, idx == 0)
    note(slide, "按五个部分讲，重点放在问题定位、实验结论和可复现证据，不逐页读代码。")

    # 3 任务与约束
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "任务、约束与交付", "两人一组 · 两周 · 可离线演示", 3)
    add_bullets(slide, [
        "在教师给定基线上定位并修正「注释与实现不一致」问题",
        "必做：LR/K-Means 超参实验、SocialMF 冷启动、审核证据与重试降级、P95 优化",
        "选做：推荐多样性、审核扰动鲁棒性",
        "硬约束：双账号交替 40 次提交、分支、有效信息、数字可复现",
        "默认审核后端 mock；真实 API 只保留切换入口，未做联网实测",
    ], 0.7, 1.7, 7.3, 4.4, 17)
    for idx, (big, small, color) in enumerate([
        ("40", "新增交替提交\n20 + 20", BLUE),
        ("18", "页实验报告\n含分工表", TEAL),
        ("200/200", "证据可回原文", AMBER),
    ]):
        card(slide, 8.2 + (idx % 2) * 2.35, 1.7 + (idx // 2) * 2.0, 2.05, 1.55, big, small, color, 28, 11)
    note(slide, "强调不是只交代码：报告中的每个数字都有脚本、seed、产物；两个账号各 20 次新增提交。")

    # 4 数据
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "数据与特征：先看清数据，再做模型", "全部由 scripts/gen_data.py 合成，seed=20260101", 4)
    add_bullets(slide, [
        "D1：5290 条交互，320 用户 × 60 内容，5% 误点噪声",
        "D2：900 条文本，四类；groupB 76 条（8.44%）带噪",
        "D3：971 条带权社交边；D4：5290 条情境特征",
        "文本：unigram 153 维 → unigram+bigram 453 维",
        "bigram 未提升 Macro-F1，主要改善短语线索与可解释性",
    ], 0.65, 1.65, 5.4, 4.4, 15)
    add_picture_fit(slide, FIG / "fig_data.png", 6.15, 1.65, 6.6, 3.9)
    note(slide, "D2 是模板合成语料，重复较多；审核指标仅作为离线流程验收。")

    # 5 架构
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "系统架构：单进程 FastAPI + 可复现实验层", "四个页面：登录 / 发布 / 推荐流 / 审核记录", 5)
    add_picture_fit(slide, FIG / "fig_architecture.png", 0.55, 1.55, 9.0, 5.0)
    add_bullets(slide, [
        "启动预热 S（320×60）",
        "结果缓存 / 批处理",
        "审核 JSON 重试 + 降级",
        "证据 span 回写页面",
    ], 9.75, 1.8, 3.0, 3.7, 14, space=12)
    note(slide, "强调状态都在内存，重启清空；新发布内容会扩列并清空缓存。")

    # 6 基线问题
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "8 处注释不一致：逐条修正并复核", "verify_fixes.py 6/6 通过 · tests 8 项通过", 6)
    cards = [
        ("#1 候选过滤取反", "R[i,j]>0 → R[i,j]==0", BLUE),
        ("#2 证据固定截断", "命中词窗口 + span", BLUE),
        ("#3 mock 配置错误", "补 mock-rule", BLUE),
        ("#4 社交正则反号", "梯度下降 + 归一化", TEAL),
        ("#5 缺 bigram", "153 → 453 维", TEAL),
        ("#6 is_weekend", "改为 is_evening", TEAL),
        ("#7 LR / MF 更新", "按 n 平均 + 旧因子", AMBER),
        ("#8 无重试降级", "3 次尝试 + attempts", AMBER),
    ]
    for idx, (heading, body, color) in enumerate(cards):
        col, row = idx % 2, idx // 2
        card(slide, 0.6 + col * 6.2, 1.65 + row * 1.22, 5.85, 1.0, heading, body, color, 14, 11.5)
    note(slide, "答辩时可随机抽一条：例如 #4 说明梯度方向，或 #1 说明离线评测与线上候选口径不一致。")

    # 7 LR
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "逻辑回归：最高分不等于应选参数", "5 折 × 3 seed，75 次训练", 7)
    add_picture_fit(slide, FIG / "fig_lr_grid.png", 0.5, 1.5, 6.9, 4.3)
    add_bullets(slide, [
        "最高 C=1.0：Macro-F1 0.9067 ± 0.0209",
        "1-SE 选 C=0.1：0.8964 ± 0.0244",
        "差距 0.0103 < 1 个标准差 0.0209",
        "正则更强（l2=10），模型更保守",
        "基线 LR 0.8235 → 修正后 0.8964",
    ], 7.65, 1.65, 5.1, 4.0, 15, space=10)
    note(slide, "解释 1-SE 规则：不是选最高，而是在统计上不劣于最优的候选中选更强正则。")

    # 8 KMeans
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "K-Means：用户画像上的 k 选择", "4 维画像 · k=2..8 · 5 个 seed", 8)
    add_picture_fit(slide, FIG / "fig_kmeans.png", 0.5, 1.55, 6.9, 4.2)
    add_bullets(slide, [
        "k=4：轮廓系数 0.2989 ± 0.0029",
        "簇大小 111 / 52 / 91 / 66",
        "高频核心 / Web 低活跃 /",
        "移动端低晚间 / 夜间用户",
        "给定基线用交互向量，k=2 为 0.1432",
        "特征空间不同，不能直接对比",
    ], 7.65, 1.65, 5.1, 4.3, 14, space=8)
    note(slide, "如果老师问为什么和任务书 0.2712 不同：说明任务书正文与 reports 本来就不一致，且特征表示不同。")

    # 9 推荐
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "推荐对比：ItemKNN 仍最优，SocialMF 超过 MF", "修复后 8:2 留出，seed=42", 9)
    add_picture_fit(slide, FIG / "fig_recommend.png", 0.5, 1.55, 6.8, 4.2)
    add_bullets(slide, [
        "ItemKNN P@10 = 0.2153（最好）",
        "SocialMF 0.1422 → 0.1856",
        "MF = 0.1791",
        "自然冷 SocialMF = 0.025",
        "修正：符号、归一化、旧因子更新",
    ], 7.6, 1.65, 5.2, 4.0, 15, space=11)
    note(slide, "SocialMF 的提升来自修正 #4 与 #7；不要说过度结论，ItemKNN 仍然最好。")

    # 10 冷启动
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "冷启动：社交正则为什么不直接产生偏好", "自然冷 20 人 + 强制全冷 20 人 × 5 seed", 10)
    add_picture_fit(slide, FIG / "fig_cold.png", 0.5, 1.55, 6.9, 4.2)
    add_bullets(slide, [
        "自然冷 SocialMF 0.01 → 0.025",
        "alpha 0–2 扫描无稳定增益",
        "零交互用户评分项没有梯度",
        "社交正则只平滑向量，不注入偏好",
        "强制全冷：0.034 → 0.077 → 0.086",
        "邻居画像 + item-item 扩散",
    ], 7.65, 1.65, 5.1, 4.1, 14, space=8)
    note(slide, "强调 20 用户、离散 P@10，未做显著性检验；自然冷和强制全冷协议不可混用。")

    # 11 审核
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "审核：结构化、可回溯、可降级", "默认 mock 规则后端，非真实在线大模型成绩", 11)
    add_picture_fit(slide, FIG / "fig_audit.png", 0.5, 1.55, 6.9, 4.2)
    add_bullets(slide, [
        "基线 0.8250 / 0.8091 / 96/200",
        "修复 0.9200 / 0.9147 / 200/200",
        "证据 span[start:end] 可回查",
        "非法 JSON 重试 3 次后降级",
        "空格扰动：0.675 → 去空格恢复 0.92",
        "限制：D2 模板重复，无真实 API",
    ], 7.65, 1.65, 5.1, 4.2, 14, space=8)
    note(slide, "证据回溯与重试降级是必做；真实性边界必须讲清楚。")

    # 12 性能
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "性能：预热打分矩阵 + 缓存 + 批处理", "服务端进程内 P95，不含网络与浏览器", 12)
    add_picture_fit(slide, FIG / "fig_bench.png", 0.5, 1.55, 6.9, 4.2)
    add_bullets(slide, [
        "优化前 0.705 ms",
        "首次构建 0.200 ms",
        "缓存命中 0.173 ms",
        "P95 约 4.08× 提升",
        "批处理 20 用户：0.1767 ms/用户",
    ], 7.65, 1.65, 5.1, 4.0, 15, space=10)
    note(slide, "强调测量范围，不把进程内小规模数字说成生产级端到端性能。")

    # 13 选做 + 演示
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "选做与演示：多样性、鲁棒性与四页面", "ItemKNN 覆盖 1.0 · 扰动逃逸 54.4%", 13)
    card(slide, 0.6, 1.65, 5.9, 1.75, "推荐多样性", "覆盖率 1.0000\nILD 0.3943 · 新颖性 1.8391", TEAL, 17, 13)
    card(slide, 0.6, 3.7, 5.9, 1.75, "审核扰动", "干净 0.92 → 插入空格 0.675\n去空格恢复 0.92", AMBER, 17, 13)
    add_bullets(slide, [
        "u0081 登录，查看个性化推荐",
        "发布违规广告：ad + 证据 + 拦截",
        "发布正常内容：normal + 入池 + 缓存失效",
        "推荐流：理由、证据、fallback 标记",
        "审核记录：标签、置信度、证据",
    ], 6.95, 1.65, 5.7, 4.6, 15, space=8)
    note(slide, "演示时用 u0081，不要只用已读完全部 60 条的 u0001。")

    # 14 分工
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "分工与贡献：各 50%", "两人共同完成需求、接口、复核与答辩准备", 14)
    rows = [
        ["学号", "姓名", "主要分工", "贡献占比"],
        ["2025404030615", "黄琮淇", "数据与特征、LR/K-Means、基线核验、报告统稿", "50%"],
        ["2025404030621", "李尚锦", "推荐与冷启动、审核与降级、缓存压测、PPT 与演示", "50%"],
        ["—", "两人共同", "需求、接口冻结、复核、问题定位、答辩", "—"],
    ]
    add_table(slide, rows, 0.7, 1.65, 11.95, 2.65, [1.7, 1.35, 6.4, 1.5])
    add_bullets(slide, [
        "Git：两个账号交替，新增 40 次提交，各 20 次",
        "含 feature 分支、有效类型前缀与产物路径",
        "所有实验数字可回溯到 configs/ + runs/",
    ], 0.8, 4.65, 11.8, 1.6, 14, space=6)
    note(slide, "分工与贡献占比要能对应到实际工作；Git 历史与报告一致。")

    # 15 结论
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, LIGHT)
    add_title(slide, "结论、局限与下一步", "可复现优先，不夸大结果", 15)
    add_bullets(slide, [
        "修正 8 类问题并留下 6 项核验 + 8 项单测",
        "LR/K-Means：选参规则与超参数结果可复现",
        "SocialMF 修正后超过 MF，冷启动仍需邻域注入",
        "审核闭环完成，但 mock 不是真实大模型",
        "缓存/批处理将 P95 提升约 4.08×（服务端）",
    ], 0.7, 1.65, 6.2, 4.1, 15, space=9)
    add_bullets(slide, [
        "未做：真实 API 评测、显著性检验、在线 A/B",
        "未做：数据库持久化、生产监控、端到端压测",
        "下一步：真实模型采样 + 双人标注 Kappa",
    ], 7.0, 1.75, 5.6, 3.1, 14, space=9)
    note(slide, "结尾回到证据：课程检查随机抽两处现场复现，重点准备 LR、K-Means、证据和冷启动。")

    # 16 谢谢
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, NAVY)
    add_text(slide, "谢谢", 0.8, 2.0, 4.0, 1.2, 54, WHITE, True)
    add_text(slide, "请老师和同学批评指正", 0.85, 3.25, 10.0, 0.6, 22, RGBColor(0xBF, 0xDB, 0xFE))
    add_text(slide, "代码与实验：https://github.com/brbregg/-", 0.85, 4.45, 10.5, 0.5, 14,
             RGBColor(0x94, 0xA3, 0xB8))
    add_text(slide, "黄琮淇 2025404030615  ·  李尚锦 2025404030621", 0.85, 5.25, 10.8, 0.4, 13, WHITE)
    note(slide, "留出问答时间；准备被抽到的复现命令：scripts/verify_fixes.py、scripts/repro.py、pytest/unittest。")

    prs.core_properties.title = "面向校园社群的大模型推荐与内容审核平台答辩"
    prs.core_properties.author = "黄琮淇、李尚锦"
    prs.core_properties.subject = "人工智能课程综合项目"
    prs.save(TARGET)
    print(TARGET)


if __name__ == "__main__":
    make()
