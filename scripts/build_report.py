"""将 report/report.md 转为排版后的 DOCX（随后由 office 工具转 PDF）。"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "report" / "report.md"
TARGET = ROOT / "report" / "实验报告_黄琮淇_李尚锦.docx"


def set_run_font(run, name="宋体", size=None, bold=None, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def shade(cell, hex_color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def add_inline(paragraph, text, size=None):
    """支持 **粗体** 与 `行内代码` 两种行内标记。"""
    parts = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2])
            set_run_font(run, bold=True, size=size)
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            set_run_font(run, name="Consolas", size=(size or 10) - 0.5)
            run.font.color.rgb = RGBColor(0xA1, 0x2A, 0x2A)
        else:
            run = paragraph.add_run(part)
            set_run_font(run, size=size)


def add_page_number(paragraph):
    run = paragraph.add_run("第 ")
    set_run_font(run, size=9)
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run._r.append(fld_begin)
    run2 = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    run2._r.append(instr)
    run3 = paragraph.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run3._r.append(fld_end)
    run = paragraph.add_run(" 页")
    set_run_font(run, size=9)


def add_cover(doc):
    # 留出上方空白，让封面不拥挤
    for _ in range(4):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("人工智能课程综合项目")
    set_run_font(run, name="微软雅黑", size=16, color="44546A")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    run = p.add_run("面向校园社群的大模型\n推荐与内容审核平台")
    set_run_font(run, name="微软雅黑", size=28, bold=True, color="1F3864")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(14)
    run = p.add_run("设计与优化实验报告")
    set_run_font(run, name="微软雅黑", size=20, color="2E75B6")

    for _ in range(2):
        doc.add_paragraph()

    table = doc.add_table(rows=3, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    rows = [("小组成员", "黄琮淇（2025404030615）、李尚锦（2025404030621）"),
            ("贡献占比", "两人各 50%"),
            ("完成日期", "2026 年 12 月 30 日")]
    for row, (key, value) in zip(table.rows, rows):
        row.cells[0].text = key
        row.cells[1].text = value
        for cell in row.cells:
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:
                    set_run_font(r, size=10.5)

    for _ in range(2):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("源代码仓库：https://github.com/brbregg/-")
    set_run_font(run, name="Consolas", size=9, color="595959")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("本报告中的审核结果来自离线 mock 规则后端，不代表真实在线大模型成绩。")
    set_run_font(run, size=9, color="7F7F7F")


def add_toc(doc, lines):
    doc.add_page_break()
    p = doc.add_paragraph(style="Heading 1")
    p.add_run("目录")
    headings = []
    for line in lines:
        if line.startswith("# ") and not line.startswith("## "):
            headings.append((1, line[2:].strip()))
    for level, text in headings:
        if text in ("摘要", "目录"):
            # 摘要保留在目录，目录自身不列
            if text == "目录":
                continue
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.0 if level == 1 else 0.75)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(text)
        set_run_font(run, name="微软雅黑" if level == 1 else "宋体",
                     size=11 if level == 1 else 10, bold=level == 1)


def add_table(doc, rows):
    cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for r_idx, row in enumerate(rows):
        for c_idx in range(cols):
            text = row[c_idx] if c_idx < len(row) else ""
            cell = table.cell(r_idx, c_idx)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            add_inline(p, text.replace("<br>", " "), size=8.5 if cols >= 5 else 9)
            for run in p.runs:
                if r_idx == 0:
                    run.bold = True
                set_run_font(run, size=8.5 if cols >= 5 else 9, bold=(r_idx == 0))
            if r_idx == 0:
                shade(cell, "D9E2F3")
    doc.add_paragraph()


def build():
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.1)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.0)
    section.different_first_page_header_footer = True

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "宋体"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(3)

    for name, size in [("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)]:
        style = styles[name]
        style.font.name = "微软雅黑"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(6)

    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number(footer_p)

    add_cover(doc)
    add_toc(doc, lines)

    doc.add_page_break()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        if line == "<!-- pagebreak -->":
            doc.add_page_break()
            i += 1
            continue
        if line.startswith("```"):
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code_line = lines[i].rstrip()
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.6)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                run = p.add_run(code_line if code_line else " ")
                set_run_font(run, name="Consolas", size=8.5)
                i += 1
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1]):
            table_rows = []
            header = [c.strip() for c in line.strip("|").split("|")]
            table_rows.append(header)
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                table_rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            add_table(doc, table_rows)
            continue
        image = re.match(r"!\[(.*?)\]\((.*?)\)", line)
        if image:
            path = ROOT / image.group(2)
            if path.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(2)
                run = p.add_run()
                run.add_picture(str(path), width=Inches(5.9))
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap.paragraph_format.space_after = Pt(6)
                r = cap.add_run(image.group(1))
                set_run_font(r, size=8.5, color="595959")
            i += 1
            continue
        if line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=3)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=2)
        elif line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=1)
        elif line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_inline(p, line[2:].strip())
        elif re.match(r"^\d+\.\s", line):
            # 手动编号，避免 Word 自动编号跨列表连续累加。
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.74)
            p.paragraph_format.first_line_indent = Cm(-0.74)
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, line)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Cm(0.74)
            add_inline(p, line)
        i += 1

    doc.core_properties.title = "面向校园社群的大模型推荐与内容审核平台设计与优化实验报告"
    doc.core_properties.subject = "人工智能课程综合项目"
    doc.core_properties.author = "黄琮淇、李尚锦"
    doc.core_properties.keywords = "推荐系统, SocialMF, 冷启动, 内容审核, 可复现实验"
    doc.save(TARGET)
    print(TARGET)


if __name__ == "__main__":
    build()
