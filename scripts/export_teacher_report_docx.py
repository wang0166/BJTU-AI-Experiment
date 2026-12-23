"""Build the teacher-facing Word report from the old-template Markdown source."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/report/专题研究报告_木材表面缺陷八分类.md"
OUTPUT = ROOT / "docs/report/专题研究报告_木材表面缺陷八分类.docx"

EAST_ASIA = "宋体"
EAST_ASIA_HEADING = "黑体"
WESTERN = "Times New Roman"


def set_run_font(run, *, size: float, bold: bool = False, east_asia: str = EAST_ASIA,
                 western: str = WESTERN, italic: bool = False) -> None:
    run.font.name = western
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east_asia)


def set_style_font(style, *, size: float, bold: bool = False,
                   east_asia: str = EAST_ASIA, western: str = WESTERN) -> None:
    style.font.name = western
    style.font.size = Pt(size)
    style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    rpr.rFonts.set(qn("w:eastAsia"), east_asia)


def add_inline(paragraph, text: str, *, size: float = 12, bold: bool = False,
               east_asia: str = EAST_ASIA, western: str = WESTERN) -> None:
    """Render **bold** and `inline code` spans into a paragraph."""
    pattern = re.compile(r"\*\*(.+?)\*\*|`([^`]+)`")
    cursor = 0
    for match in pattern.finditer(text):
        if match.start() > cursor:
            run = paragraph.add_run(text[cursor:match.start()])
            set_run_font(run, size=size, bold=bold, east_asia=east_asia, western=western)
        if match.group(1) is not None:
            run = paragraph.add_run(match.group(1))
            set_run_font(run, size=size, bold=True, east_asia=east_asia, western=western)
        else:
            run = paragraph.add_run(match.group(2))
            set_run_font(run, size=size, bold=bold, east_asia=EAST_ASIA, western="Consolas")
        cursor = match.end()
    if cursor < len(text):
        run = paragraph.add_run(text[cursor:])
        set_run_font(run, size=size, bold=bold, east_asia=east_asia, western=western)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_table_margins(table, *, left: float = 0.06, right: float = 0.06,
                      top: float = 0.02, bottom: float = 0.02) -> None:
    """Use compact cell margins so the eight-column layer tables fit the template width."""
    tbl_pr = table._tbl.tblPr
    cell_mar = OxmlElement("w:tblCellMar")
    for side, value in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(round(value * 567)))
        node.set(qn("w:type"), "dxa")
        cell_mar.append(node)
    tbl_pr.append(cell_mar)


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("第 ")
    set_run_font(run, size=9, east_asia=EAST_ASIA)
    field_run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    field_run._r.append(begin)
    field_run._r.append(instruction)
    field_run._r.append(end)
    run = paragraph.add_run(" 页")
    set_run_font(run, size=9, east_asia=EAST_ASIA)


def add_hyperlink(paragraph, text: str, url: str, *, size: float = 14) -> None:
    """Insert an external hyperlink with the same font family as the cover text."""
    relationship_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship_id)
    run = OxmlElement("w:r")
    run_properties = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), WESTERN)
    fonts.set(qn("w:hAnsi"), WESTERN)
    fonts.set(qn("w:eastAsia"), EAST_ASIA)
    run_properties.append(fonts)
    run_size = OxmlElement("w:sz")
    run_size.set(qn("w:val"), str(int(size * 2)))
    run_properties.append(run_size)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    run_properties.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    run_properties.append(underline)
    run.append(run_properties)
    text_node = OxmlElement("w:t")
    text_node.set(qn("xml:space"), "preserve")
    text_node.text = text
    run.append(text_node)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def parse_front_matter(lines: list[str]) -> tuple[dict, list[str]]:
    if not lines or lines[0].strip() != "---":
        raise ValueError("老师报告源文件缺少 front matter")
    end = next(index for index in range(1, len(lines)) if lines[index].strip() == "---")
    front_matter = lines[1:end]
    body = lines[end + 1:]
    data: dict = {"members": []}
    current_member = None
    for raw in front_matter:
        if raw.startswith("  - "):
            current_member = {}
            data["members"].append(current_member)
            key, _, value = raw[4:].partition(":")
            current_member[key.strip()] = value.strip().strip('"')
        elif raw.startswith("    ") and current_member is not None:
            key, _, value = raw.strip().partition(":")
            current_member[key.strip()] = value.strip().strip('"')
        elif ":" in raw:
            key, _, value = raw.partition(":")
            parsed_value = value.strip().strip('"')
            if key.strip() == "members":
                data["members"] = []
            else:
                data[key.strip()] = parsed_value
    return data, body


def split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def table_widths(header: list[str]) -> list[float] | None:
    if header and header[0] == "成员":
        return [1.6, 2.1, 2.1, 2.1, 2.1, 2.1, 2.1]
    if header and header[0] == "层号":
        return [2.4, 1.9, 1.4, 1.0, 1.1, 1.3, 2.1, 2.4]
    if header and header[0] == "类别 ID":
        return [1.5, 2.3, 1.9, 1.9, 1.9, 1.9]
    if header and header[0] == "模型" and "配置" in header:
        return [2.1, 3.5, 1.7, 1.6, 1.6, 1.5, 1.6]
    if header and header[0] == "模型":
        return [2.1, 3.5, 1.7, 1.6, 1.6, 1.5, 1.6]
    if header and header[0] == "类别":
        return [2.8, 1.6, 5.0, 5.0]
    return None


def add_table(doc, rows: list[list[str]], *, font_size: float = 8.5) -> None:
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_table_margins(table)
    widths = table_widths(rows[0])
    if widths is not None:
        table.autofit = False
        for column_index, width in enumerate(widths):
            table.columns[column_index].width = Cm(width)
            for cell in table.columns[column_index].cells:
                cell.width = Cm(width)
    for row_index, row_values in enumerate(rows):
        row = table.rows[row_index]
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        if row_index == 0:
            repeat = OxmlElement("w:tblHeader")
            tr_pr.append(repeat)
        for column_index in range(len(rows[0])):
            cell = row.cells[column_index]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.0
            if row_index == 0:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            value = row_values[column_index] if column_index < len(row_values) else ""
            add_inline(paragraph, value, size=font_size, bold=(row_index == 0))
            if row_index == 0:
                shade_cell(cell, "F2F2F2")


def add_cover(doc, data: dict) -> None:
    for text in ("《人工智能基础》", "实验报告"):
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        run = paragraph.add_run(text)
        set_run_font(run, size=24, bold=True, east_asia=EAST_ASIA_HEADING, western="Arial")
    doc.add_paragraph()

    project = doc.add_paragraph()
    project.paragraph_format.space_after = Pt(8)
    label = project.add_run("项目名称：")
    set_run_font(label, size=18)
    value = project.add_run(data.get("project_name", ""))
    set_run_font(value, size=18)

    link = doc.add_paragraph()
    link.paragraph_format.space_after = Pt(8)
    label = link.add_run("项目地址链接：")
    set_run_font(label, size=14)
    project_link = data.get("project_link", "")
    if project_link:
        add_hyperlink(link, project_link, project_link, size=14)
    doc.add_paragraph()

    members = data.get("members", [])
    rows = [["成员", *[member["role"] for member in members]],
            ["学号", *[member.get("student_id", "") for member in members]],
            ["姓名", *[member.get("name", "") for member in members]]]
    add_table(doc, rows, font_size=9.5)
    doc.add_page_break()


def create_styles(doc: Document) -> dict[str, str]:
    normal = doc.styles["Normal"]
    set_style_font(normal, size=12)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_after = Pt(0)

    body = doc.styles.add_style("报告正文", WD_STYLE_TYPE.PARAGRAPH)
    body.base_style = normal
    set_style_font(body, size=12)
    body.paragraph_format.first_line_indent = Cm(0.85)
    body.paragraph_format.line_spacing = 1.25
    body.paragraph_format.space_after = Pt(4)

    first = doc.styles.add_style("一级标题", WD_STYLE_TYPE.PARAGRAPH)
    first.base_style = normal
    set_style_font(first, size=16, bold=True, east_asia=EAST_ASIA_HEADING, western="Arial")
    first.paragraph_format.space_before = Pt(14)
    first.paragraph_format.space_after = Pt(8)
    first.paragraph_format.keep_with_next = True

    second = doc.styles.add_style("二级标题", WD_STYLE_TYPE.PARAGRAPH)
    second.base_style = normal
    set_style_font(second, size=14, bold=True, east_asia=EAST_ASIA_HEADING, western="Arial")
    second.paragraph_format.space_before = Pt(10)
    second.paragraph_format.space_after = Pt(4)
    second.paragraph_format.keep_with_next = True

    third = doc.styles.add_style("三级标题", WD_STYLE_TYPE.PARAGRAPH)
    third.base_style = normal
    set_style_font(third, size=12, bold=True, east_asia=EAST_ASIA_HEADING, western="Arial")
    third.paragraph_format.space_before = Pt(8)
    third.paragraph_format.space_after = Pt(2)
    third.paragraph_format.keep_with_next = True

    caption = doc.styles.add_style("表题", WD_STYLE_TYPE.PARAGRAPH)
    caption.base_style = normal
    set_style_font(caption, size=10.5, bold=True)
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_before = Pt(6)
    caption.paragraph_format.space_after = Pt(3)
    caption.paragraph_format.keep_with_next = True

    figure_caption = doc.styles.add_style("图题", WD_STYLE_TYPE.PARAGRAPH)
    figure_caption.base_style = normal
    set_style_font(figure_caption, size=10.5, bold=True)
    figure_caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    figure_caption.paragraph_format.space_before = Pt(0)
    figure_caption.paragraph_format.space_after = Pt(6)

    figure = doc.styles.add_style("报告图片", WD_STYLE_TYPE.PARAGRAPH)
    figure.base_style = normal
    figure.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    figure.paragraph_format.space_before = Pt(6)
    figure.paragraph_format.space_after = Pt(0)
    figure.paragraph_format.keep_with_next = True
    figure.paragraph_format.line_spacing = 1.0

    item = doc.styles.add_style("条目", WD_STYLE_TYPE.PARAGRAPH)
    item.base_style = normal
    item.paragraph_format.left_indent = Cm(0.75)
    item.paragraph_format.first_line_indent = Cm(-0.35)
    item.paragraph_format.line_spacing = 1.25
    item.paragraph_format.space_after = Pt(2)

    return {"body": "报告正文", "first": "一级标题", "second": "二级标题",
            "third": "三级标题", "caption": "表题", "figcaption": "图题",
            "figure": "报告图片", "item": "条目"}


def main() -> None:
    data, body = parse_front_matter(SOURCE.read_text(encoding="utf-8").splitlines())

    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.175)
    section.right_margin = Cm(3.175)
    section.header_distance = Cm(1.2)
    section.footer_distance = Cm(1.25)

    styles = create_styles(doc)

    section.different_first_page_header_footer = True
    add_page_number(section.footer.paragraphs[0])

    doc.core_properties.title = data.get("project_name", "")
    doc.core_properties.subject = "《人工智能基础》专题研究报告"
    doc.core_properties.author = "刘毅 等"

    add_cover(doc, data)

    index = 0
    while index < len(body):
        raw = body[index]
        stripped = raw.strip()
        if not stripped:
            index += 1
            continue
        if stripped == "---":
            index += 1
            continue
        image_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if image_match:
            image_path = (SOURCE.parent / image_match.group(2)).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(f"Report image is missing: {image_path}")
            paragraph = doc.add_paragraph(style=styles["figure"])
            run = paragraph.add_run()
            run.add_picture(str(image_path), width=Cm(14.2))
            index += 1
            continue
        if stripped.startswith("|"):
            table_lines: list[str] = []
            while index < len(body) and body[index].strip().startswith("|"):
                table_lines.append(body[index].strip())
                index += 1
            rows = [split_table_row(line) for line in table_lines]
            rows = [row for row in rows if not all(re.fullmatch(r":?-{2,}:?", cell) for cell in row)]
            if rows:
                add_table(doc, rows, font_size=7.5 if rows[0][0] == "层号" else 8.5)
            continue
        if stripped.startswith("#"):
            match = re.match(r"^(#{2,4})\s+(.*)$", stripped)
            if match:
                level = len(match.group(1)) - 1
                style = {1: styles["first"], 2: styles["second"], 3: styles["third"]}.get(level)
                if style:
                    paragraph = doc.add_paragraph(style=style)
                    add_inline(paragraph, match.group(2), size={1: 16, 2: 14, 3: 12}[level],
                               bold=True, east_asia=EAST_ASIA_HEADING, western="Arial")
            index += 1
            continue
        if stripped.startswith("**表 "):
            paragraph = doc.add_paragraph(style=styles["caption"])
            add_inline(paragraph, stripped, size=10.5)
            index += 1
            continue
        if stripped.startswith("**图 "):
            paragraph = doc.add_paragraph(style=styles["figcaption"])
            add_inline(paragraph, stripped, size=10.5)
            index += 1
            continue
        if stripped.startswith("- "):
            paragraph = doc.add_paragraph(style=styles["item"])
            add_inline(paragraph, "• " + stripped[2:], size=12)
            index += 1
            continue
        if re.match(r"^\d+\.\s+", stripped):
            paragraph = doc.add_paragraph(style=styles["item"])
            add_inline(paragraph, stripped, size=12)
            index += 1
            continue
        paragraph = doc.add_paragraph(style=styles["body"])
        add_inline(paragraph, stripped, size=12)
        index += 1

    doc.save(OUTPUT)
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
