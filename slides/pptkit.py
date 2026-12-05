# Author: junmin
"""Small drawing kit on top of python-pptx: title bars, boxes, arrows, tables, code blocks, charts (all native shapes,
so every diagram stays editable in PowerPoint / Keynote)."""

from __future__ import annotations

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

W, H = 13.333, 7.5


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h.lstrip("#"))


NAVY, INK, GREY, LIGHT, WHITE = rgb("1F2A44"), rgb("1E293B"), rgb("64748B"), rgb("F1F5F9"), rgb("FFFFFF")
TEAL, ORANGE, BLUE, PURPLE, GREEN, RED, YELLOW, PINK = (rgb(c) for c in (
    "0EA5A4", "F59E0B", "3B82F6", "8B5CF6", "22C55E", "EF4444", "EAB308", "EC4899"))
PALE = {  # light fills for boxes
    "teal": rgb("CCFBF1"), "orange": rgb("FEF3C7"), "blue": rgb("DBEAFE"), "purple": rgb("EDE9FE"),
    "green": rgb("DCFCE7"), "red": rgb("FEE2E2"), "grey": rgb("E2E8F0"), "pink": rgb("FCE7F3"), "yellow": rgb("FEF9C3"),
}
STRONG = {"teal": TEAL, "orange": ORANGE, "blue": BLUE, "purple": PURPLE, "green": GREEN, "red": RED,
          "grey": GREY, "pink": PINK, "yellow": YELLOW}
MONO = "Menlo"
FONT = "Arial"


class Deck:
    def __init__(self, title: str):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.title = title
        self.n = 0

    # ---------------- slides ----------------
    def slide(self, title: str, subtitle: str | None = None, section: str | None = None, notes: str | None = None):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(W), Inches(0.95))
        _fill(bar, NAVY)
        text(s, 0.45, 0.12, 10.5, 0.55, title, 26, WHITE, bold=True)
        if subtitle:
            text(s, 0.47, 0.58, 11.5, 0.35, subtitle, 13, rgb("CBD5E1"))
        if section:
            text(s, 10.3, 0.2, 2.6, 0.4, section.upper(), 10, TEAL, bold=True, align=PP_ALIGN.RIGHT)
        text(s, 0.45, 7.1, 8, 0.3, self.title, 9, GREY)
        text(s, 12.2, 7.1, 0.8, 0.3, str(self.n), 9, GREY, align=PP_ALIGN.RIGHT)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def cover(self, title: str, subtitle: str, footer: str, notes: str | None = None):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(W), Inches(H))
        _fill(bg, NAVY)
        stripe = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(4.55), Inches(W), Inches(0.08))
        _fill(stripe, TEAL)
        text(s, 0.8, 1.7, 11.5, 1.2, title, 44, WHITE, bold=True)
        text(s, 0.8, 3.0, 11.5, 1.2, subtitle, 20, rgb("CBD5E1"))
        text(s, 0.8, 5.0, 11.5, 1.0, footer, 14, rgb("94A3B8"))
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def divider(self, title: str, subtitle: str = ""):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(W), Inches(H))
        _fill(bg, rgb("0F172A"))
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(3.1), Inches(0.12), Inches(1.3))
        _fill(bar, TEAL)
        text(s, 1.15, 2.95, 11, 0.9, title, 36, WHITE, bold=True)
        if subtitle:
            text(s, 1.15, 3.8, 11, 0.8, subtitle, 16, rgb("94A3B8"))
        return s

    def save(self, path):
        self.prs.save(path)


# ---------------- primitives ----------------
def _fill(shape, color):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()


def text(s, x, y, w, h, t, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, font=None, anchor=MSO_ANCHOR.TOP,
         italic=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, line in enumerate(str(t).split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        f = r.font
        f.size, f.bold, f.italic = Pt(size), bold, italic
        f.color.rgb = color
        f.name = font or FONT
    return tb


def box(s, x, y, w, h, t, color="blue", size=12, bold=False, strong=False, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        txt=None, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, outline=True, font=None):
    """A labelled box. First line of `t` is bold when the text has several lines."""
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = 0.12
    sh.fill.solid()
    sh.fill.fore_color.rgb = STRONG[color] if strong else PALE[color]
    if outline:
        sh.line.color.rgb = STRONG[color]
        sh.line.width = Pt(1.25)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right"):
        setattr(tf, m, Inches(0.06))
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    lines = str(t).split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size if i == 0 else max(size - 2, 8))
        r.font.bold = bold or (i == 0 and len(lines) > 1)
        r.font.color.rgb = txt or (WHITE if strong else INK)
        r.font.name = font or FONT
    return sh


def arrow(s, x1, y1, x2, y2, color=GREY, width=1.75, label=None, label_size=10, both=False, dash=False):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    if dash:
        d = etree.SubElement(ln, qn("a:prstDash"))
        d.set("val", "dash")
    if both:
        etree.SubElement(ln, qn("a:headEnd")).set("type", "triangle")
    etree.SubElement(ln, qn("a:tailEnd")).set("type", "triangle")
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        text(s, mx - 1.2, my - 0.32, 2.4, 0.3, label, label_size, GREY, align=PP_ALIGN.CENTER, italic=True)
    return c


def edge(sh, side: str):
    """Midpoint of a shape edge in inches: side in top/bottom/left/right."""
    x, y, w, h = (Emu(v).inches for v in (sh.left, sh.top, sh.width, sh.height))
    return {"top": (x + w / 2, y), "bottom": (x + w / 2, y + h), "left": (x, y + h / 2), "right": (x + w, y + h / 2)}[side]


def link(s, a, b, sa="right", sb="left", **kw):
    (x1, y1), (x2, y2) = edge(a, sa), edge(b, sb)
    return arrow(s, x1, y1, x2, y2, **kw)


def bullets(s, x, y, w, h, items, size=15, color=INK, gap=4, bullet="•"):
    """items: str or (str, level). Level-1 items are smaller and indented."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        t, lvl = (it, 0) if isinstance(it, str) else it
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        mark = bullet if lvl == 0 else "–"
        r = p.add_run()
        r.text = f"{'      ' * lvl}{mark} " if mark else ""
        r.font.size = Pt(size - 2 * lvl)
        r.font.color.rgb = TEAL if lvl == 0 else GREY
        r.font.bold = True
        r.font.name = FONT
        _rich(p, t, size - 2 * lvl, color)
    return tb


def _rich(p, t, size, color):
    """`code` spans in monospace, **bold** spans in bold."""
    import re

    for part in re.split(r"(`[^`]+`|\*\*[^*]+\*\*)", t):
        if not part:
            continue
        r = p.add_run()
        if part.startswith("`"):
            r.text, r.font.name, r.font.color.rgb = part[1:-1], MONO, rgb("0F766E")
            r.font.size = Pt(size - 1)
        elif part.startswith("**"):
            r.text, r.font.bold, r.font.color.rgb, r.font.name = part[2:-2], True, color, FONT
            r.font.size = Pt(size)
        else:
            r.text, r.font.color.rgb, r.font.name = part, color, FONT
            r.font.size = Pt(size)


def code(s, x, y, w, h, t, size=11, title=None):
    if title:
        text(s, x, y - 0.3, w, 0.3, title, 11, GREY, bold=True)
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    _fill(sh, rgb("0F172A"))
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.08)
    for i, line in enumerate(t.strip("\n").split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = line if line else " "
        r.font.name, r.font.size = MONO, Pt(size)
        r.font.color.rgb = rgb("94A3B8") if line.lstrip().startswith("#") else rgb("E2E8F0")
    return sh


def table(s, x, y, w, rows, widths=None, size=11, header="1F2A44", row_h=0.32, zebra=True, first_bold=True):
    nr, nc = len(rows), len(rows[0])
    gt = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr)).table
    widths = widths or [w / nc] * nc
    for j, cw in enumerate(widths):
        gt.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        gt.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = gt.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = ""
            _rich(p, str(val), size, WHITE if i == 0 else INK)
            if i == 0 or (first_bold and j == 0):
                for r in p.runs:
                    r.font.bold = True
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(header) if i == 0 else (LIGHT if zebra and i % 2 == 0 else WHITE)
    return gt


def bar_chart(s, x, y, w, h, categories, series: dict, title=None, horizontal=True, colors=None, legend=False,
              labels=True, font=10, vmax=None):
    data = CategoryChartData()
    data.categories = categories
    for name, vals in series.items():
        data.add_series(name, vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
    if title:
        ch.has_title = True
        ch.chart_title.text_frame.text = title
        ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
    else:
        ch.has_title = False
    ch.font.size = Pt(font)
    for i, ser in enumerate(ch.plots[0].series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = (colors or [TEAL, ORANGE, BLUE, PURPLE])[i % 4]
    if labels:
        pl = ch.plots[0]
        pl.has_data_labels = True
        pl.data_labels.font.size = Pt(font)
        pl.data_labels.number_format = "0"
        pl.data_labels.number_format_is_linked = False
    ch.plots[0].gap_width = 60
    if vmax:
        ch.value_axis.maximum_scale = vmax
    return ch


def doughnut(s, x, y, w, h, categories, values, title=None, colors=None):
    data = CategoryChartData()
    data.categories = categories
    data.add_series("share", values)
    ch = s.shapes.add_chart(XL_CHART_TYPE.DOUGHNUT, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.RIGHT
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(10)
    if title:
        ch.has_title = True
        ch.chart_title.text_frame.text = title
        ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
    pts = ch.plots[0].series[0].points
    cols = colors or [TEAL, ORANGE, BLUE, PURPLE, GREEN, RED, YELLOW, PINK, GREY]
    for i in range(len(values)):
        pts[i].format.fill.solid()
        pts[i].format.fill.fore_color.rgb = cols[i % len(cols)]
    pl = ch.plots[0]
    pl.has_data_labels = True
    pl.data_labels.font.size = Pt(10)
    pl.data_labels.font.color.rgb = WHITE
    return ch


def pill(s, x, y, t, color="teal", w=None, size=10):
    w = w or max(0.6, 0.085 * len(t) + 0.3)
    return box(s, x, y, w, 0.3, t, color, size=size, bold=True, strong=True, outline=False)
