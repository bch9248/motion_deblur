# Author: junmin
"""Rough layout lint for the generated decks: shapes off the slide, text that likely overflows its box, tables that
grow past the footer and content shapes (text, pictures, videos, tables) that partly cover each other.
  .venv/bin/python slides/check_layout.py slides/motion_deblur_progress.pptx
"""

import sys
import unicodedata

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches

MONO_W, PROP_W, WIDE_W = 0.60, 0.52, 1.0  # glyph width as a fraction of the font size: latin mono / proportional, CJK
LINE_H, LINE_H_WIDE = 1.22, 1.42  # line height; a line with CJK glyphs is taller (the CJK font's ascent + descent)
FOOTER = Inches(0.4)  # page number and deck title along the bottom edge


def wide(c: str) -> bool:
    return unicodedata.east_asian_width(c) in "WF"


def glyphs(t: str, mono: bool) -> float:
    return sum(WIDE_W if wide(c) else (MONO_W if mono else PROP_W) for c in t)


def line_h(t: str) -> float:
    return LINE_H_WIDE if any(wide(c) for c in t) else LINE_H


def text_height(tf, width_pt: float) -> float:
    total = 0.0
    for p in tf.paragraphs:
        runs = p.runs
        size = max((r.font.size.pt for r in runs if r.font.size), default=14)
        if not runs:
            total += size * LINE_H
            continue
        chars = sum(glyphs(r.text, r.font.name == "Menlo") * (r.font.size.pt if r.font.size else size) for r in runs)
        lines = max(1, -(-chars // max(width_pt, 1))) if tf.word_wrap else 1
        total += lines * size * line_h("".join(r.text for r in runs)) + (p.space_after.pt if p.space_after else 0)
    return total


def need_height(shape) -> float:
    tf = shape.text_frame
    width_pt = Emu(shape.width).pt - 2 * Emu(tf.margin_left).pt - 4
    return text_height(tf, width_pt) + Emu(tf.margin_top).pt + Emu(tf.margin_bottom).pt


def table_height(shape) -> float:
    """Rendered height: every row grows to its tallest cell."""
    tbl, total = shape.table, 0.0
    for row in tbl.rows:
        need = Emu(row.height).pt
        for j, cell in enumerate(row.cells):
            w = Emu(tbl.columns[j].width).pt - Emu(cell.margin_left).pt - Emu(cell.margin_right).pt - 2
            need = max(need, text_height(cell.text_frame, w) + Emu(cell.margin_top).pt + Emu(cell.margin_bottom).pt)
        total += need
    return total


def content_rect(s):
    """(x0, y0, x1, y1) in EMU of what is visible, or None for decoration (bars, connectors, empty boxes)."""
    kind = s.shape_type
    if kind in (MSO_SHAPE_TYPE.PICTURE, MSO_SHAPE_TYPE.MEDIA) or getattr(s, "has_table", False):
        h = Emu(int(table_height(s) * 12700)) if getattr(s, "has_table", False) else s.height
        return s.left, s.top, s.left + s.width, s.top + h
    if not s.has_text_frame or not s.text_frame.text.strip():
        return None
    x0, x1, h = s.left, s.left + s.width, s.height
    if kind == MSO_SHAPE_TYPE.TEXT_BOX:  # a text box only covers its text: as tall as it, and as wide on one line
        tf = s.text_frame
        h = min(h, int(need_height(s) * 12700))
        widths = [sum(glyphs(r.text, r.font.name == "Menlo") * (r.font.size.pt if r.font.size else 14) for r in p.runs)
                  for p in tf.paragraphs]
        used = int((max(widths, default=0) + 2 * Emu(tf.margin_left).pt + 4) * 12700)
        if used < s.width:
            align = tf.paragraphs[0].alignment
            if align == PP_ALIGN.RIGHT:
                x0 = x1 - used
            elif align == PP_ALIGN.CENTER:
                x0 += (s.width - used) // 2
                x1 = x0 + used
            else:
                x1 = x0 + used
    return x0, s.top, x1, s.top + h


def overlaps(rects):
    out = []
    for i, (a, na) in enumerate(rects):
        for b, nb in rects[i + 1:]:
            w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            if w <= Inches(0.1) or h <= Inches(0.1):  # line leading, not ink
                continue
            inside = all(a[k] <= b[k] for k in (0, 1)) and all(a[k] >= b[k] for k in (2, 3))
            inside |= all(b[k] <= a[k] for k in (0, 1)) and all(b[k] >= a[k] for k in (2, 3))
            if not inside:  # a label on a box lies inside it
                out.append((na, nb))
    return out


def main(paths):
    bad = 0
    for path in paths:
        prs = Presentation(path)
        sw, sh = prs.slide_width, prs.slide_height
        for i, slide in enumerate(prs.slides, 1):
            rects = []
            for s in slide.shapes:
                if s.left + s.width > sw + 9525 or s.top + s.height > sh + 9525 or s.left < 0 or s.top < 0:
                    print(f"{path}:{i}: off-slide {s.name}")
                    bad += 1
                r = content_rect(s)
                if r is not None:
                    label = s.text_frame.text[:30] if s.has_text_frame else s.name
                    rects.append((r, repr(label)))
                if getattr(s, "has_table", False):
                    bottom = s.top + int(table_height(s) * 12700)
                    if bottom > sh - FOOTER + 9525:
                        print(f"{path}:{i}: table runs to {Emu(bottom).inches:.2f} in  {s.name}")
                        bad += 1
                if not s.has_text_frame or not s.text_frame.text.strip():
                    continue
                need, have = need_height(s), Emu(s.height).pt
                if need > have * 1.12 + 4:
                    print(f"{path}:{i}: overflow {need:.0f}pt > {have:.0f}pt  {s.text_frame.text[:60]!r}")
                    bad += 1
            for a, b in overlaps(rects):
                print(f"{path}:{i}: overlap {a} / {b}")
                bad += 1
    print("issues:", bad)


if __name__ == "__main__":
    main(sys.argv[1:])
