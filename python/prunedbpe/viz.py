"""SVG pictures of how a tokenizer splits a line of text.

Two layouts, both drawn with orthogonal (90°) connectors:

* rows:   the text on top, the token sequence below, connectors in the band between them.
* matrix: the text along the top, one token per row down the left side; each connector drops
          from the text and turns once into its token's row.

Every token gets a pastel colour derived from its id (the same id is the same colour everywhere).
A template token (gap token) covers two pieces of text, its prefix and its suffix, and so gets
two connectors; the token filling its hole sits in between.

    from prunedbpe import Tokenizer, viz
    svg = viz.svg_rows(tok, "for (i = 0; i < n; i++)")
    open("out.svg", "w").write(svg)
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass
from html import escape
from typing import List, Sequence, Tuple, Union

__all__ = ["Piece", "token_pieces", "svg_rows", "svg_matrix", "svg_rows_pieces", "svg_matrix_pieces",
           "html_page"]

# geometry (px)
FONT = 15
CW = 10.0     # character cell width
CH = 22.0     # character cell height
PAD = 5.0     # text padding inside a token box
GAP = 8.0     # gap between token boxes
TRACK = 7.0   # distance between horizontal connector tracks
MARGIN = 16.0
MONO = "ui-monospace, 'DejaVu Sans Mono', Menlo, Consolas, monospace"


@dataclass
class Piece:
    index: int                      # position in the token sequence
    id: int                         # token id
    spans: List[Tuple[int, int]]    # byte ranges of the text it covers (two for a template)
    label: str                      # readable token text
    region: bool = False            # count token: spans mark a stretch of text it does not own


# ---------------------------------------------------------------------------------- analysis
def _visible(b: bytes) -> str:
    s = b.decode("utf-8", "backslashreplace")
    return s.replace(" ", "·").replace("\n", "↵").replace("\t", "⇥").replace("\r", "␍")


def token_pieces(tok, data: Union[str, bytes]) -> Tuple[bytes, List[Piece]]:
    """Encode data and work out which bytes each output token covers.

    Templates are written in prefix order: a template emits its prefix and leaves its suffix
    pending; a plain token completes the unit and closes all pending suffixes.
    """
    if isinstance(data, str):
        data = data.encode("utf-8", "surrogateescape")
    ids = tok.encode(data)
    vocab = tok.vocab()
    pieces: List[Piece] = []
    pending: List[Tuple[Piece, bytes]] = []
    o = 0
    for k, i in enumerate(ids):
        v = vocab[i]
        if isinstance(v, tuple):
            pre, suf = v
            p = Piece(k, i, [(o, o + len(pre))], _visible(pre) + "␣" + _visible(suf))
            o += len(pre)
            pieces.append(p)
            pending.append((p, suf))
        else:
            pieces.append(Piece(k, i, [(o, o + len(v))], _visible(v)))
            o += len(v)
            while pending:
                p, suf = pending.pop()
                p.spans.append((o, o + len(suf)))
                o += len(suf)
    assert o == len(data) and not pending, "token spans do not cover the text"
    return data, pieces


def _chars(data: bytes) -> Tuple[List[str], List[float]]:
    """Split bytes into display characters; also give every byte offset its position in
    character cells (a byte inside a multi-byte character gets a fraction of the cell)."""
    chars, pos = [], []
    i = 0
    while i < len(data):
        for n in (1, 2, 3, 4):
            try:
                c = data[i:i + n].decode("utf-8")
                break
            except UnicodeDecodeError:
                continue
        else:
            c, n = "�", 1
        chars.append(_visible(c.encode()) if c in " \n\t\r" else c)
        pos += [len(chars) - 1 + k / n for k in range(n)]
        i += n
    pos.append(float(len(chars)))
    return chars, pos


def _palette(pieces: Sequence[Piece]) -> dict:
    """Colours per token id for one figure: from the id's hue, nudged away from the previous
    token's hue so neighbours never look alike; a repeated id keeps its colour."""
    hues, last = {}, None
    for p in pieces:
        if p.id not in hues:
            h = (p.id * 0.6180339887) % 1.0
            if last is not None:
                d = (h - last) % 1.0
                if min(d, 1 - d) < 0.12:
                    h = (last + 0.38) % 1.0
            hues[p.id] = h
        last = hues[p.id]
    hexs = lambda c: "#" + "".join(f"{round(255 * x):02x}" for x in c)
    return {i: (hexs(colorsys.hls_to_rgb(h, 0.86, 0.75)), hexs(colorsys.hls_to_rgb(h, 0.42, 0.55)))
            for i, h in hues.items()}


def _label_width(s: str) -> float:
    return len(s) * CW + 2 * PAD


# ---------------------------------------------------------------------------------- drawing
class _Svg:
    def __init__(self):
        self.parts: List[str] = []

    def rect(self, x, y, w, h, fill, stroke="none", rx=4, sw=1.0):
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
                          f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def text(self, x, y, s, size=FONT, anchor="middle", color="#222", weight="normal"):
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
                          f'fill="{color}" font-weight="{weight}" xml:space="preserve">{escape(s, quote=False)}</text>')

    def path(self, pts, color, width=1.6, dash=None):
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da} '
                          f'stroke-linejoin="round" stroke-linecap="round"/>')

    def dot(self, x, y, color, r=2.6):
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>')

    def render(self, w, h, title=""):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" '
                f'viewBox="0 0 {w:.0f} {h:.0f}" font-family="{MONO}">')
        t = f"<title>{escape(title)}</title>" if title else ""
        return head + t + f'<rect width="100%" height="100%" fill="#fcfcfa"/>' + "".join(self.parts) + "</svg>"


def _draw_text_row(svg: _Svg, chars, pos, pieces, pal, x0, y0):
    """Character cells, each token piece's bytes shaded in its colour, separators between pieces."""
    svg.rect(x0, y0, len(chars) * CW, CH, "#eee", rx=0)
    owners = [p for p in pieces if not p.region]
    for p in owners:
        for (a, b) in p.spans:
            svg.rect(x0 + pos[a] * CW, y0, (pos[b] - pos[a]) * CW, CH, pal[p.id][0], rx=0)
    for c, ch in enumerate(chars):
        svg.text(x0 + (c + 0.5) * CW, y0 + CH * 0.72, ch)
    for p in owners:
        for (a, b) in p.spans:
            if a > 0:
                x = x0 + pos[a] * CW
                svg.path([(x, y0 + 2), (x, y0 + CH - 2)], "#ffffff", width=1.5)


def _token_box(svg: _Svg, p: Piece, pal, x, y, w):
    fill, line = pal[p.id]
    if p.region:  # count tokens: white box, coloured border
        fill = "#ffffff"
    svg.rect(x, y, w, CH, fill, stroke=line, sw=1.2)
    svg.text(x + w / 2, y + CH * 0.72, p.label)


def svg_rows(tok, data: Union[str, bytes], title: str = "") -> str:
    """Text on top, tokens below in sequence; orthogonal connectors in between."""
    return svg_rows_pieces(*token_pieces(tok, data), title=title)


def svg_rows_pieces(data: bytes, pieces: Sequence[Piece], title: str = "") -> str:
    """svg_rows for any token -> span assignment (e.g. from a structure level on top)."""
    chars, pos = _chars(data)
    pal = _palette(pieces)
    widths = [_label_width(p.label) for p in pieces]
    text_w = len(chars) * CW
    tok_w = sum(widths) + GAP * max(0, len(pieces) - 1)
    inner = max(text_w, tok_w)
    tx0 = MARGIN + (inner - text_w) / 2
    bx0 = MARGIN + (inner - tok_w) / 2

    box_x, x = [], bx0
    for w in widths:
        box_x.append(x)
        x += w + GAP

    # connectors: (text x, box x, colour, order key)
    svg = _Svg()
    top = MARGIN + (18 if title else 0)
    conns = []
    for p, bx, w in zip(pieces, box_x, widths):
        for s, (a, b) in enumerate(p.spans):
            cx = tx0 + (pos[a] + pos[b]) / 2 * CW
            # templates: both connectors land on the box, spread apart
            if len(p.spans) >= 2:
                bxc = bx + w * (0.2 + 0.6 * s / (len(p.spans) - 1))
            else:
                bxc = bx + w / 2
            conns.append([cx, bxc, p, 0])
    # tracks: rightward connectors, later ones (by text x) closer to the text; leftward mirrored.
    eps = 0.5
    right = sorted([c for c in conns if c[1] - c[0] > eps], key=lambda c: c[0])
    left = sorted([c for c in conns if c[0] - c[1] > eps], key=lambda c: c[0])

    def overl(c, d):
        return min(c[0], c[1]) - GAP / 2 < max(d[0], d[1]) and min(d[0], d[1]) - GAP / 2 < max(c[0], c[1])

    for j in range(len(right) - 1, -1, -1):        # longest-path layering
        c = right[j]
        c[3] = 1 + max([d[3] for d in right[j + 1:] if overl(c, d)], default=0)
    for j in range(len(left)):
        c = left[j]
        c[3] = 1 + max([d[3] for d in left[:j] if overl(c, d)], default=0)
    # rightward tracks counted from the text side, leftward from the token side
    n_right = max([c[3] for c in right], default=0)
    n_left = max([c[3] for c in left], default=0)
    n_tracks = n_right + n_left

    y_text = top
    y_band0 = y_text + CH + 18
    y_tok = y_band0 + (n_tracks + 1) * TRACK + 18

    if title:
        svg.text(MARGIN, MARGIN + 4, title, size=13, anchor="start", color="#555")
    _draw_text_row(svg, chars, pos, pieces, pal, tx0, y_text)
    for cx, bxc, p, t in conns:
        line = pal[p.id][1]
        if t == 0:  # box straight below: a single vertical
            pts = [(cx, y_text + CH), (cx, y_tok)]
        else:
            if bxc > cx:
                yy = y_band0 + t * TRACK
            else:
                yy = y_band0 + (n_right + t) * TRACK
            pts = [(cx, y_text + CH), (cx, yy), (bxc, yy), (bxc, y_tok)]
        svg.path(pts, line, dash="4 3" if p.region else None)
        svg.dot(cx, y_text + CH + 1, line)
    for p, bx, w in zip(pieces, box_x, widths):
        _token_box(svg, p, pal, bx, y_tok, w)
    caption = f"{len(data)} bytes → {len(pieces)} tokens ({len(data) / max(1, len(pieces)):.2f} bytes/token)"
    svg.text(MARGIN, y_tok + CH + 20, caption, size=12, anchor="start", color="#777")
    return svg.render(inner + 2 * MARGIN, y_tok + CH + 30, title)


def svg_matrix(tok, data: Union[str, bytes], title: str = "") -> str:
    """Text along the top, one token per row on the left; each connector turns once."""
    return svg_matrix_pieces(*token_pieces(tok, data), title=title)


def svg_matrix_pieces(data: bytes, pieces: Sequence[Piece], title: str = "") -> str:
    """svg_matrix for any token -> span assignment. Region pieces (count tokens) are drawn as a
    range bar in their own row instead of connectors."""
    chars, pos = _chars(data)
    pal = _palette(pieces)
    col_w = max([_label_width(p.label) for p in pieces] + [60])
    idx_w = 34.0
    row_h = CH + 6
    x_text = MARGIN + idx_w + col_w + 24
    top = MARGIN + (18 if title else 0)
    y_text = top
    y_rows = y_text + CH + 16
    width = x_text + len(chars) * CW + MARGIN
    height = y_rows + len(pieces) * row_h + 30

    svg = _Svg()
    if title:
        svg.text(MARGIN, MARGIN + 4, title, size=13, anchor="start", color="#555")
    _draw_text_row(svg, chars, pos, pieces, pal, x_text, y_text)
    # faint grid
    for k in range(len(pieces)):
        y = y_rows + k * row_h + row_h / 2
        svg.path([(MARGIN + idx_w + col_w + 6, y), (width - MARGIN, y)], "#ececec", width=1)
    for k, p in enumerate(pieces):
        line = pal[p.id][1]
        y = y_rows + k * row_h
        yc = y + row_h / 2
        svg.text(MARGIN + idx_w - 8, yc + 4, str(k), size=11, anchor="end", color="#999")
        bw = _label_width(p.label)
        bx = MARGIN + idx_w
        if p.region:
            xa = min(x_text + pos[a] * CW for a, _ in p.spans)
            xb = max(x_text + pos[b] * CW for _, b in p.spans)
            svg.path([(bx + bw, yc), (xa, yc)], line, dash="4 3")
            svg.path([(xa + 1, yc - 5), (xa + 1, yc + 5)], line, width=2)
            svg.path([(xb - 1, yc - 5), (xb - 1, yc + 5)], line, width=2)
            svg.path([(xa + 1, yc), (xb - 1, yc)], line, width=3)
            _token_box(svg, p, pal, bx, y + 3, bw)
            continue
        for (a, b) in p.spans:
            xa, xb = x_text + pos[a] * CW, x_text + pos[b] * CW
            cx = (xa + xb) / 2
            svg.path([(cx, y_text + CH), (cx, yc), (bx + bw, yc)], line)
            svg.dot(cx, yc, line, r=3.2)
            # bracket under the covered characters
            svg.path([(xa + 1, y_text + CH + 3), (xb - 1, y_text + CH + 3)], line, width=2.2)
        _token_box(svg, p, pal, bx, y + 3, bw)
    caption = f"{len(data)} bytes → {len(pieces)} tokens ({len(data) / max(1, len(pieces)):.2f} bytes/token)"
    svg.text(MARGIN, height - 10, caption, size=12, anchor="start", color="#777")
    return svg.render(width, height, title)


def html_page(svgs: Sequence[Tuple[str, str]], title: str = "PrunedBPE tokenization") -> str:
    """Several (heading, svg) pairs on one HTML page."""
    body = "".join(f"<h3>{escape(h)}</h3><div class='fig'>{s}</div>" for h, s in svgs)
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{escape(title)}</title>"
            "<style>body{font-family:system-ui,sans-serif;margin:24px;background:#fcfcfa;color:#333}"
            "h3{font-weight:500;margin:28px 0 8px}.fig{overflow-x:auto}</style></head>"
            f"<body><h2>{escape(title)}</h2>{body}</body></html>")
