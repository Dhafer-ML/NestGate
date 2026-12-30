"""
diagram_lib.py - one description, two outputs: an editable draw.io file and a vector PDF.

Elements (coordinates in draw.io pixels, origin top-left):
  Panel(x, y, w, h, title, color)            dashed frame with a coloured title bar
  Box(x, y, w, h, lines, color, ...)         box; a line starting with '!' is bold, '~' italic; rot=90 writes vertically;
                                             depth>0 draws a 3D slab (feature map); dashed=True for training-only parts
  Circle(x, y, r, text, color)               small operator symbol (C = concatenation, +, ...)
  Img(x, y, w, h, png_path, border)          embedded raster image
  Text(x, y, lines, size, align, color)      free text
  Arrow(points, dashed, color, lw, head)     poly-line arrow through the given points
Maths: write $...$ (matplotlib mathtext) - the draw.io file receives an HTML version (sub/superscripts, Greek letters).
"""
import base64, io, re
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Polygon, Circle as MCircle
from PIL import Image

FONT = 'Liberation Serif'
matplotlib.rcParams['mathtext.fontset'] = 'stix'
DRAWIO_FONT = 'Times New Roman'
SCALE = 110                                   # draw.io px per inch in the PDF
FS = 1.08                                     # global text scale
PAL = {  # fill, stroke
    'green': ('#E6F2E1', '#5E9B4F'), 'blue': ('#E3ECF8', '#3F6FB0'), 'pink': ('#F9E2E6', '#C2607A'),
    'purple': ('#EEE6F6', '#8463B4'), 'orange': ('#FCE6D0', '#D4792A'), 'yellow': ('#FFF4D3', '#C29A1C'),
    'grey': ('#F1F1F1', '#8A8A8A'), 'white': ('#FFFFFF', '#555555'), 'teal': ('#DDF1EC', '#28927F'),
    'red': ('#FBE0DC', '#C8553D'), 'none': ('none', 'none'), 'enc': ('#C9DAF2', '#3F6FB0'), 'dec': ('#CFE8C8', '#4E8C40'),
    'lav': ('#E4DDF3', '#7259A8'), 'peach': ('#FAD9BE', '#C9702A'),
}
GREEK = {r'\lambda': 'λ', r'\tau': 'τ', r'\alpha': 'α', r'\sigma': 'σ', r'\beta': 'β', r'\cup': '∪', r'\subseteq': '⊆',
         r'\geq': '≥', r'\leq': '≤', r'\times': '×', r'\uparrow': '↑', r'\downarrow': '↓', r'\cdot': '·', r'\lceil': '⌈',
         r'\rceil': '⌉', r'\in': '∈', r'\vee': '∨', r'\mathcal{L}': 'ℒ', r'\Sigma': 'Σ', r'\sum': 'Σ', r'\ge': '≥',
         r'\lt': '<', r'\mathbb{1}': '𝟙', r'\rightarrow': '→', r'\to': '→', r'\approx': '≈', r'\,': ' ', r'\;': ' ', r'\!': ''}


@dataclass
class Panel:
    x: float; y: float; w: float; h: float; title: str; color: str = 'blue'; bar: float = 24; size: float = 15


@dataclass
class Box:
    x: float; y: float; w: float; h: float; lines: list; color: str = 'white'; size: float = 13
    dashed: bool = False; rounded: bool = True; align: str = 'center'; lw: float = 1.1; fill: str = None
    rot: int = 0; depth: float = 0; ec: str = None


@dataclass
class Circle:
    x: float; y: float; r: float; text: str = 'C'; color: str = 'white'; size: float = 12


@dataclass
class Img:
    x: float; y: float; w: float; h: float; path: str; border: bool = True


@dataclass
class Text:
    x: float; y: float; lines: list; size: float = 13; align: str = 'center'; color: str = '#222222'


@dataclass
class Arrow:
    pts: list; dashed: bool = False; color: str = '#333333'; lw: float = 1.3; head: bool = True


@dataclass
class Poly:
    pts: list; color: str = 'blue'; dashed: bool = False


def _math_html(m):
    s = m.group(1)
    for k in sorted(GREEK, key=len, reverse=True):
        s = s.replace(k, GREEK[k])
    s = re.sub(r'\\(?:mathrm|mathit|mathbf|hat|bf|it)\{([^}]*)\}', r'\1', s)
    s = re.sub(r'_\{([^}]*)\}', r'<sub>\1</sub>', s); s = re.sub(r'_(\S)', r'<sub>\1</sub>', s)
    s = re.sub(r'\^\{([^}]*)\}', r'<sup>\1</sup>', s); s = re.sub(r'\^(\S)', r'<sup>\1</sup>', s)
    return '<i>' + s.replace('{', '').replace('}', '').replace('\\', '') + '</i>'


def _html_line(t):
    parts = re.split(r'(\$[^$]*\$)', t)
    return ''.join(_math_html(re.match(r'\$([^$]*)\$', p)) if p.startswith('$') else escape(p) for p in parts)


def _html(lines):
    out = []
    for ln in lines:
        t = _html_line(ln[1:] if ln[:1] in '!~' else ln)
        out.append(f'<b>{t}</b>' if ln.startswith('!') else f'<i>{t}</i>' if ln.startswith('~') else t)
    return '<br>'.join(out)


def _b64(path, maxpx=420):
    im = Image.open(path).convert('RGB')
    im.thumbnail((maxpx, maxpx))
    b = io.BytesIO(); im.save(b, format='PNG')
    return base64.b64encode(b.getvalue()).decode()


def write_drawio(name, W, H, els, out_dir):
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    n = [2]

    def nid():
        n[0] += 1; return f'c{n[0]}'

    def vert(x, y, w, h, value, style):
        cells.append(f'<mxCell id="{nid()}" value="{escape(value)}" style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')

    for e in els:
        if isinstance(e, Panel):
            f, s = PAL[e.color]
            vert(e.x, e.y, e.w, e.h, '', 'rounded=0;whiteSpace=wrap;html=1;fillColor=none;strokeColor=#555555;dashed=1;strokeWidth=1;')
            vert(e.x, e.y, e.w, e.bar, f'<b>{_html_line(e.title)}</b>',
                 f'rounded=0;whiteSpace=wrap;html=1;fillColor={f};strokeColor=#555555;fontFamily={DRAWIO_FONT};fontSize={e.size};')
        elif isinstance(e, Box):
            f, s = PAL[e.color]
            f = e.fill or f; s = e.ec or s
            shape = (f'shape=cube;size={e.depth};direction=south;flipH=1;darkOpacity=0.06;darkOpacity2=0.16;' if e.depth
                     else f'rounded={1 if e.rounded else 0};arcSize=12;')
            vert(e.x, e.y - (e.depth or 0), e.w + (e.depth or 0), e.h + (e.depth or 0), _html(e.lines),
                 f'{shape}whiteSpace=wrap;html=1;fillColor={f};strokeColor={s};fontFamily={DRAWIO_FONT};fontSize={e.size};'
                 f'align={e.align};spacingLeft=3;spacingRight=3;strokeWidth={e.lw};{"dashed=1;" if e.dashed else ""}'
                 f'{"horizontal=0;" if e.rot else ""}')
        elif isinstance(e, Circle):
            f, s = PAL[e.color]
            vert(e.x - e.r, e.y - e.r, 2 * e.r, 2 * e.r, _html_line(e.text),
                 f'ellipse;whiteSpace=wrap;html=1;fillColor={f};strokeColor=#333333;fontFamily={DRAWIO_FONT};fontSize={e.size};')
        elif isinstance(e, Img):
            vert(e.x, e.y, e.w, e.h, '', f'shape=image;html=1;imageAspect=0;aspect=fixed;image=data:image/png,{_b64(e.path)};'
                 f'{"imageBorder=#333333;" if e.border else ""}')
        elif isinstance(e, Text):
            w = 360
            x0 = e.x if e.align == 'left' else e.x - w if e.align == 'right' else e.x - w / 2
            vert(x0, e.y - 2, w, (e.size + 4) * len(e.lines), _html(e.lines),
                 f'text;html=1;align={e.align};verticalAlign=top;fontFamily={DRAWIO_FONT};fontSize={e.size};fontColor={e.color};')
        elif isinstance(e, Poly):
            f, s = PAL[e.color]
            xs = [p[0] for p in e.pts]; ys = [p[1] for p in e.pts]
            vert(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys), '', f'fillColor={f};strokeColor={s};html=1;')
        elif isinstance(e, Arrow):
            (sx, sy), (tx, ty) = e.pts[0], e.pts[-1]
            mids = ''.join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in e.pts[1:-1])
            style = (f'endArrow={"block" if e.head else "none"};endFill=1;endSize=4;html=1;rounded=0;strokeColor={e.color};'
                     f'strokeWidth={e.lw};{"dashed=1;" if e.dashed else ""}')
            arr = ('<Array as="points">' + mids + '</Array>') if mids else ''
            cells.append(f'<mxCell id="{nid()}" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                         f'<mxPoint x="{sx}" y="{sy}" as="sourcePoint"/><mxPoint x="{tx}" y="{ty}" as="targetPoint"/>'
                         f'{arr}</mxGeometry></mxCell>')
    xml = (f'<mxfile host="app.diagrams.net"><diagram name="{name}" id="{name}"><mxGraphModel dx="{W}" dy="{H}" grid="1" '
           f'gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" '
           f'pageWidth="{W}" pageHeight="{H}"><root>{"".join(cells)}</root></mxGraphModel></diagram></mxfile>')
    (Path(out_dir) / f'{name}.drawio').write_text(xml, encoding='utf-8')


def _shade(hexcol, f):
    c = np.array(matplotlib.colors.to_rgb(hexcol))
    return tuple(np.clip(c * f, 0, 1))


def write_pdf(name, W, H, els, out_dir):
    fig = plt.figure(figsize=(W / SCALE, H / SCALE))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
    k = 72 / SCALE * FS
    for e in els:
        if isinstance(e, Panel):
            f, s = PAL[e.color]
            ax.add_patch(Rectangle((e.x, e.y), e.w, e.h, fill=False, ec='#555555', lw=.8, ls=(0, (4, 3)), zorder=1))
            ax.add_patch(Rectangle((e.x, e.y), e.w, e.bar, fc=f, ec='#555555', lw=.8, zorder=2))
            ax.text(e.x + e.w / 2, e.y + e.bar / 2 + .5, e.title, ha='center', va='center', fontsize=e.size * k,
                    fontweight='bold', family=FONT, zorder=3)
        elif isinstance(e, Poly):
            f, s = PAL[e.color]
            ax.add_patch(Polygon(e.pts, closed=True, fc=f, ec=s, lw=.9, zorder=2))
    for e in els:
        if isinstance(e, Arrow):
            ls = (0, (3, 2)) if e.dashed else '-'
            for a, b in zip(e.pts[:-2], e.pts[1:-1]):
                ax.plot([a[0], b[0]], [a[1], b[1]], color=e.color, lw=e.lw * .75, ls=ls, zorder=3, solid_capstyle='butt')
            ax.add_patch(FancyArrowPatch(e.pts[-2], e.pts[-1], arrowstyle='-|>' if e.head else '-', mutation_scale=6.5,
                                         color=e.color, lw=e.lw * .75, ls=ls, shrinkA=0, shrinkB=0, zorder=3))
    for e in els:
        if isinstance(e, Box):
            f, s = PAL[e.color]
            f = e.fill or f; s = e.ec or s
            fc = f if f != 'none' else (0, 0, 0, 0); sc = s if s != 'none' else (0, 0, 0, 0)
            ls = (0, (3, 2)) if e.dashed else '-'
            if e.depth:
                d = e.depth
                ax.add_patch(Polygon([(e.x, e.y), (e.x + d, e.y - d), (e.x + e.w + d, e.y - d), (e.x + e.w, e.y)], closed=True,
                                     fc=_shade(f, .93), ec=sc, lw=e.lw * .7, zorder=4))
                ax.add_patch(Polygon([(e.x + e.w, e.y), (e.x + e.w + d, e.y - d), (e.x + e.w + d, e.y + e.h - d), (e.x + e.w, e.y + e.h)],
                                     closed=True, fc=_shade(f, .82), ec=sc, lw=e.lw * .7, zorder=4))
                ax.add_patch(Rectangle((e.x, e.y), e.w, e.h, fc=fc, ec=sc, lw=e.lw * .7, zorder=4))
            elif e.rounded:
                ax.add_patch(FancyBboxPatch((e.x, e.y), e.w, e.h, boxstyle=f'round,pad=0,rounding_size={min(7, e.h / 4, e.w / 4)}',
                                            fc=fc, ec=sc, lw=e.lw * .75, ls=ls, zorder=4))
            else:
                ax.add_patch(Rectangle((e.x, e.y), e.w, e.h, fc=fc, ec=sc, lw=e.lw * .75, ls=ls, zorder=4))
            cx = e.x + (e.w / 2 if e.align == 'center' else 5)
            _lines(ax, cx, e.y + e.h / 2, e.lines, e.size * k, e.align, '#111111', 'center', e.rot)
        elif isinstance(e, Circle):
            f, s = PAL[e.color]
            ax.add_patch(MCircle((e.x, e.y), e.r, fc=f if f != 'none' else 'white', ec='#333333', lw=.7, zorder=6))
            _lines(ax, e.x, e.y, [e.text], e.size * k, 'center', '#111111', 'center')
        elif isinstance(e, Img):
            im = np.asarray(Image.open(e.path).convert('RGB'))
            ax.imshow(im, extent=(e.x, e.x + e.w, e.y + e.h, e.y), zorder=5, interpolation='bilinear')
            if e.border:
                ax.add_patch(Rectangle((e.x, e.y), e.w, e.h, fill=False, ec='#333333', lw=.6, zorder=6))
        elif isinstance(e, Text):
            _lines(ax, e.x, e.y, e.lines, e.size * k, e.align, e.color, 'top')
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    fig.savefig(Path(out_dir) / f'{name}.pdf')
    plt.close(fig)


def _lines(ax, x, y, lines, fs, align, color, va, rot=0):
    n = len(lines)
    step = fs * 1.28 * SCALE / 72
    for i, ln in enumerate(lines):
        w = 'bold' if ln.startswith('!') else 'normal'
        st = 'italic' if ln.startswith('~') else 'normal'
        t = ln[1:] if ln[:1] in '!~' else ln
        if rot:
            xx = x - step * (n - 1) / 2 + i * step
            ax.text(xx, y, t, ha='center', va='center', rotation=90, fontsize=fs, fontweight=w, style=st, family=FONT,
                    color=color, zorder=7)
            continue
        y0 = y - step * (n - 1) / 2 if va == 'center' else y + step * .5
        ha = {'left': 'left', 'right': 'right'}.get(align, 'center')
        ax.text(x, y0 + i * step, t, ha=ha, va='center', fontsize=fs, fontweight=w, style=st, family=FONT, color=color, zorder=7)


def render(name, W, H, els, out_dir):
    write_drawio(name, W, H, els, out_dir)
    write_pdf(name, W, H, els, out_dir)
    print('wrote', name, '(.drawio + .pdf)')
