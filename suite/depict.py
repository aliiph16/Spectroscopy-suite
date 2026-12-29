"""ChemDraw-like drawings (ACS 1996 settings) as sharp SVG: the repeat unit in ( )n, or the model that is calculated."""
from __future__ import annotations
import base64, math, re
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Geometry import Point2D
from rdkit.Chem.Draw import rdMolDraw2D
from .polymer import _head_first, read_unit

BOND = 26.0                                                   # px. Everything scales with it


def _layout(mol: Chem.Mol, left=None, right=None) -> Chem.Mol:
    """2-D coordinates. With two chain ends the backbone is a level zigzag from left to right, larger side groups up."""
    m = Chem.Mol(mol)
    if left is not None:
        path = list(Chem.GetShortestPath(m, left, right))
        if not any(m.GetAtomWithIdx(i).IsInRing() for i in path):
            size = lambda i: sum(_branch(m, n.GetIdx(), i) for n in m.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() not in path)
            up = 0 if sum(size(i) for i in path[::2]) > sum(size(i) for i in path[1::2]) else 1
            fixed = {i: Point2D(1.299 * k, 0.375 if k % 2 == up else -0.375) for k, i in enumerate(path)}
            for i in path[1:-1]:                              # two side groups: the larger one up, the other straight down
                side = sorted((n.GetIdx() for n in m.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() not in path), key=lambda n: -_branch(m, n, i))
                if len(side) == 2:
                    for n, dy in zip(side, (1.5, -1.5)): fixed[n] = Point2D(fixed[i].x, fixed[i].y + dy)
            rdDepictor.Compute2DCoords(m, coordMap=fixed, canonOrient=False)
            return m
    rdDepictor.SetPreferCoordGen(True); rdDepictor.Compute2DCoords(m); rdDepictor.SetPreferCoordGen(False)
    if left is None: rdDepictor.StraightenDepiction(m); return m
    c = m.GetConformer(); p = [c.GetAtomPosition(i) for i in range(m.GetNumAtoms())]     # the chain runs through a ring
    a = -math.atan2(p[right].y - p[left].y, p[right].x - p[left].x); s, k = math.sin(a), math.cos(a)
    q = [(k * v.x - s * v.y, s * v.x + k * v.y) for v in p]
    axis = (q[left][1] + q[right][1]) / 2
    flip = -1 if sum(y - axis for _, y in q) < 0 else 1
    for i, (x, y) in enumerate(q): c.SetAtomPosition(i, (x, flip * (y - axis), 0.0))
    return m


def _branch(m, start, parent) -> int:
    """Number of atoms hanging on `parent` through `start`."""
    seen, todo = {parent, start}, [start]
    while todo:
        for n in m.GetAtomWithIdx(todo.pop()).GetNeighbors():
            if n.GetIdx() not in seen: seen.add(n.GetIdx()); todo.append(n.GetIdx())
    return len(seen) - 1


def _draw(m: Chem.Mol, highlight=(), pad=0.0):
    xs, ys = zip(*[(m.GetConformer().GetAtomPosition(i).x, m.GetConformer().GetAtomPosition(i).y) for i in range(m.GetNumAtoms())])
    unit = rdMolDraw2D.MeanBondLength(m) or 1.5
    w, h = ((max(v) - min(v)) / unit * BOND + 2 * BOND * (1.1 + pad) for v in (xs, ys))
    d = rdMolDraw2D.MolDraw2DSVG(int(w), int(h)); o = d.drawOptions()
    rdMolDraw2D.SetACS1996Mode(o, unit)
    f = BOND / 14.4                                           # ACS 1996 is 14.4 pt per bond
    o.fixedBondLength, o.bondLineWidth, o.scaleBondWidth = BOND, 0.6 * f * 1.25, False
    o.fixedFontSize = int(round(10 * f)); o.padding = 0.0; o.clearBackground = False
    o.highlightRadius, o.highlightBondWidthMultiplier = 0.36, 26
    hl = list(highlight); bonds = [b.GetIdx() for b in m.GetBonds() if b.GetBeginAtomIdx() in hl and b.GetEndAtomIdx() in hl]
    blue = (0.80, 0.88, 1.0)
    rdMolDraw2D.PrepareAndDrawMolecule(d, m, highlightAtoms=hl, highlightBonds=bonds, kekulize=True,
                                       highlightAtomColors={i: blue for i in hl}, highlightBondColors={b: blue for b in bonds})
    pts = [d.GetDrawCoords(i) for i in range(m.GetNumAtoms())]
    d.FinishDrawing()
    svg = d.GetDrawingText()
    return svg[svg.index("<svg"):], pts, int(w), int(h)


def repeat_unit(smiles: str, index: str = "n") -> str:
    """The unit between curved brackets that cut its two chain bonds."""
    mol = read_unit(smiles); left, right = _head_first(mol)
    for i in (left, right): mol.GetAtomWithIdx(i).SetProp("dummyLabel", ""); mol.GetAtomWithIdx(i).SetProp("atomLabel", "")
    m = _layout(mol, left, right); svg, p, _, _ = _draw(m)
    size, arcs, seen = BOND * 1.1, "", [(v.x, v.y) for v in p]
    for star, side in ((left, -1), (right, 1)):
        n = mol.GetAtomWithIdx(star).GetNeighbors()[0].GetIdx()
        x, y = (p[star].x + p[n].x) / 2, (p[star].y + p[n].y) / 2; b = side * BOND * 0.34
        arcs += f'<path d="M{x - b * .55:.1f} {y - size:.1f}Q{x + b:.1f} {y:.1f} {x - b * .55:.1f} {y + size:.1f}" fill="none" stroke="#000" stroke-width="1.5" stroke-linecap="round"/>'
        seen += [(x - 6, y - size), (x + 6, y + size)] + ([(x + 20, y + size + 11)] if side > 0 else [])
        if side > 0: arcs += f'<text x="{x + 4:.1f}" y="{y + size + 7:.1f}" font-family="Arial" font-style="italic" font-size="17">{index}</text>'
    (x0, y0), (x1, y1) = (tuple(f(v[k] for v in seen) + e for k in (0, 1)) for f, e in ((min, -14), (max, 14)))
    svg = re.sub(r"viewBox='[^']*'", f"viewBox='{x0:.0f} {y0:.0f} {x1 - x0:.0f} {y1 - y0:.0f}'", svg.replace("</svg>", arcs + "</svg>"), count=1)
    return _frame(svg, int(x1 - x0), int(y1 - y0))


def model(smiles: str, probe=None) -> str:
    """The capped chain or molecule itself, with the unit that is analysed shaded."""
    m = _layout(Chem.MolFromSmiles(smiles)); n = m.GetNumAtoms()
    svg, _, w, h = _draw(m, [] if not probe or len(probe) >= n - 2 else probe)
    return _frame(svg, w, h)


def _frame(svg: str, w: int, h: int) -> str:
    """As an <img>, because Streamlit removes bare SVG. It may shrink to fit the column but is never blown up."""
    if "xmlns=" not in svg[:300]: svg = svg.replace("<svg", "<svg xmlns='http://www.w3.org/2000/svg'", 1)
    svg = re.sub(r"width='\d+px' height='\d+px'", f"width='{w}' height='{h}'", svg, count=1)
    data = base64.b64encode(svg.encode()).decode()
    return f'<img alt="Structure" src="data:image/svg+xml;base64,{data}" style="display:block;margin:auto;max-width:100%;max-height:300px">'


def page(parts: list[str]) -> str:
    return "<div style='display:flex;flex-wrap:wrap;gap:6px 18px;justify-content:center;align-items:center'>" + "".join(f"<div style='flex:0 1 auto;min-width:0'>{p}</div>" for p in parts) + "</div>"
