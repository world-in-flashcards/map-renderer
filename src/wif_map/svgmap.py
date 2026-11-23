"""A lean SVG writer for the maps `render` draws.

    svgmap.save(fig, Path("FIN-m.svg"), dpi=spec.dpi, transparent=True, ...)   # as `fig.savefig`

matplotlib's own SVG backend writes every vertex at full precision and each collection item as a `<defs>` path and a
`<use>`: about four times the PNG, deflated. This writes the same figure - every artist drawn on it, in matplotlib's
own draw order, through a renderer of its own registered as the format `leansvg` - as compact path data, in canvas
pixels (the PNG's own size, so positions computed as fractions of the PNG hold on the SVG too):

- **every vertex on a grid** of `render.LEAN_SVG_GRID_PX`, written as integers under one `scale`, consecutive repeats
  dropped, every move relative to the last;
- **every line and ring Douglas-Peucker'd at `render.LEAN_SVG_SIMPLIFY_PX`, arc by arc**: the vertices are cut at
  their junctions - a vertex two paths reach from different neighbours - and each arc between two junctions is
  simplified once, however many paths draw it, so a shared border or a coast two layers draw stays one line
  (simplifying ring by ring would part the neighbours again);
- **a ring smaller than its own outline** (its box's diagonal under the stroke's width) **is one round-capped dot**
  of the outline's width and colour, drawn along the ring's longest span, so it covers what the outline covered -
  the islet's length plus the stroke's width (a point would print it smaller and fainter, as on an atoll's islets);
  one per pixel of a run of paths sharing a style, drawn as the run closes (every land shape is outlined, so such a
  shape prints as a dot whatever its area).

Every layer is a collection of one style, so each is written in one pass over all its vertices (100,000 paths in about
3 s, where matplotlib's path-by-path fallback takes ten times as long).

Each path is filled then stroked as Agg draws it, and nothing that could compound differently is merged: a run of
paths sharing a style shares one `<g>` holding it, and within it
- **an opaque, round-joined layer is dissolved** (`_dissolve`): shapes joined by a border both draw become one
  outline, filled and stroked, drawn where the last of them was, and their shared borders one round-capped path
  drawn after the run, twice, the second time through a `<use>` at `INNER_BORDER_PASS` (Agg inks such a border darker
  than an outline, both neighbours stroking it); a shape a later one overlaps stays out of it (`_overlapping`), as
  Agg hides its borders under that later fill;
- **consecutive paths share one `<path>` while their boxes, grown by the stroke, stay apart** (`_batched`), so one
  `<path>` never inks an overlap once where Agg inked it twice - translucent layers included.
Against the PNG of the same figure, about 0.7% of pixels differ by 16 or more of 255, at the edges' antialiasing.

The output is the same bytes on every run: the clip rectangles and the shared borders' paths are numbered in order
of use, and nothing else carries an id, a date or a hash. What the maps never use is refused rather than drawn
approximately: a hatch pattern (hatches are drawn as line segments of their own), a clip path, an image."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import shapely
from matplotlib.backend_bases import FigureCanvasBase, RendererBase, register_backend
from matplotlib.colors import to_hex, to_rgba
from matplotlib.path import Path as MPath
from matplotlib.transforms import Affine2D

from . import render

FORMAT = "leansvg"
LEAN_SVG_VERSION = 3            # bump when the writer's output changes; a cache of SVG maps keys on it

UNITS = round(1.0 / render.LEAN_SVG_GRID_PX)     # grid units a canvas pixel
assert abs(UNITS * render.LEAN_SVG_GRID_PX - 1.0) < 1e-9, "LEAN_SVG_GRID_PX must be 1/n of a pixel"
_KEY_OFFSET = 1 << 29          # a grid point's key: (x + offset) << 32 | (y + offset), both under 2^30
_SNAP_MAX_VERTICES = 1024      # Agg snaps a path automatically only up to this many vertices
# A border two dissolved shapes share is written once (`_dissolve`) and drawn twice, the second pass at this opacity:
# Agg inks it once on one side and twice on the other (the second shape's fill erases half of the first's stroke
# before its own stroke), and one full pass and one at 0.6 match its darkness best (0.5 and 0.6 within
# 0.1% of the PNG's ink along the borders, where one pass is 5% lighter and two 4% darker).
INNER_BORDER_PASS = 0.6
# Consecutive paths of a run share one `<path>` while no two of their boxes, grown by half the stroke and this much
# antialiasing, fall in one cell of this grid (`_batched`): conservative, so ink that could meet is never merged.
BATCH_MARGIN_PX = 1.0
BATCH_CELL_PX = 4
# A shape whose fill overlaps another of its run's by more than this is never dissolved (`_overlapping`): a later
# fill covers an earlier shape's stroke in Agg, and a dissolved border is drawn after every fill (an overlapping
# land layer's buried borders would print as dashes).
DISSOLVE_OVERLAP_PX2 = 0.1
_CAPS = {"butt": "butt", "round": "round", "projecting": "square"}
# A path's url carrying this prefix names the region it draws (the caller sets them with `set_urls`): each such
# region's fill is written as its own `<path class="rg" data-code=...>` (`_tagged_paths`), so a page can find it.
TAG_PREFIX = "wif:"
_LETTERS = {MPath.MOVETO: "M", MPath.LINETO: "L", MPath.CURVE3: "Q", MPath.CURVE4: "C", MPath.CLOSEPOLY: "Z"}


def save(fig, out, *, lean: bool = True, **kwargs) -> None:
    """`fig.savefig` in this format. `lean=False` writes the grid alone - every vertex kept and no dots - which is
    what the rules are measured against."""
    register_backend(FORMAT, __name__, "Lean SVG map")
    fig.savefig(out, format=FORMAT, lean=lean, **kwargs)


class FigureCanvasLeanSVG(FigureCanvasBase):
    filetypes = {FORMAT: "Lean SVG map"}

    def print_leansvg(self, filename, *, lean: bool = True, **_kwargs):
        fig = self.figure
        renderer = LeanRenderer(fig.bbox.width, fig.bbox.height, fig.dpi, lean)
        fig.draw(renderer)
        data = renderer.svg().encode("utf-8")
        if isinstance(filename, (str, Path)):
            Path(filename).write_bytes(data)
        else:
            filename.write(data)


FigureCanvas = FigureCanvasLeanSVG


class LeanRenderer(RendererBase):
    """Collects every draw call as an op - (clip, style, rings or curve data) - and writes them out at the end, when
    the arcs the whole figure draws are known."""

    def __init__(self, width: float, height: float, dpi: float, lean: bool = True):
        super().__init__()
        self.width, self.height, self.dpi, self.lean = width, height, dpi, lean
        self.ops: list[dict] = []

    # --- what matplotlib asks of a renderer ---
    def get_canvas_width_height(self):
        return self.width, self.height

    def points_to_pixels(self, points):
        return points * self.dpi / 72.0

    def flipy(self):
        return True

    def option_image_nocomposite(self):
        return True

    def draw_image(self, gc, x, y, im, transform=None):
        raise NotImplementedError("svgmap: a map draws no image")

    def draw_path(self, gc, path, transform, rgbFace=None):
        self._add(gc, [path], transform, rgbFace)

    def draw_path_collection(self, gc, master_transform, paths, all_transforms, offsets, offset_trans, facecolors,
                             edgecolors, linewidths, linestyles, antialiaseds, urls, offset_position, **kwargs):
        """A collection of one style and no offsets - every layer a map is drawn as - in one pass, as
        `RendererBase._iter_collection` would draw it path by path; anything else path by path through it."""
        toffsets = offset_trans.transform(offsets) if len(offsets) else np.zeros((0, 2))
        if (len(all_transforms) or len(toffsets) > len(paths) or (toffsets != 0).any() or len(facecolors) > 1
                or len(edgecolors) > 1 or len(linewidths) > 1 or len(linestyles) > 1):
            return super().draw_path_collection(gc, master_transform, paths, all_transforms, offsets, offset_trans,
                                                facecolors, edgecolors, linewidths, linestyles, antialiaseds, urls,
                                                offset_position, **kwargs)
        if (len(facecolors) == 0 and len(edgecolors) == 0) or len(paths) == 0:
            return
        gc0 = self.new_gc()
        gc0.copy_properties(gc)
        if len(edgecolors) == 0:
            gc0.set_linewidth(0.0)
        else:
            if len(linewidths):
                gc0.set_linewidth(linewidths[0])
            if len(linestyles):
                gc0.set_dashes(*linestyles[0])
            ec = to_rgba(edgecolors[0])
            if ec[3] == 0.0:
                gc0.set_linewidth(0)
            else:
                gc0.set_foreground(ec, isRGBA=True)
        fc = facecolors[0] if len(facecolors) else None
        if fc is not None and len(fc) == 4 and fc[3] == 0:
            fc = None
        tags = None
        if any(isinstance(u, str) and u.startswith(TAG_PREFIX) for u in urls):
            tags = [u[len(TAG_PREFIX):] if isinstance(u, str) and u.startswith(TAG_PREFIX) else None
                    for u in list(urls)[:len(paths)]]
        self._add(gc0, list(paths), master_transform, fc, tags)
        gc0.restore()

    def _add(self, gc, paths, transform, rgbFace, tags=None):
        """One op per path, in their order: a line-only path's rings on the grid (snapped as Agg snaps it, with the
        rules' dots taken out), a path with curves as its own path data. ``tags``, one per path, are the regions'
        codes the caller tagged them with (`TAG_PREFIX`)."""
        if tags is not None:
            tags = [t for p, t in zip(paths, tags + [None] * (len(paths) - len(tags))) if len(p.vertices)]
        if gc.get_hatch() is not None:
            raise NotImplementedError("svgmap: a hatch pattern (the overlays draw their hatches as lines)")
        if gc.get_clip_path()[0] is not None:
            raise NotImplementedError("svgmap: a clip path")
        fill, stroke = self._fill(gc, rgbFace), self._stroke(gc)
        if fill is None and stroke is None:
            return
        clip, style = self._clip(gc), (fill, stroke)
        paths = [p for p in paths if len(p.vertices)]
        if not paths:
            return
        lengths = np.fromiter((len(p.vertices) for p in paths), dtype=np.int64, count=len(paths))
        codes = np.concatenate([p.codes if p.codes is not None else _line_codes(n) for p, n in zip(paths, lengths)])
        starts = np.cumsum(lengths) - lengths
        curved = np.add.reduceat(~((codes == MPath.MOVETO) | (codes == MPath.LINETO) | (codes == MPath.CLOSEPOLY)),
                                 starts) > 0
        line = np.flatnonzero(~curved)
        if len(line) < len(paths):
            sel = np.repeat(~curved, lengths)
            codes, lengths = codes[sel], lengths[line]
            starts = np.cumsum(lengths) - lengths
        rings = []
        if len(line):
            verts = transform.transform(np.concatenate([paths[i].vertices for i in line]))
            verts[:, 1] = self.height - verts[:, 1]
            snap = gc.get_snap()
            if snap is None or snap:
                # Agg's snapping (`PathSnapper`): a rectilinear path - a panel's frame, its spines - on pixel
                # centres for an odd stroke width, else on pixel edges, so it draws crisp as in the PNG.
                which = (np.ones(len(line), dtype=bool) if snap
                         else (lengths <= _SNAP_MAX_VERTICES) & _rectilinear(verts, codes, starts))
                if which.any():
                    odd = int(np.floor(self.points_to_pixels(gc.get_linewidth()) + 0.5)) % 2
                    v = np.repeat(which, lengths)
                    verts[v] = np.floor(verts[v] + 0.5) + (0.5 if odd else 0.0)
            under = stroke[2] * UNITS if (self.lean and stroke is not None) else None
            rings = _rings(verts * UNITS, codes, starts, lengths, under)
        made = iter(rings)
        for i, p in enumerate(paths):
            op = {"clip": clip, "style": style, "rings": None, "dots": (), "curves": None,
                  "tag": tags[i] if tags is not None else None}
            if curved[i]:
                op["curves"] = self._curve_data(p, transform)
            else:
                op["rings"], op["dots"] = next(made)
            self.ops.append(op)

    # --- styles, as Agg reads the graphics context ---
    def _fill(self, gc, rgbFace):
        if rgbFace is None:
            return None
        # Agg: a forced alpha (an artist's own) replaces the face colour's, as does an RGB face.
        alpha = gc.get_alpha() if (gc.get_forced_alpha() or len(rgbFace) == 3) else rgbFace[3]
        if alpha <= 0:
            return None
        return to_hex(rgbFace[:3]), _num(alpha)

    def _stroke(self, gc):
        rgb = gc.get_rgb()
        width = self.points_to_pixels(gc.get_linewidth())
        if width <= 0 or rgb[3] <= 0:
            return None
        offset, seq = gc.get_dashes()
        dash = None
        if seq is not None:
            dash = (" ".join(_num(self.points_to_pixels(v) * UNITS) for v in seq),
                    _num(self.points_to_pixels(offset) * UNITS))
        return (to_hex(rgb[:3]), _num(rgb[3]), width, gc.get_joinstyle(), _CAPS[gc.get_capstyle()], dash)

    def _clip(self, gc):
        r = gc.get_clip_rectangle()
        if r is None:
            return None
        x, y, w, h = r.bounds
        return tuple(_num(v) for v in (x, self.height - (y + h), w, h))

    def _curve_data(self, path, transform) -> str:
        """A path with curves (a marker, a circle): written as it is, on the grid, never simplified."""
        tr = transform + Affine2D().scale(1, -1).translate(0, self.height).scale(UNITS)
        parts = []
        for verts, code in path.iter_segments(tr, simplify=False, curves=True):
            coords = "" if code == MPath.CLOSEPOLY else " ".join(map(str, np.rint(verts).astype(np.int64).tolist()))
            parts.append(_LETTERS[code] + coords)
        return "".join(parts).replace(" -", "-")

    # --- the rules and the writing ---
    def svg(self) -> str:
        width, height = round(self.width), round(self.height)
        arcs: dict = {}
        if self.lean:
            for clip in dict.fromkeys(op["clip"] for op in self.ops):
                arcs[clip] = _simplify_arcs([op for op in self.ops if op["clip"] == clip and op["rings"]],
                                            render.LEAN_SVG_SIMPLIFY_PX * UNITS)
        clips = {c: i for i, c in enumerate(dict.fromkeys(op["clip"] for op in self.ops if op["clip"] is not None))}
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
               f'viewBox="0 0 {width} {height}">']
        if clips:
            out.append("<defs>")
            out += [f'<clipPath id="c{i}"><rect x="{x}" y="{y}" width="{w}" height="{h}"/></clipPath>'
                    for (x, y, w, h), i in clips.items()]
            out.append("</defs>")
        runs: list = []                                # consecutive ops of one clip and one style
        for op in self.ops:
            if not op["rings"] and not len(op["dots"]) and op["curves"] is None:
                continue
            if runs and runs[-1][0] == (op["clip"], op["style"]):
                runs[-1][1].append(op)
            else:
                runs.append(((op["clip"], op["style"]), [op]))
        opened, clip = False, None                    # inside a clip's <g>, its scale's <g> and a style's <g>
        for n, ((run_clip, style), ops) in enumerate(runs):
            if not opened or run_clip != clip:
                if opened:
                    out.append("</g></g></g>")
                clip, opened = run_clip, True
                out.append(("<g>" if clip is None else f'<g clip-path="url(#c{clips[clip]})">')
                           + f'<g transform="scale({_num(1 / UNITS)})"><g {_style_attrs(*style)}>')
            else:
                out.append(f"</g><g {_style_attrs(*style)}>")
            out += _run_paths(ops, style, arcs.get(clip), f"b{n}")
            dots: dict = {}                           # the run's dots, one per pixel, written as the run closes
            for op in ops:
                for s in op["dots"]:
                    mid = (s[0] + s[1]) // 2
                    dots.setdefault((int(mid[0] // UNITS), int(mid[1] // UNITS)), s)
            if dots:
                dash = ' stroke-dasharray="none"' if style[1][5] is not None else ""
                d = _path_data([(s, False) for s in dots.values()], dots=True)
                out.append(f'<path fill="none" stroke-linecap="round"{dash} d="{d}"/>')
        if opened:
            out.append("</g></g></g>")
        out.append("</svg>")
        return "".join(out)


def _num(v: float) -> str:
    s = f"{float(v):.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _style_attrs(fill, stroke) -> str:
    s = [f'fill="{fill[0]}"' if fill else 'fill="none"']
    if fill and fill[1] != "1":
        s.append(f'fill-opacity="{fill[1]}"')
    if stroke:
        colour, alpha, width, join, cap, dash = stroke
        s += [f'stroke="{colour}"', f'stroke-width="{_num(width * UNITS)}"', f'stroke-linejoin="{join}"']
        if cap != "butt":
            s.append(f'stroke-linecap="{cap}"')
        if alpha != "1":
            s.append(f'stroke-opacity="{alpha}"')
        if dash is not None:
            s.append(f'stroke-dasharray="{dash[0]}"')
            if dash[1] != "0":
                s.append(f'stroke-dashoffset="{dash[1]}"')
    return " ".join(s)


def _line_codes(n: int) -> np.ndarray:
    """What a path without codes means: one line through its vertices."""
    c = np.full(n, MPath.LINETO, dtype=MPath.code_type)
    c[0] = MPath.MOVETO
    return c


def _rectilinear(verts: np.ndarray, codes: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Agg's `should_snap` in its automatic mode, for each path of the concatenated vertices: every line-to
    horizontal or vertical (within 1e-4 px)."""
    d = np.abs(np.diff(verts, axis=0))
    bent = np.append(~((d[:, 0] < 1e-4) | (d[:, 1] < 1e-4) | (codes[1:] != MPath.LINETO)), False)
    bent[np.append(starts[1:], len(verts)) - 1] = False        # the step from one path into the next
    return np.add.reduceat(bent, starts) == 0


def _rings(verts: np.ndarray, codes: np.ndarray, starts: np.ndarray, lengths: np.ndarray, dot_under) -> list:
    """Each path of the concatenated vertices (in grid units) as its (rings, dots).

    A ring starts at each MOVETO and a CLOSEPOLY closes it (its own vertex ignored, as matplotlib does); a non-finite
    vertex breaks a ring, as it breaks matplotlib's line, and leaves its pieces open. Each ring is put on the grid,
    consecutive repeats and a closing repeat dropped. Where `dot_under` is given (the rules on, the path stroked), a
    closed ring whose box's diagonal is under it - the stroke's width - is a dot instead, its span (`_spans`; merged
    with the run's other dots in `svg`, one per pixel). A ring left with fewer than 3 points (2 for a line) is
    dropped."""
    first_of_path = np.zeros(len(verts), dtype=bool)
    first_of_path[starts] = True
    base_start = (codes == MPath.MOVETO) | first_of_path
    base = np.cumsum(base_start) - 1
    base_closed = codes[np.append(np.flatnonzero(base_start)[1:], len(codes)) - 1] == MPath.CLOSEPOLY
    base_path = np.repeat(np.arange(len(starts)), lengths)[base_start]

    keep = codes != MPath.CLOSEPOLY
    xy, b = verts[keep], base[keep]
    finite = np.isfinite(xy).all(axis=1)
    new_base = np.concatenate([[True], b[1:] != b[:-1]])
    start = finite & (new_base | ~np.concatenate([[False], finite[:-1]]))
    broken = np.zeros(len(base_closed), dtype=bool)
    broken[b[~finite]] = True
    ring_base = b[start]
    closed = base_closed[ring_base] & ~broken[ring_base]
    ring_path = base_path[ring_base]
    rid = (np.cumsum(start) - 1)[finite]

    q = np.rint(xy[finite]).astype(np.int64)
    repeat = np.concatenate([[False], (q[1:] == q[:-1]).all(axis=1) & (rid[1:] == rid[:-1])])
    q, rid = q[~repeat], rid[~repeat]
    counts = np.bincount(rid, minlength=len(closed))
    first = np.cumsum(counts) - counts
    last = first + counts - 1
    closing = closed & (counts > 1)
    closing[closing] = (q[first[closing]] == q[last[closing]]).all(axis=1)
    if closing.any():
        m = np.ones(len(q), dtype=bool)
        m[last[closing]] = False
        q = q[m]
        counts = counts - closing
        first = np.cumsum(counts) - counts

    dot = np.zeros(len(closed), dtype=bool)
    if dot_under is not None and len(q):
        lo, hi = np.minimum.reduceat(q, first, axis=0), np.maximum.reduceat(q, first, axis=0)
        dot = closed & (np.hypot(*(hi - lo).T.astype(float)) < dot_under)
    kept = ~dot & (counts >= np.where(closed, 3, 2))

    out = [([], []) for _ in range(len(starts))]
    pieces = np.split(q, first[1:])
    for k in np.flatnonzero(kept):
        out[ring_path[k]][0].append((pieces[k], bool(closed[k])))
    if dot.any():
        for k, span in zip(np.flatnonzero(dot), _spans(q, np.repeat(np.arange(len(counts)), counts), dot)):
            out[ring_path[k]][1].append(span)
    return out


def _spans(q: np.ndarray, rid: np.ndarray, dot: np.ndarray) -> np.ndarray:
    """Each dot ring's longest span between its extreme points (its leftmost, rightmost, top and bottom), as a
    (2, 2) array per ring in ring order: the round-capped segment drawn for it covers what the ring's own stroke
    covers - an islet's length plus the stroke's width - where a point would draw only the stroke's width."""
    sel = dot[rid]
    pts, g = q[sel], rid[sel]
    ends = np.append(np.flatnonzero(g[1:] != g[:-1]), len(g) - 1)      # g is sorted: each ring's last point
    begins = np.concatenate([[0], ends[:-1] + 1])
    cand = []
    for axis in (0, 1):
        order = np.lexsort((pts[:, axis], g))
        cand += [pts[order[begins]], pts[order[ends]]]
    cand = np.stack(cand, axis=1)                                       # (rings, 4, 2)
    pairs = [(0, 1), (2, 3), (0, 2), (0, 3), (1, 2), (1, 3)]
    d2 = np.stack([((cand[:, i] - cand[:, j]) ** 2).sum(axis=1) for i, j in pairs], axis=1)
    best = np.asarray(pairs)[np.argmax(d2, axis=1)]
    rows = np.arange(len(cand))
    return np.stack([cand[rows, best[:, 0]], cand[rows, best[:, 1]]], axis=1)


def _keys(q: np.ndarray) -> np.ndarray:
    return ((q[:, 0] + _KEY_OFFSET) << 32) | (q[:, 1] + _KEY_OFFSET)


def _simplify_arcs(ops: list, tolerance: float) -> list:
    """Douglas-Peucker every ring and line of one clip's ops, arc by arc. A junction is a grid point two
    occurrences reach from different neighbours (or a line's end); the run between two junctions is one arc, put in
    a canonical direction and simplified once, so every path drawing it draws the same vertices. A closed ring with
    no junction is one arc from its smallest point. A ring the simplification would leave with fewer than three
    points keeps its own. Returns the simplified arcs; each op's `arcs` lists, ring by ring, the (arc, reversed)
    it is drawn from, or None for a ring that kept its own points (what `_dissolve` reads)."""
    rings = [(op, i, q, closed) for op in ops for i, (q, closed) in enumerate(op["rings"])]
    if not rings:
        return []
    keys = [_keys(q) for _, _, q, _ in rings]
    prev, nxt = [], []
    for k, (_, _, _, closed) in zip(keys, rings):
        p, n = np.roll(k, 1), np.roll(k, -1)
        if not closed:
            p[0], n[-1] = -1, -2
        prev.append(p)
        nxt.append(n)
    k_all, p_all, n_all = np.concatenate(keys), np.concatenate(prev), np.concatenate(nxt)
    lo, hi = np.minimum(p_all, n_all), np.maximum(p_all, n_all)
    order = np.lexsort((hi, lo, k_all))
    ks, ls, hs = k_all[order], lo[order], hi[order]
    same_point = ks[1:] == ks[:-1]
    other_pair = (ls[1:] != ls[:-1]) | (hs[1:] != hs[:-1])
    junctions = np.unique(ks[1:][same_point & other_pair])
    is_junction = np.isin(k_all, junctions) | (lo < 0)
    bounds = np.cumsum([0] + [len(k) for k in keys])

    arcs: dict[bytes, int] = {}
    canon: list[np.ndarray] = []
    plans = []
    for r, ((op, i, q, closed), k) in enumerate(zip(rings, keys)):
        jm = is_junction[bounds[r]:bounds[r + 1]]
        idx = np.flatnonzero(jm)
        if closed and len(idx) == 0:
            # From its smallest point, so the same ring drawn twice is one arc whichever way and wherever it starts
            # (the direction is the canonical one below; the ring keeps its own winding).
            seq = np.roll(np.arange(len(q)), -int(np.argmin(k)))
            pieces = [np.append(seq, seq[0])]
        elif closed:
            seq = np.roll(np.arange(len(q)), -idx[0])
            cuts = list(idx - idx[0]) + [len(q)]
            seq = np.append(seq, seq[0])
            pieces = [seq[a:b + 1] for a, b in zip(cuts[:-1], cuts[1:])]
        else:
            pieces = [np.arange(a, b + 1) for a, b in zip(idx[:-1], idx[1:])]
        plan = []
        for piece in pieces:
            pk = k[piece]
            fwd, back = pk.tobytes(), pk[::-1].tobytes()
            reverse = back < fwd
            key = back if reverse else fwd
            if key not in arcs:
                arcs[key] = len(canon)
                canon.append(q[piece[::-1]] if reverse else q[piece])
            plan.append((arcs[key], reverse, piece))
        plans.append((op, i, q, closed, plan))

    lengths = np.array([len(a) for a in canon])
    simple = list(canon)
    todo = np.flatnonzero(lengths >= 3)
    if len(todo):
        lines = shapely.linestrings(np.concatenate([canon[t] for t in todo]).astype(float),
                                    indices=np.repeat(np.arange(len(todo)), lengths[todo]))
        coords, index = shapely.get_coordinates(shapely.simplify(lines, tolerance, preserve_topology=False),
                                                return_index=True)
        coords = np.rint(coords).astype(np.int64)
        cuts = np.flatnonzero(np.diff(index)) + 1
        for t, c in zip(todo, np.split(coords, cuts)):
            loop = (canon[t][0] == canon[t][-1]).all()
            if len(c) >= 2 and not (loop and len(c) < 4):
                simple[t] = c

    for op, i, q, closed, plan in plans:
        parts = []
        for n, (a, reverse, _) in enumerate(plan):
            c = simple[a][::-1] if reverse else simple[a]
            parts.append(c if n == 0 else c[1:])
        out = np.concatenate(parts)
        if closed:
            out = out[:-1]
        used = [(a, reverse) for a, reverse, _ in plan]
        if len(np.unique(out, axis=0)) < (3 if closed else 2):
            out, used = q, None
        op["rings"][i] = (out, closed)
        op.setdefault("arcs", [None] * len(op["rings"]))[i] = used
    return simple


def _run_paths(ops: list, style, arcs, name: str) -> list[str]:
    """The `<path>`s of a run of ops sharing a clip and a style: one an op, as Agg draws them - except that a filled,
    opaque, round-joined run with its arcs known is dissolved (`_dissolve`), each border two of its shapes share
    written once, and that consecutive paths whose ink cannot meet share one `<path>` (`_batched`). A translucent or
    dashed run is never dissolved (translucent paths compound where they overlap; a dash pattern restarts with each
    subpath), nor one holding a curve; a dashed one is never batched."""
    fill, stroke = style
    width = stroke[2] * UNITS if stroke is not None else 0.0
    batch = stroke is None or stroke[5] is None
    tagged = any(op.get("tag") for op in ops)
    if (fill is None or fill[1] != "1" or not arcs or any(op["curves"] is not None for op in ops)
            or (stroke is not None and (stroke[1] != "1" or stroke[5] is not None or stroke[3] != "round"))):
        if tagged:
            return _one_by_one(ops)
        return _batched([op["curves"] if op["curves"] is not None else op["rings"] for op in ops
                         if op["curves"] is not None or op["rings"]], width, batch)
    alone = _overlapping(ops)
    rings = [(ring, op.get("arcs", [None] * len(op["rings"]))[i], n)
             for n, op in enumerate(ops) if n not in alone for i, ring in enumerate(op["rings"])]
    dissolved = _dissolve(rings, arcs, len(ops), members=tagged)
    if dissolved is None:
        if tagged:
            return _one_by_one(ops)
        return _batched([op["rings"] for op in ops if op["rings"]], width, batch)
    groups, inner = dissolved
    if tagged:
        out = _tagged_paths(ops, groups, alone)
        if inner and stroke is not None:
            out.append(f'<path id="{name}" fill="none" stroke-linecap="round" '
                       f'd="{_path_data([(q, False) for q in inner])}"/>'
                       f'<use href="#{name}" stroke-opacity="{_num(INNER_BORDER_PASS)}"/>')
        return out
    items = sorted([(first, [(q, True) for q in loops]) for first, loops in groups]
                   + [(n, ops[n]["rings"]) for n in alone if ops[n]["rings"]], key=lambda t: t[0])
    out = _batched([item for _, item in items], width, batch)
    if inner and stroke is not None:
        out.append(f'<path id="{name}" fill="none" stroke-linecap="round" '
                   f'd="{_path_data([(q, False) for q in inner])}"/>'
                   f'<use href="#{name}" stroke-opacity="{_num(INNER_BORDER_PASS)}"/>')
    return out


def _tag_attr(tag) -> str:
    return "" if tag is None else f' class="rg" data-code="{tag}"'


def _one_by_one(ops: list) -> list[str]:
    """A tagged run that is not dissolved: every op its own `<path>`, tagged, as Agg draws them (batching only ever
    joined paths whose ink cannot meet, so leaving it out changes no pixel)."""
    return [f'<path{_tag_attr(op.get("tag"))} d="{op["curves"] if op["curves"] is not None else _path_data(op["rings"])}"/>'
            for op in ops if op["curves"] is not None or op["rings"]]


def _tagged_paths(ops: list, groups: list, alone: set) -> list[str]:
    """A dissolved run whose ops carry tags, drawn as the dissolve draws it but with each group's fill split by tag:
    for each group, in its place, one fill per tag - its ops' own rings, which share the arcs the group's loops are
    chained from, so together they cover what the loops covered - then the loops stroked alone. The seams between
    neighbouring fills lie under the inner borders, drawn after the run as before. An op left out of the dissolve
    (`_overlapping`) is its own `<path>`, filled and stroked, tagged."""
    items = sorted([(first, ("group", members, loops)) for first, loops, members in groups]
                   + [(n, ("alone", n)) for n in alone if ops[n]["rings"]], key=lambda t: t[0])
    out = []
    for _, item in items:
        if item[0] == "alone":
            op = ops[item[1]]
            out.append(f'<path{_tag_attr(op.get("tag"))} d="{_path_data(op["rings"])}"/>')
            continue
        _, members, loops = item
        by_tag: dict = {}
        for n in sorted(members):
            if ops[n]["rings"]:
                by_tag.setdefault(ops[n].get("tag"), []).extend(ops[n]["rings"])
        out += [f'<path{_tag_attr(tag)} stroke="none" d="{_path_data(rings)}"/>' for tag, rings in by_tag.items()]
        out.append(f'<path fill="none" d="{_path_data([(q, True) for q in loops])}"/>')
    return out


def _batched(items: list, width: float, merge: bool = True) -> list[str]:
    """Each item - a path's rings, or a curve's path data - as a `<path>`, consecutive ones sharing a `<path>` while
    their boxes, grown by half the stroke and `BATCH_MARGIN_PX` of antialiasing, meet no other box in it: their ink
    cannot overlap, so drawing them as one path draws the same pixels, translucent or not, and no two paths that
    could overlap change order. A curve is always its own."""
    out, batch, taken = [], [], set()

    def close():
        if batch:
            out.append(f'<path d="{_path_data([r for rings in batch for r in rings])}"/>')
            batch.clear()
            taken.clear()

    grow = width / 2 + BATCH_MARGIN_PX * UNITS
    cell = BATCH_CELL_PX * UNITS
    for item in items:
        if isinstance(item, str):
            close()
            out.append(f'<path d="{item}"/>')
            continue
        if not merge:
            out.append(f'<path d="{_path_data(item)}"/>')
            continue
        pts = np.concatenate([q for q, _ in item])
        lo = np.floor((pts.min(axis=0) - grow) / cell).astype(np.int64)
        hi = np.floor((pts.max(axis=0) + grow) / cell).astype(np.int64)
        cells = {(x, y) for x in range(lo[0], hi[0] + 1) for y in range(lo[1], hi[1] + 1)}
        if taken & cells:
            close()
        batch.append(item)
        taken |= cells
    close()
    return out


def _overlapping(ops: list) -> set:
    """The ops of a run whose fill a later op's fill overlaps by more than `DISSOLVE_OVERLAP_PX2`: drawn on their own,
    in their place, never dissolved. Agg draws each fill over the strokes before it, so a border two shapes share is
    hidden wherever a later shape covers it, and the dissolve draws its borders after every fill. What is left is
    overlapped by nothing drawn after it, so a group drawn where its last op was, and its borders after the run, ink
    what Agg inked: of two overlapping shapes only the one beneath is left out (Benin's country, under its departments
    in the same style; the departments are still dissolved). Each op's fill is its rings under the nonzero rule: the
    rings wound as its largest one, less the others, overlaid on the grid itself (`grid_size` 1: snap-rounded, so
    GEOS never fails on a ring the grid made degenerate). Only pairs whose interiors meet are overlaid: neighbours
    that share their simplified border exactly only touch."""
    rings, owner = [], []
    for n, op in enumerate(ops):
        for q, closed in op["rings"]:
            if closed and len(q) >= 3:
                rings.append(q)
                owner.append(n)
    if len(set(owner)) < 2:
        return set()
    owner = np.array(owner)
    lines = shapely.linearrings(np.concatenate(rings).astype(float),
                                indices=np.repeat(np.arange(len(rings)), [len(q) for q in rings]))
    polys = shapely.make_valid(shapely.polygons(lines), method="structure", keep_collapsed=False)
    largest = np.lexsort((-shapely.area(polys), owner))
    first = largest[np.r_[True, owner[largest][1:] != owner[largest][:-1]]]     # each op's largest ring
    ccw = shapely.is_ccw(lines)
    wound = np.zeros(owner.max() + 1, dtype=bool)
    wound[owner[first]] = ccw[first]
    shell = ccw == wound[owner]
    geoms, index = [], []
    for o in np.unique(owner):
        mine = np.flatnonzero(owner == o)
        if len(mine) == 1:
            g = polys[mine[0]]
        else:
            g = shapely.union_all(polys[mine[shell[mine]]], grid_size=1)
            if (~shell[mine]).any():
                g = shapely.difference(g, shapely.union_all(polys[mine[~shell[mine]]], grid_size=1), grid_size=1)
            parts = shapely.get_parts(g)
            g = shapely.multipolygons(parts[shapely.get_type_id(parts) == 3])      # what the grid collapsed goes
        geoms.append(g)
        index.append(int(o))
    geoms = np.array(geoms)
    a, b = shapely.STRtree(geoms).query(geoms, predicate="intersects")
    a, b = a[a < b], b[a < b]
    meet = shapely.relate_pattern(geoms[a], geoms[b], "T********")
    a, b = a[meet], b[meet]
    over = shapely.area(shapely.intersection(geoms[a], geoms[b], grid_size=1)) > DISSOLVE_OVERLAP_PX2 * UNITS * UNITS
    return {index[i] for i in a[over]}


def _dissolve(rings: list, arcs: list, n_ops: int, members: bool = False):
    """A filled run's rings - (ring, its arcs, its op) - as shapes dissolved along the borders they share: (groups,
    inner), each group (its last op, the loops of one `<path>`) - with ``members`` (its last op, its loops, its ops) -
    `inner` the borders inside them, each once; None where a ring is open.

    An arc two ops' rings draw once each, in opposite directions - consistently wound neighbours - is a border inside
    their union; every other use of an arc is outline, one op's ring running out and back along it included (a
    spike the grid flattened: Agg hides it under any later fill, and so does its outline drawn in its place).
    Ops joined by such a border are one group, every other op a group of its own whose loops are its own rings, so
    shapes that only touch, or whose borders nearly coincide, are still separate `<path>`s as in Agg, where each
    stroke inks over the last. Within a group the nonzero fill of the
    loops is the fill of its rings (the winding number is a sum over edges, and the two copies of an inner border
    cancel), and a round-joined stroke being the union of its segments with a disc at every vertex, the loops stroked
    and each inner border stroked with round caps ink what the rings stroked did. Agg inks an inner border twice,
    once for each neighbour, and the antialiased edge of two passes is darker than one: so the caller draws the
    inner borders twice (one path, and a `<use>` of it). The loops are chained from the group's outline arcs, each
    ring's own next arc first; a ring that kept its own points is a loop of its own."""
    uses: dict = {}
    for (q, closed), plan, o in rings:
        if not closed:
            return None
        for a, reverse in plan or ():
            uses.setdefault(a, [0, 0, set()])[reverse] += 1
            uses[a][2].add(o)
    inside = {a for a, u in uses.items() if u[:2] == [1, 1] and len(u[2]) == 2}
    if not inside:
        return [(rings_of[-1][2], [q for (q, _), _, _ in rings_of]) + (({rings_of[-1][2]},) if members else ())
                for rings_of in _by_op(rings, n_ops)], []

    parent = list(range(n_ops))

    def find(o):
        while parent[o] != o:
            parent[o] = parent[parent[o]]
            o = parent[o]
        return o

    first: dict = {}
    for _, plan, o in rings:
        for a, _ in plan or ():
            if a in inside:
                if a in first:
                    parent[find(o)] = find(first[a])
                else:
                    first[a] = o

    def points(a, reverse):
        return arcs[a][::-1] if reverse else arcs[a]

    def key(p):
        return int(_keys(p[None])[0])

    by_start: dict = {}
    for r, (_, plan, o) in enumerate(rings):
        for k, (a, reverse) in enumerate(plan or ()):
            if a not in inside:
                by_start.setdefault((find(o), key(points(a, reverse)[0])), []).append((r, k))
    groups: dict = {}
    inner, done = [], set()
    for r, ((q, _), plan, o) in enumerate(rings):
        g = find(o)
        group = groups.setdefault(g, [o, [], set()])
        group[0] = max(group[0], o)
        group[2].add(o)
        loops = group[1]
        if plan is None:
            loops.append(q)
            continue
        for k0, (a0, reverse0) in enumerate(plan):
            if a0 in inside:
                if a0 not in done:
                    done.add(a0)
                    inner.append(arcs[a0])
                continue
            if (r, k0) in done:
                continue
            start = key(points(a0, reverse0)[0])
            parts, (rr, k) = [], (r, k0)
            while True:
                done.add((rr, k))
                a, reverse = rings[rr][1][k]
                c = points(a, reverse)
                parts.append(c if not parts else c[1:])
                end = key(c[-1])
                if end == start:
                    break
                own = rings[rr][1]
                nxt = (rr, (k + 1) % len(own))
                if own[nxt[1]][0] in inside or nxt in done:
                    nxt = next((u for u in by_start.get((g, end), ()) if u not in done), None)
                    if nxt is None:
                        return None
                rr, k = nxt
            loop = np.concatenate(parts)[:-1]
            if len(np.unique(loop, axis=0)) >= 2:      # a loop out and back along one segment still inks its stroke
                loops.append(loop)
    return [(first, loops) + ((ops,) if members else ()) for first, loops, ops in groups.values() if loops], inner


def _by_op(rings: list, n_ops: int) -> list:
    out = [[] for _ in range(n_ops)]
    for ring in rings:
        out[ring[2]].append(ring)
    return [o for o in out if o]


def _path_data(rings: list, dots: bool = False) -> str:
    """Relative path data: each subpath an `m` from the current point (after a `z`, the subpath's start) followed by
    implicit relative line-tos, `z` closing a ring; a dot is its span, or `h0` where its span has no length."""
    out, cur = [], np.zeros(2, dtype=np.int64)
    for q, closed in rings:
        if dots and (q[0] == q[-1]).all():
            q, end = q[:1], "h0"
        else:
            end = "z" if closed else ""
        moves = np.concatenate([[q[0] - cur], np.diff(q, axis=0)]).ravel()
        out.append("m" + " ".join(map(str, moves.tolist())) + end)
        cur = q[0] if closed else q[-1]
    return "".join(out).replace(" -", "-")
