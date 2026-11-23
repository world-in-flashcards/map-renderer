"""The prepared store's geometry: the world's boundaries made valid, healed across 180 degrees, lake-punched and
simplified once into levels, so that drawing a card is only project, cull and draw.

**Levels.** Full detail (level 0) and 20 levels sqrt(2) apart, anchored on the locator's own scale -
`inset_extent_km` over the side panel's width in pixels, 33,458 m/px - so the 12,000 km locator falls exactly on
level 19 and every other canvas draws geometry at most sqrt(2) finer than it needs. Each level is simplified at
`simplify_px` of its own pixel in degrees of latitude, chained from the next finer level and part by part (GEOS's
topology-preserving simplify of one many-part row is superlinear: Chile's gap took 135.6 s whole and 7.2 s part by
part), and segmentized again so a border along a parallel keeps its curve. A level keeping 98% of the finer level's
vertices is that level, stored once. A layer whose rows tile the ground (`COVERAGE_LAYERS`) is simplified as one
coverage, so neighbours never part.

**Lakes.** Level i punches every lake of at least (lake_min_px * level[i+1])^2, which every canvas drawn from the
level punches too; the reader punches the few in the band between per canvas. A row left entirely water is kept
whole, as `render.punch` keeps it.

**Healing** runs once, in lon/lat: snapped within `meridian_snap_deg`, joined across 180 degrees, made valid.

**Entries** (`World`, `Sea`, `Country`, `Supply`) are pickled under a store directory (`save`, `load`, `Entries`),
each beside a `.json` naming the key it was built under (`built_digest`). What an entry holds and how it is keyed is
the caller's: this module builds the layers (`build_layer`, `build_lakes`, `crossings`), and gives the canvas a card
is drawn on (`View`) and the projection helpers a card is drawn with (`project_parts`, `make_valid_within`, `cull`).
"""

from __future__ import annotations

import json
import math
import os
import pickle
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity
from pyproj import Geod, Transformer
from shapely import GeometryType

from . import render
from .render import DEFAULT_SPEC as SPEC


STORE_ALGORITHM_VERSION = 5          # bump when how a layer's levels are built changes
BACKFILL_TABLE_VERSION = 1

SQRT2 = math.sqrt(2.0)


# --- levels -------------------------------------------------------------------------------------------------

def panel_px(spec=SPEC) -> float:
    """A side panel's width in pixels (`render.panel_size_px`): fixed by the output height."""
    return render.panel_size_px(spec.output_height_px, spec)[1]


def locator_mpp(spec=SPEC) -> float:
    return spec.inset_extent_km * 1000.0 / panel_px(spec)


ANCHOR_M = locator_mpp()                         # 33,458 m/px
K_MIN, K_MAX = -9 * 2, 1                         # A/2^9 .. A*sqrt(2)
LEVELS_M = [0.0] + [ANCHOR_M * SQRT2 ** k for k in range(K_MIN, K_MAX + 1)]
LOCATOR_LEVELS = [i for i, k in enumerate(range(K_MIN, K_MAX + 1), start=1) if k >= 0]
ALL_LEVELS = list(range(len(LEVELS_M)))


def level_spec() -> dict:
    """What the levels are, for the key."""
    return {"anchor_m": round(ANCHOR_M, 6), "k": [K_MIN, K_MAX], "simplify_px": SPEC.simplify_px,
            "lake_min_px": SPEC.lake_min_px, "meridian_snap_deg": SPEC.meridian_snap_deg,
            "store": STORE_ALGORITHM_VERSION}


def level_for(mpp: float) -> int:
    """The level a canvas of `mpp` metres a pixel draws: the coarsest no coarser than the canvas."""
    best = 0
    for i, level in enumerate(LEVELS_M):
        if level <= mpp * (1 + 1e-9):
            best = i
    return best


def punch_floor(i: int) -> float:
    """The smallest lake area (m2) the store punches into level i: every canvas on the level punches it."""
    nxt = LEVELS_M[i + 1] if i + 1 < len(LEVELS_M) else LEVELS_M[i] * SQRT2
    return (SPEC.lake_min_px * nxt) ** 2


def tolerance_deg(i: int) -> float:
    """Level i's simplification, in degrees of latitude: `simplify_px` of the level's pixel (conservative in
    longitude, where a degree is shorter)."""
    return SPEC.simplify_px * LEVELS_M[i] / 111_320.0


# A straight edge in lon/lat (a border along a parallel) is a curve on the canvas. Simplifying in lon/lat drops
# every vertex such an edge had, and the chord between its ends, projected, then sags off the curve today draws
# through the source's vertices: 4.2 px at the edge of AT-3's locator (the 49th parallel). So every simplified
# level is segmentized again, short enough that a chord on a canvas curve of radius CURVE_R_M sags at most SAG_PX
# of the level's pixel: l = sqrt(8 R s). Level 1 (65 m): 0.09 deg; the locator (33 km): 2.1 deg.
CURVE_R_M = 1_000_000.0
SAG_PX = 0.2


def segment_deg(i: int) -> float:
    if LEVELS_M[i] == 0:
        return 0.0
    return math.sqrt(8 * CURVE_R_M * SAG_PX * LEVELS_M[i]) / 111_320.0


# --- flattened parts ----------------------------------------------------------------------------------------

@dataclass
class Parts:
    """Polygon parts in lon/lat, flattened for the reader: coordinates, ring offsets, part offsets into rings
    (shapely's ragged layout), each part's row and its spherical cap (unit-vector centre, angular radius)."""
    coords: np.ndarray            # (N, 2) float64
    ring_offsets: np.ndarray      # (R + 1,) int64
    part_offsets: np.ndarray      # (P + 1,) int64
    part_row: np.ndarray          # (P,) int32
    cap: np.ndarray               # (P, 4)

    @property
    def parts(self) -> int:
        return len(self.part_row)

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.coords, self.ring_offsets, self.part_offsets, self.part_row, self.cap))


def _unit(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    c = np.cos(lat)
    return np.stack([c * np.cos(lon), c * np.sin(lon), np.sin(lat)], axis=-1)


def _caps(coords: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Per part, the cap of the vertices coords[starts:ends] (its exterior ring)."""
    if len(starts) == 0:
        return np.zeros((0, 4))
    xyz = _unit(coords[:, 0], coords[:, 1])
    lengths = ends - starts
    owner = np.repeat(np.arange(len(starts)), lengths)
    idx = np.repeat(starts - np.concatenate([[0], np.cumsum(lengths)[:-1]]), lengths) + np.arange(lengths.sum())
    v = xyz[idx]
    centre = np.zeros((len(starts), 3))
    np.add.at(centre, owner, v)
    norm = np.linalg.norm(centre, axis=1)
    bad = norm < 1e-9
    centre[~bad] /= norm[~bad, None]
    centre[bad] = xyz[starts[bad]]
    ang = np.arccos(np.clip(np.einsum("ij,ij->i", v, centre[owner]), -1.0, 1.0))
    radius = np.zeros(len(starts))
    np.maximum.at(radius, owner, ang)
    return np.concatenate([centre, radius[:, None]], axis=1)


def flatten(geoms: list, rows: list[int] | None = None) -> Parts:
    """Polygon rows -> Parts. Non-polygon pieces (lines a make_valid left) are dropped."""
    rows = list(range(len(geoms))) if rows is None else rows
    arr = np.asarray([g if g is not None else shapely.Polygon() for g in geoms], dtype=object)
    parts, owner = shapely.get_parts(arr, return_index=True)
    keep = (shapely.get_type_id(parts) == 3) & ~shapely.is_empty(parts)
    parts, owner = parts[keep], owner[keep]
    if len(parts) == 0:
        return Parts(np.zeros((0, 2)), np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(0, np.int32),
                     np.zeros((0, 4)))
    _, coords, (ring_offsets, part_offsets) = shapely.to_ragged_array(parts)
    ring_offsets = ring_offsets.astype(np.int64)
    part_offsets = part_offsets.astype(np.int64)
    ext_start = ring_offsets[part_offsets[:-1]]
    ext_end = ring_offsets[part_offsets[:-1] + 1]
    return Parts(coords, ring_offsets, part_offsets, np.asarray(rows, dtype=np.int32)[owner],
                 _caps(coords, ext_start, ext_end))


def densify(parts: Parts, i: int) -> Parts:
    """Level i's parts with every edge longer than `segment_deg(i)` split evenly, on the flat arrays (nothing at
    full detail). Not `shapely.segmentize`: GEOS's densifier rebuilds polygonal output and dropped 4 of the
    Solomon Islands' 48 parts at the locator's level."""
    step = segment_deg(i)
    if step <= 0 or parts.parts == 0:
        return parts
    xy = parts.coords
    ro = parts.ring_offsets
    n = len(xy)
    last = np.zeros(n, dtype=bool)
    last[ro[1:] - 1] = True                    # a ring's closing vertex starts no edge
    d = np.zeros(n)
    d[:-1] = np.hypot(xy[1:, 0] - xy[:-1, 0], xy[1:, 1] - xy[:-1, 1])
    d[last] = 0.0
    k = np.maximum(1, np.ceil(d / step).astype(np.int64))
    k[last] = 1
    if (k == 1).all():
        return parts
    owner = np.repeat(np.arange(n), k)
    frac = (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)) / np.repeat(k, k)
    nxt = np.minimum(owner + 1, n - 1)
    out = xy[owner] + (xy[nxt] - xy[owner]) * frac[:, None]
    out[frac == 0] = xy[owner[frac == 0]]      # the original vertices exactly
    new_ro = np.concatenate([[0], np.cumsum(k)])[ro].astype(np.int64)
    starts = new_ro[parts.part_offsets[:-1]]
    ends = new_ro[parts.part_offsets[:-1] + 1]
    return Parts(out, new_ro, parts.part_offsets, parts.part_row, _caps(out, starts, ends))


def bounds(parts: Parts) -> np.ndarray:
    """Per part, its lon/lat box (minx, miny, maxx, maxy) from its exterior ring; computed once and kept."""
    b = getattr(parts, "_bounds", None)
    if b is None:
        if parts.parts == 0:
            b = np.zeros((0, 4))
        else:
            starts = parts.ring_offsets[parts.part_offsets[:-1]]
            x, y = parts.coords[:, 0], parts.coords[:, 1]
            b = np.column_stack([np.minimum.reduceat(x, starts), np.minimum.reduceat(y, starts),
                                 np.maximum.reduceat(x, starts), np.maximum.reduceat(y, starts)])
        object.__setattr__(parts, "_bounds", b)
    return b


POLE_DEG = 89.999


def polar(parts: Parts) -> np.ndarray:
    """Parts with a vertex on a pole: an edge along the pole's latitude collapses to a point in the canvas's
    projection and leaves a spike, which today's `project_healed` removes by `make_valid` after projecting. The
    reader makes these parts valid too (`POLE_OPEN_PX`)."""
    b = bounds(parts)
    return (b[:, 1] <= -POLE_DEG) | (b[:, 3] >= POLE_DEG)


def bbox_distance_km(b: np.ndarray, lon: float, lat: float) -> np.ndarray:
    """`render._bbox_distance_km` on lon/lat boxes (N, 4), vectorised: the great-circle distance from the point
    to the nearest point of each box."""
    minx, miny, maxx, maxy = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    nearest_lat = np.clip(lat, miny, maxy)
    to_min = (minx - lon + 180.0) % 360.0 - 180.0
    to_max = (maxx - lon + 180.0) % 360.0 - 180.0
    inside = ((to_min <= 0) & (to_max >= 0)) | ((maxx - minx) >= render.FULL_CIRCLE_DEG)
    offset = np.where(np.abs(to_min) < np.abs(to_max), to_min, to_max)
    nearest_lon = np.where(inside, lon, lon + offset)
    lam1, phi1 = np.radians(nearest_lon), np.radians(nearest_lat)
    lam0, phi0 = math.radians(lon), math.radians(lat)
    havers = np.sin((phi1 - phi0) / 2) ** 2 + np.cos(phi0) * np.cos(phi1) * np.sin((lam1 - lam0) / 2) ** 2
    return 2 * render.EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(havers, 0.0, 1.0)))


def cull(parts: Parts, lon: float, lat: float, reach_km: float) -> np.ndarray:
    """Indices of the parts `render.within_arc` keeps: the nearest point of the part's lon/lat box within
    `reach_km` (`render._bbox_distance_km`'s arithmetic; a spherical cap kept Vancouver Island in the corner of
    Antarctica's 18,000 km locator, which today leaves out)."""
    if parts.parts == 0:
        return np.zeros(0, dtype=np.int64)
    return np.nonzero(bbox_distance_km(bounds(parts), lon, lat) <= reach_km)[0]


def gather(parts: Parts, idx: np.ndarray):
    """The ragged arrays of the chosen parts: (coords, ring_offsets, part_offsets)."""
    if len(idx) == 0:
        return np.zeros((0, 2)), np.zeros(1, np.int64), np.zeros(1, np.int64)
    po = parts.part_offsets
    r0, r1 = po[idx], po[idx + 1]
    nrings = r1 - r0
    ring_ids = np.repeat(r0 - np.concatenate([[0], np.cumsum(nrings)[:-1]]), nrings) + np.arange(nrings.sum())
    ro = parts.ring_offsets
    c0, c1 = ro[ring_ids], ro[ring_ids + 1]
    lengths = c1 - c0
    cidx = np.repeat(c0 - np.concatenate([[0], np.cumsum(lengths)[:-1]]), lengths) + np.arange(lengths.sum())
    ring_offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    part_offsets = np.concatenate([[0], np.cumsum(nrings)]).astype(np.int64)
    return parts.coords[cidx], ring_offsets, part_offsets


def full_geometry(parts: Parts):
    """Level-0 parts back as one lon/lat (multi)polygon."""
    if parts.parts == 0:
        return shapely.Polygon()
    polys = shapely.from_ragged_array(GeometryType.POLYGON, parts.coords, (parts.ring_offsets, parts.part_offsets))
    return shapely.multipolygons(list(polys))


# --- healing and measures -----------------------------------------------------------------------------------

def crosses(geom) -> bool:
    if geom is None or geom.is_empty:
        return False
    x0, _, x1, _ = geom.bounds
    return x0 < -179.5 and x1 > 179.5


def areal(geom):
    """The polygons of a geometry, as one (`render._areal`)."""
    if geom is None or geom.is_empty:
        return shapely.GeometryCollection()
    return render._areal(geom)


def heal(geom):
    """A row made valid and, where it reaches both edges of the world, joined across 180 degrees in lon/lat
    exactly as `render.project_healed` joins it per canvas (snap within `meridian_snap_deg`, the halves west of 0
    moved by +360 and unioned) - once. Returns (geometry, healed?). `merge_seam`'s 1 m grid in the card's
    projection is not needed: the lon/lat union dissolves the shared edge exactly."""
    if geom is None or geom.is_empty:
        return geom, False
    if crosses(geom):
        joined = render.join_across_meridian(render.snap_to_meridian(geom, SPEC.meridian_snap_deg))
        return areal(shapely.make_valid(joined)), True
    return areal(shapely.make_valid(geom)), False


def unheal(geom):
    """A healed row back within [-180, 180]: what lies east of 180 moved by -360, cut at the meridian. For a lon/lat
    comparison with an unhealed geometry - `render.grounded`'s difference of Antarctica's frame and its shelves,
    which against the healed shelves (every western one moved by +360) removed none of them and framed Peter I
    Island on the continent, 387 km from a shelf front where its grounded frame is 416 km away."""
    if geom is None or geom.is_empty or geom.bounds[2] <= 180.0:
        return geom
    west = shapely.clip_by_rect(geom, -180.0, -90.0, 180.0, 90.0)
    east = shapely.affinity.translate(shapely.clip_by_rect(geom, 180.0, -90.0, 540.0, 90.0), xoff=-360.0)
    polygons = [p for g in (west, east) for p in shapely.get_parts(areal(shapely.make_valid(g)))
                if p.geom_type == "Polygon" and not p.is_empty]
    return shapely.MultiPolygon(polygons)


GEOD = Geod(ellps="WGS84")


def geodesic_area(geom) -> float:
    """Area in m2 on WGS84 (what an equal-area projection of the row measures)."""
    if geom is None or geom.is_empty:
        return 0.0
    total = 0.0
    for part in shapely.get_parts(geom):
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        total += abs(GEOD.geometry_area_perimeter(shapely.geometry.polygon.orient(part, 1.0))[0])
    return total


# --- lakes and layers ---------------------------------------------------------------------------------------

@dataclass
class Lakes:
    """Natural Earth's lakes (as `store.lakes()` gives them), valid, each one's geodesic area, at every level
    (simplified, never filtered: the reader filters by area per canvas)."""
    full: list                     # lon/lat polygons
    area_m2: np.ndarray
    levels: dict                   # level -> Parts (row = lake index)
    tree: shapely.STRtree | None = None
    shifted: list | None = None    # +360 copies, for rows healed east of 180

    def index(self) -> "Lakes":
        if self.tree is None:
            self.shifted = [shapely.affinity.translate(g, xoff=360.0) for g in self.full]
            self.tree = shapely.STRtree(np.asarray(self.full + self.shifted, dtype=object))
        return self

    def __getstate__(self):
        d = dict(self.__dict__)
        d["tree"] = d["shifted"] = None
        return d


def build_lakes(store) -> Lakes:
    frame = store.lakes()
    geoms = [areal(shapely.make_valid(g)) for g in frame.geometry.values if g is not None and not g.is_empty]
    area = np.asarray([geodesic_area(g) for g in geoms])
    levels = {}
    for i in ALL_LEVELS:
        tol = tolerance_deg(i)
        simplified = geoms if tol == 0 else [shapely.simplify(g, tol, preserve_topology=True) for g in geoms]
        levels[i] = densify(flatten(simplified), i)
    return Lakes(geoms, area, levels)


# A Natural Earth lake an added lake replaces. A lake Natural Earth draws less than half of is added from a second
# source, and Natural Earth's own polygon, misplaced, would stay drawn beside it: Lake Abaya's half outside the added
# polygon, Chamo's three quarters, a ghost outline on every card that drew both. On a card that draws an added lake,
# **a Natural Earth lake at least LAKE_REPLACED_MIN_SHARE inside that lake's polygon(s) is not drawn**, and the ground
# under the rest of it is drawn as the land it is. By geometry alone, never by name: Pyhäjärvi beside Keurusselkä (4%
# inside) and the Shardara reservoir beside the Kazakh water (0.5%) are other lakes, and stay. Measured 2026-11-08 over
# 405 added lakes: twelve Natural Earth lakes under eleven of them, the nearest to the line Lake Chamo at 26%.
# LAKE_REPLACED_VERSION is for the key of the cards that draw one.
LAKE_REPLACED_MIN_SHARE = 0.25
LAKE_REPLACED_VERSION = 1
# A filled-back piece overlaps the land around it by this much, so the level's simplified shore (at most
# `simplify_px` off the full-detail one the piece follows) leaves no hairline between them.
LAKE_FILL_OVERLAP_PX = 0.5


def ne_lake_geoms(store) -> list:
    """Natural Earth's lakes as `build_lakes` holds them (`Lakes.full`, the same index), cached for the store."""
    cache = store.__dict__.setdefault("_ne_lake_geoms", None)
    if cache is None:
        cache = [areal(shapely.make_valid(g)) for g in store.lakes().geometry.values
                 if g is not None and not g.is_empty]
        store.__dict__["_ne_lake_geoms"] = cache
    return cache


def replaced_lakes(full: list, overture: list) -> list[tuple[int, float]]:
    """``[(lake index, share inside)]``: the lakes of ``full`` (`Lakes.full`) at least `LAKE_REPLACED_MIN_SHARE` of
    whose geodesic area lies inside the union of ``overture`` (one added lake's polygons), in index
    order."""
    return [(li, share) for li, share, _ in lake_shares(full, overture) if share >= LAKE_REPLACED_MIN_SHARE]


def lake_shares(full: list, overture: list) -> list[tuple[int, float, float]]:
    """``[(lake index, share inside, area m2)]`` for every lake of ``full`` that meets ``overture``'s union."""
    polys = [areal(shapely.make_valid(g)) for g in overture]
    if not polys:
        return []
    union = shapely.union_all(polys)
    tree = shapely.STRtree(np.asarray(full, dtype=object))
    out = []
    for li in sorted(int(i) for i in tree.query(union, predicate="intersects")):
        g = full[li]
        area = geodesic_area(g)
        inside = geodesic_area(areal(shapely.intersection(g, union)))
        out.append((li, inside / area if area > 0 else 0.0, area))
    return out


@dataclass
class Layer:
    """Rows of one layer at its levels. `levels[i]` punched with every lake of at least `punch_floor(i)` (or not
    punched, `lakes` None); `plain[i]` unpunched at the locator's levels, for rows that can be a card's target.
    `lakes[r]` = [(lake index, lake area, area of the lake inside row r)] for land share's add-back."""
    name: str
    labels: list
    levels: dict
    plain: dict | None
    area_m2: np.ndarray
    healed: np.ndarray
    lakes: list | None
    seconds: dict = field(default_factory=dict)

    @property
    def nbytes(self) -> int:
        seen = {id(p): p for p in [*self.levels.values(), *(self.plain or {}).values()]}   # aliased levels once
        return sum(p.nbytes for p in seen.values())

    def vertices(self, level: int) -> int:
        return len(self.levels[level].coords) if level in self.levels else 0


def _punched_full(geom, lakes: Lakes, levels: list[int]):
    """Per level, the full-detail row less the lakes that level punches (incrementally, coarsest first: a finer
    level punches every lake a coarser one does, and more). A row left empty is kept whole (`render.punch`). Also
    each candidate lake's area inside the row."""
    n = len(lakes.full)
    cand = lakes.tree.query(geom, predicate="intersects")
    inside = []
    if len(cand):
        lake_ids = cand % n
        geoms = np.asarray(lakes.full + lakes.shifted, dtype=object)[cand]
        for li, lg in zip(lake_ids, geoms):
            cut = shapely.intersection(geom, lg)
            if not cut.is_empty:
                inside.append((int(li), float(lakes.area_m2[li]), geodesic_area(areal(cut)), lg))
    out = {}
    current, upper = geom, math.inf
    for i in sorted(levels, reverse=True):
        floor = punch_floor(i)
        add = [lg for _, a, _, lg in inside if floor <= a < upper]
        if add:
            cut = shapely.difference(current, shapely.union_all(add)) if not current.is_empty else current
            current = areal(cut)
        out[i] = current if not current.is_empty else geom
        upper = floor
    return out, [(li, a, ai) for li, a, ai, _ in inside]


def _simplify(g, tol: float):
    """`simplify(preserve_topology=True)` part by part (see the module docstring); each part keeps its own rings'
    topology, and two parts of one row may touch after it, which a fill does not show."""
    n = shapely.get_num_geometries(g)
    if n <= 1:
        return shapely.simplify(g, tol, preserve_topology=True)
    parts = shapely.simplify(shapely.get_parts(g), tol, preserve_topology=True)
    parts = [p for p in parts if not p.is_empty and p.geom_type == "Polygon"]
    return shapely.multipolygons(parts) if parts else shapely.Polygon()


ALIAS_SHARE = 0.98


def _alias(levels: dict) -> dict:
    """A level that keeps at least ALIAS_SHARE of the next finer level's vertices is that level (the same object,
    pickled once): the finer one is within the coarser one's tolerance by construction."""
    out, prev = {}, None
    for i in sorted(levels):
        p = levels[i]
        if prev is not None and tolerance_deg(i) > 0 and tolerance_deg(prev) > 0 \
                and len(p.coords) >= ALIAS_SHARE * len(out[prev].coords):
            out[i] = out[prev]
        else:
            out[i] = p
        prev = i
    return out


def _simplified(per_level: dict, levels: list[int]) -> dict:
    """Each level's rows simplified to its tolerance, chained: a level whose full-detail row is the same object as
    the next finer level's (no lake added between them) is simplified from that level's result with the
    tolerance's increment, so its distance from full detail is still at most its own tolerance, at a fraction of
    the cost (4-12x on Austria's and Norway's gaps). Where a lake changes between two levels the row is simplified
    from full detail again."""
    out, prev_src, prev_out = {}, None, None
    for i in sorted(levels):
        tol = tolerance_deg(i)
        src = per_level[i]
        if tol == 0:
            res = list(src)
        else:
            res = []
            for r, g in enumerate(src):
                if g is None or g.is_empty:
                    res.append(None)
                elif prev_src is not None and prev_src[r] is g and tolerance_deg(i - 1) > 0:
                    res.append(_simplify(prev_out[r], tol - tolerance_deg(i - 1)))
                else:
                    res.append(_simplify(g, tol))
        prev_src, prev_out = src, res
        out[i] = res
    return out


# The layers whose rows are simplified together as one coverage (`shapely.coverage_simplify`: each edge two rows share
# simplified once, so neighbours stay matched), not row by row: per-row simplification left 5-73 px2 of gaps and
# overlaps between subdivisions, and a dissolved locator drew them as faint broken borders. An entry built this way
# carries `coverage_component` in its key.
COVERAGE_LAYERS: frozenset = frozenset({"siblings"})
COVERAGE_ALGORITHM_VERSION = 2    # 2: rings oriented after simplifying (`coverage_simplify` winds some holes as
                                  # their shell, and matplotlib's nonzero fill painted them: Selenge over Darkhan-Uul;
                                  # the draw now orients every fill itself)
# A level's rows that are not a valid coverage (unmatched vertices along shared edges: EGY, BEN, COG, ROU, MDV, NLD,
# NOR, STP, GHA on 2026-11-05, mostly redrawn ground) are repaired before simplifying, never
# drawn repaired at full detail: every row's boundary noded together on this grid (about 1 cm), polygonized, each
# face given to the row holding its interior point - an overlap to the first of the rows that hold it, a gap to none.
# Measured on the nine: at most 0.03 km2 of a row moved, every one valid after.
COVERAGE_GRID_DEG = 1e-7


def coverage_component() -> dict:
    return {"layers": sorted(COVERAGE_LAYERS), "version": COVERAGE_ALGORITHM_VERSION, "grid_deg": COVERAGE_GRID_DEG}


def _coverage_repaired(rows: list) -> list:
    """`rows` made a valid coverage by noding (`COVERAGE_GRID_DEG`); the rows unchanged where they already are one."""
    arr = np.asarray(rows, dtype=object)
    if shapely.coverage_is_valid(arr):
        return rows
    lines = shapely.union_all(shapely.boundary(arr), grid_size=COVERAGE_GRID_DEG)
    faces = np.asarray(list(shapely.get_parts(shapely.polygonize(shapely.get_parts(lines)))), dtype=object)
    faces = faces[shapely.area(faces) > COVERAGE_GRID_DEG ** 2]
    tree = shapely.STRtree(arr)
    fi, ri = tree.query(shapely.point_on_surface(faces), predicate="within")
    owners: dict = {}
    for f, r in zip(fi, ri):
        owners.setdefault(int(f), []).append(int(r))
    kept: list = [[] for _ in rows]
    for f, rs in owners.items():
        kept[min(rs)].append(faces[f])
    return [shapely.union_all(k) if k else row for row, k in zip(rows, kept)]


def _coverage_simplified(per_level: dict, levels: list[int]) -> dict:
    """`_simplified` for a coverage: every row of a level simplified together, chained from the next finer level
    with the tolerance's increment where no row's full-detail source changed between them (a lake added to any row
    starts the level again from full detail, all rows at once, so the edges stay shared)."""
    out, prev_src, prev_out = {}, None, None
    for i in sorted(levels):
        tol = tolerance_deg(i)
        src = per_level[i]
        if tol == 0:
            res = list(src)
        else:
            idx = [r for r, g in enumerate(src) if g is not None and not g.is_empty]
            chain = (prev_src is not None and tolerance_deg(i - 1) > 0
                     and all(prev_src[r] is src[r] for r in range(len(src)))
                     and all(prev_out[r] is not None and not prev_out[r].is_empty for r in idx))
            base = [prev_out[r] for r in idx] if chain else _coverage_repaired([src[r] for r in idx])
            step = tol - tolerance_deg(i - 1) if chain else tol
            simplified = shapely.orient_polygons(shapely.coverage_simplify(np.asarray(base, dtype=object), step)) \
                if base else []
            res = [None] * len(src)
            for r, g in zip(idx, simplified):
                res[r] = g
        prev_src, prev_out = src, res
        out[i] = res
    return out


def build_layer(name: str, labels: list, geoms: list, lakes: Lakes | None, levels: list[int],
                plain_levels: list[int] | None = None) -> Layer:
    t0 = time.perf_counter()
    healed, flags = [], []
    for g in geoms:
        h, f = heal(g)
        healed.append(h)
        flags.append(f)
    t_heal = time.perf_counter() - t0
    area = np.asarray([geodesic_area(g) for g in healed])
    t = time.perf_counter()
    per_level = {i: [] for i in levels}
    row_lakes = []
    for g in healed:
        if lakes is None or g is None or g.is_empty:
            for i in levels:
                per_level[i].append(g)
            row_lakes.append([])
            continue
        punched, inside = _punched_full(g, lakes, levels)
        row_lakes.append(inside)
        for i in levels:
            per_level[i].append(punched[i])
    t_punch = time.perf_counter() - t
    t = time.perf_counter()
    simplified = _coverage_simplified if name in COVERAGE_LAYERS else _simplified
    out = _alias({i: densify(flatten(gs), i) for i, gs in simplified(per_level, levels).items()})
    plain = None
    if plain_levels:
        chained = simplified({i: healed for i in plain_levels}, list(plain_levels))
        plain = _alias({i: densify(flatten(chained[i]), i) for i in plain_levels})
    t_simplify = time.perf_counter() - t
    return Layer(name, list(labels), out, plain, area, np.asarray(flags), row_lakes if lakes is not None else None,
                 {"heal": t_heal, "punch": t_punch, "simplify": t_simplify,
                  "vertices_in": int(sum(shapely.get_num_coordinates(g) for g in geoms if g is not None)),
                  "parts_in": int(sum(shapely.get_num_geometries(g) for g in geoms if g is not None))})


@dataclass
class Crossings:
    """Per row of a layer: [(lake index, lake area m2, lines lon/lat, share polygon lon/lat or None)]. `lines` is
    `row.boundary ∩ lake` (a border running through the lake: `render.borders_in_water`), `share` `row ∩ lake`
    (the row's own part of the lake, tinted when the row is the card's target)."""
    rows: dict = field(default_factory=dict)


def crossings(geoms: list, lakes: Lakes, shares: bool) -> Crossings:
    """Each healed row against every lake it meets."""
    n = len(lakes.full)
    out = Crossings()
    allg = lakes.full + lakes.shifted
    for r, g in enumerate(geoms):
        if g is None or g.is_empty:
            continue
        cand = lakes.tree.query(g, predicate="intersects")
        if not len(cand):
            continue
        entries = []
        boundary = None
        for c in cand:
            li = int(c % n)
            lg = allg[c]
            if boundary is None:
                boundary = g.boundary
            lines = shapely.intersection(boundary, lg)
            lines = shapely.line_merge(lines) if lines.geom_type == "MultiLineString" else lines
            share = areal(shapely.intersection(g, lg)) if shares else None
            if (lines is None or lines.is_empty) and (share is None or share.is_empty):
                continue
            entries.append((li, float(lakes.area_m2[li]), None if lines.is_empty else lines,
                            None if share is None or share.is_empty else share))
        if entries:
            out.rows[r] = entries
    return out


# --- the backfill table -------------------------------------------------------------------------------------
# `render.backfill` keeps a gap part narrower than `backfill_max_px` or farther than a pixel from the sea. The
# table decides it once per part (measured 2026-11-01: 107,206 pieces on 31 cards, none decided
# differently): the part's geodesic half-width 2A/L and its distance to every zone (`d_plain`) and to the other
# cards' zones plus the country's own waters (`d_tint`), with the bound on the projection's distortion from the
# part's 5-degree tile, so a card looks a part up against its exact metres a pixel. Margins:
BACKFILL_EPS = 0.02          # relative slack on width and distance beyond the LAEA scale bound
BACKFILL_ABS_SLACK_M = 2.0   # absolute slack on a distance (a lon/lat contact is not a projected one to the metre)
BACKFILL_AREA_MATCH = 0.005  # a piece is the table part(s) it holds only where the areas agree within 0.5%
BACKFILL_DIST_CAP_M = 250_000.0       # distances beyond this are stored as far (the widest pixel is ~47 km)
BACKFILL_MERIDIAN_SNAP_M = 1_200.0    # `render.snap_to_meridian` moves a vertex up to 0.01 deg onto +-180
BACKFILL_TILE_DEG = 5.0


def backfill_constants() -> dict:
    return {"dist_cap_m": BACKFILL_DIST_CAP_M, "tile_deg": BACKFILL_TILE_DEG, "version": BACKFILL_TABLE_VERSION}


def local_laea(lon, lat) -> str:
    return f"+proj=laea +lat_0={lat:.6f} +lon_0={lon:.6f} +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"


def _angular_radius(geom, lon0, lat0) -> float:
    """The largest angle (radians) from (lon0, lat0) to any vertex of a lon/lat polygon."""
    xs, ys = [], []
    for ring in [geom.exterior, *geom.interiors]:
        c = np.asarray(ring.coords)
        xs.append(c[:, 0])
        ys.append(c[:, 1])
    x = np.radians(np.concatenate(xs))
    y = np.radians(np.concatenate(ys))
    l0, p0 = math.radians(lon0), math.radians(lat0)
    cosc = np.sin(p0) * np.sin(y) + np.cos(p0) * np.cos(y) * np.cos(x - l0)
    return float(np.arccos(np.clip(cosc, -1, 1)).max())


def _window(minx, miny, maxx, maxy):
    """A lon/lat window BACKFILL_DIST_CAP_M around a box, wrapped across the antimeridian, whole near a pole."""
    from shapely.geometry import box

    cap_lat = BACKFILL_DIST_CAP_M / 111_000.0
    far_lat = min(89.0, max(abs(miny), abs(maxy)) + cap_lat)
    cap_lon = min(180.0, cap_lat / max(0.01, math.cos(math.radians(far_lat))))
    lo_y, hi_y = max(-90.0, miny - cap_lat), min(90.0, maxy + cap_lat)
    if max(abs(miny), abs(maxy)) + cap_lat >= 89.0 or cap_lon >= 180.0 or maxx - minx + 2 * cap_lon >= 360.0:
        return box(-180, lo_y, 180, hi_y)
    boxes = [box(max(-180.0, minx - cap_lon), lo_y, min(180.0, maxx + cap_lon), hi_y)]
    if minx - cap_lon < -180.0:
        boxes.append(box(minx - cap_lon + 360.0, lo_y, 180.0, hi_y))
    if maxx + cap_lon > 180.0:
        boxes.append(box(-180.0, lo_y, maxx + cap_lon - 360.0, hi_y))
    return shapely.union_all(boxes)


# --- the entries --------------------------------------------------------------------------------------------

@dataclass
class World:
    key: dict
    countries: Layer               # store.countries(), at every level
    iso3: list
    lakes: Lakes
    shelves: Layer | None
    seconds: dict


@dataclass
class Sea:
    """The world's supplement: the EEZ zones at every level (unpunched) with each zone's card - the maritime
    borders and the sea a backfill test reads - and every world row's lake crossings."""
    key: dict
    zones: Layer
    zone_card: list
    world_crossings: Crossings
    seconds: dict


@dataclass
class Country:
    iso3: str
    key: dict
    codes: list                    # every card of the country, country card first
    world_drop: list               # world row labels its cards' world layer leaves out
    world_cut: Layer | None        # world rows its cards' world layer cuts (replacing the originals)
    gap: Layer | None
    gap_table: dict | None
    siblings: Layer | None         # every subdivision card's row (and held claimant units), in frame order
    own: Layer | None              # cards whose own row is not their sibling row
    own_of: dict                   # code -> ("siblings" | "own", row index)
    seconds: dict
    notes: list = field(default_factory=list)


@dataclass
class Supply:
    """A country's supplement: what stage 1 does not hold and a card needs."""
    iso3: str
    key: dict
    gap_parts: Layer | None        # the gap as one row per polygon part of the healed gap
    gap_full: list                 # those parts at full detail, lon/lat
    gap_map: list                  # per gap_parts row: the backfill table parts whose representative point it holds
    gap_crossings: Crossings | None
    cut_crossings: Crossings | None   # the world_cut rows', in the country entry's world_cut order
    sib_crossings: Crossings | None
    own_crossings: Crossings | None
    own_waters: Layer | None
    own_waters_raw: object         # the zone and internal waters, lon/lat, unhealed (store.own_waters)
    cards: dict
    added: dict                    # lake name -> [(lon/lat polygon, geodesic area m2)]
    seconds: dict


def _merge_orders(a: list, b: list) -> list:
    """One frame's row order from two copies of it, each missing one row (its own card's): b with a's row that b
    lacks put back before its successor in a, else after its predecessor, else at the end."""
    out = list(b)
    for k in [k for k in a if k not in set(b)]:
        i = a.index(k)
        succ = next((s for s in a[i + 1:] if s in out), None)
        pred = next((s for s in reversed(a[:i]) if s in out), None)
        if succ is not None:
            out.insert(out.index(succ), k)
        elif pred is not None:
            out.insert(out.index(pred) + 1, k)
        else:
            out.append(k)
    return out
PANEL_REACH_SLACK = 1.25      # the kept context's reach over the farthest framing's padded reach ...
PANEL_REACH_EXTRA_KM = 50.0   # ... plus this; a drawn panel must fall within the reach less this slack


@dataclass
class StoredBase:
    """One Overture `base` theme reader's rows kept for a panel: called with a
    lon/lat box inside the one they were read in, it answers as the reader does - the rows whose own bbox meets
    the box, in `id` order; the coast and reefs as polygons, the water as the reader's frame."""
    which: str
    box: tuple                     # (x0, y0, x1, y1), lon/lat, as read
    rows: list                     # [(id, (xmin, xmax, ymin, ymax), kind, geometry)]

    def __call__(self, bbox):
        x0, y0, x1, y1 = (float(v) for v in bbox)
        b = self.box
        eps = 1e-9
        if x0 < b[0] - eps or y0 < b[1] - eps or x1 > b[2] + eps or y1 > b[3] + eps:
            raise LookupError(f"the prepared store's {self.which} rows were read in {b}, not around {bbox}: "
                              f"the panel left the box its key reads (uv run python -m src.prepared --build)")
        hit = [r for r in self.rows if r[1][0] <= x1 and r[1][1] >= x0 and r[1][2] <= y1 and r[1][3] >= y0]
        if self.which in ("water", "zoom_water"):
            import geopandas as gpd

            return gpd.GeoDataFrame({"id": [r[0] for r in hit], "kind": [r[2] for r in hit]},
                                    geometry=[r[3] for r in hit], crs="EPSG:4326")
        return [r[3] for r in hit]


def _haversine_km(lon0, lat0, lon1, lat1) -> float:
    p0, p1 = math.radians(lat0), math.radians(lat1)
    h = math.sin((p1 - p0) / 2) ** 2 + math.cos(p0) * math.cos(p1) * math.sin(math.radians(lon1 - lon0) / 2) ** 2
    return 2 * render.EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(h)))


def panel_reach(framings: list) -> tuple:
    """``(lon, lat, km)``: the reach a panel entry keeps its context in - from the first framing's centre, every
    framing's padded reach (`render.detail_reach` of the padded extent) with `PANEL_REACH_SLACK` and
    `PANEL_REACH_EXTRA_KM` - and ``core``, the farthest a drawn panel's reach may go (`panel_covers`)."""
    lon0, lat0 = render.spherical_centroid(framings[0][0])
    core = 0.0
    for shape, _crs, _extent, padded in framings:
        lon, lat = render.spherical_centroid(shape)
        core = max(core, _haversine_km(lon0, lat0, lon, lat) + (padded[2] - padded[0]) / 1000.0)
    return (float(lon0), float(lat0), core * PANEL_REACH_SLACK + PANEL_REACH_EXTRA_KM), core


def panel_covers(entry: dict, reach: tuple) -> bool:
    """Whether a drawn panel's selection reach ``(lon, lat, km)`` lies within what the entry kept, with the slack
    left over for `render.within_arc`'s box distance, which is not a metric."""
    lon0, lat0, kept = entry["reach"]
    lon, lat, km = reach
    return _haversine_km(lon0, lat0, lon, lat) + km <= (kept - PANEL_REACH_EXTRA_KM) / PANEL_REACH_SLACK * 1.1


def _paths(root: Path) -> dict:
    return {"world": root / "world.pkl", "sea": root / "sea.pkl", "country": root / "country",
            "supply": root / "supply", "disputed": root / "disputed", "panel": root / "panel"}


def entry_path(root: Path, kind: str, iso3: str | None = None) -> Path:
    """An entry's file: ``iso3`` names a country's entries, a defunct card's own (its code, `defunct_entries`) or,
    for ``panel``, the card whose panel it holds."""
    p = _paths(Path(root))
    return p[kind] if iso3 is None else p[kind] / f"{iso3}.pkl"


def built_digest(path: Path) -> str | None:
    """The digest an entry on disk was built under (its `.json` beside it), or None where there is none."""
    meta = path.with_suffix(".json")
    if not path.exists() or not meta.exists():
        return None
    try:
        return json.loads(meta.read_text(encoding="utf-8"))["key"]["digest"]
    except (ValueError, KeyError, TypeError):
        return None


def save(obj, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    meta = {**meta, "file_bytes": path.stat().st_size}
    meta_tmp = path.with_suffix(".json.tmp")
    meta_tmp.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    os.replace(meta_tmp, path.with_suffix(".json"))


def load(path: Path):
    with Path(path).open("rb") as fh:
        return pickle.load(fh)


def _layer_meta(obj) -> dict:
    out = {}
    for name in ("countries", "shelves", "world_cut", "gap", "siblings", "own", "zones", "gap_parts", "own_waters"):
        layer = getattr(obj, name, None)
        if isinstance(layer, Layer):
            out[name] = {"rows": len(layer.labels), "bytes": layer.nbytes, "seconds": layer.seconds,
                         "healed_rows": int(layer.healed.sum())}
    return out


_WORLD_LAKES: dict = {}


def _lakes_of(root: Path) -> Lakes:
    key = str(root)
    if key not in _WORLD_LAKES:
        _WORLD_LAKES[key] = load(entry_path(root, "world")).lakes.index()
    return _WORLD_LAKES[key]


# --- the reader ---------------------------------------------------------------------------------------------

_FWD: dict = {}
_INV: dict = {}


def fwd(crs: str) -> Transformer:
    if crs not in _FWD:
        _FWD[crs] = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return _FWD[crs]


def inv(crs: str) -> Transformer:
    if crs not in _INV:
        _INV[crs] = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    return _INV[crs]


def canvas_reach(extent, crs) -> tuple:
    """`render.canvas_reach` without geopandas."""
    cx, cy = (extent[0] + extent[2]) / 2, (extent[1] + extent[3]) / 2
    lon, lat = inv(crs).transform(cx, cy)
    half = math.hypot(extent[2] - extent[0], extent[3] - extent[1]) / 2 / 1000
    return float(lon), float(lat), min(13_000.0, half * 1.15 + 100.0)


PAD_PX = 4.0          # a clip this far past the canvas keeps every stroke's canvas-edge trace out of view
# A pole edge projects to one point and the seam meridian's two sides to one curve, but their vertices lie at
# different latitudes, so the chords between them leave a slit a fraction of a pixel wide that make_valid keeps
# (131-156 px long on Antarctica's main map, to the pole). A closing then an opening by POLE_OPEN_PX (mitred)
# removes any slit or spike thinner than twice that and moves the rest by nothing a pixel shows.
POLE_OPEN_PX = 0.05


class View:
    """One canvas: projection, extent, metres a pixel, selection reach (as a card's framing records them)."""

    def __init__(self, kind: str, crs: str, extent, mpp: float, reach=None):
        self.kind = kind
        self.crs = crs
        self.extent = tuple(float(v) for v in extent)
        self.mpp = float(mpp)
        if reach is None:
            reach = canvas_reach(self.extent, crs)
        self.reach = tuple(float(v) for v in reach)

    @property
    def level(self) -> int:
        return level_for(self.mpp)

    @property
    def tolerance(self) -> float:
        return SPEC.simplify_px * self.mpp

    def padded(self, px: float = PAD_PX) -> tuple:
        p = px * self.mpp
        x0, y0, x1, y1 = self.extent
        return (x0 - p, y0 - p, x1 + p, y1 + p)


# A projected polygon with at least this many holes is made valid by `make_valid_within`'s two shortcuts; one with
# fewer by `shapely.make_valid` whole. Measured 2026-11-03: Eurasia's mainland at a main map's
# level is one polygon with 2,722 lake holes, a projection leaves it a hairline self-intersection, and GEOS's
# make_valid noded all its rings for 3.5-4 s on every canvas it crossed - most of a Nordic or Russian card's time.
MANY_HOLES = 32


def make_valid_within(polys, rect=None) -> np.ndarray:
    """`shapely.make_valid` of an array of polygons, cheaper on the few with `MANY_HOLES` or more holes:

    - with ``rect`` (the caller clips the result to it), such a polygon's holes lying wholly outside the rectangle
      are dropped first - a hole only removes area, and outside the clip there is none to remove;
    - such a polygon that is still invalid is repaired on the rings that make it so (`_repair_holed`): the holes
      that are invalid, meet another hole or are not strictly inside the shell are made valid with the shell, the
      rest put back as they were - noding a few rings instead of thousands.

    Every other polygon goes to `shapely.make_valid` unchanged, so its result is make_valid's own."""
    arr = np.asarray(polys, dtype=object)
    if arr.size == 0:
        return arr.copy()
    arr = arr.copy()
    many = np.nonzero((shapely.get_type_id(arr) == 3) & (shapely.get_num_interior_rings(arr) >= MANY_HOLES))[0]
    if rect is not None and len(many):
        x0, y0, x1, y1 = rect
        for i in many:
            p = arr[i]
            holes = [h for h in p.interiors
                     if not (h.bounds[2] < x0 or h.bounds[0] > x1 or h.bounds[3] < y0 or h.bounds[1] > y1)]
            if len(holes) < len(p.interiors):
                arr[i] = shapely.Polygon(p.exterior, holes)
        many = many[shapely.get_num_interior_rings(arr[many]) >= MANY_HOLES]
    targeted = many[~shapely.is_valid(arr[many])] if len(many) else many
    out = arr.copy()
    rest = np.ones(len(arr), dtype=bool)
    rest[targeted] = False
    out[rest] = shapely.make_valid(arr[rest])
    for i in targeted:
        out[i] = _repair_holed(arr[i])
    return out


def _repair_holed(g):
    """``shapely.make_valid(g)`` for an invalid polygon with many holes, overlaying only the rings that make it
    invalid. Falls back to make_valid whole wherever the result is not valid."""
    holes = np.asarray([shapely.Polygon(h) for h in g.interiors], dtype=object)
    shell = shapely.Polygon(g.exterior)
    shell = shell if shell.is_valid else areal(shapely.make_valid(shell))
    shapely.prepare(shell)    # unprepared, one test of a hole against Eurasia's shell took 6 ms
    bad = ~shapely.is_valid(holes) | ~shapely.contains_properly(shell, holes)
    pairs = shapely.STRtree(holes).query(holes, predicate="intersects")
    pairs = pairs[:, pairs[0] != pairs[1]]
    bad[pairs[0]] = True
    bad[pairs[1]] = True
    # make_valid keeps the faces of the noded linework by parity; folding each troublesome hole into the shell by a
    # symmetric difference keeps the same faces, an overlay of the shell with one small ring at a time (0.05-0.1 s
    # against make_valid's 0.7-1.3 s on Eurasia's shell; measured 2026-11-03, areas within 1e-11 of each other)
    core = shell
    for h in holes[bad]:
        core = shapely.symmetric_difference(core, areal(shapely.make_valid(h)))
    clean = holes[~bad]
    if len(clean) == 0:
        return core
    pieces = list(shapely.get_parts(core)) if shapely.get_type_id(core) >= 4 else [core]
    polys = [i for i, p in enumerate(pieces) if shapely.get_type_id(p) == 3]
    # each piece tests the holes (`query` prepares its input geometry, so the large piece is prepared once)
    owner = shapely.STRtree(clean).query(np.asarray([pieces[i] for i in polys], dtype=object),
                                         predicate="contains_properly")
    if len(np.unique(owner[1])) != len(clean) or len(owner[1]) != len(clean):
        return shapely.make_valid(g)
    extra: dict[int, list] = {}
    for k, h in zip(owner[0], owner[1]):
        extra.setdefault(polys[k], []).append(clean[h].exterior)
    for i, rings in extra.items():
        p = pieces[i]
        ccw = shapely.is_ccw(p.exterior)
        pieces[i] = shapely.orient_polygons(shapely.Polygon(p.exterior, [*p.interiors, *rings]), exterior_cw=not ccw)
    kind = shapely.get_type_id(core)
    out = pieces[0] if kind == 3 else \
        shapely.MultiPolygon(pieces) if kind == 6 else shapely.GeometryCollection(pieces)
    return out if out.is_valid else shapely.make_valid(g)


def project_parts(parts: Parts, idx: np.ndarray, view: View, clip: bool = True, pad_px: float = PAD_PX):
    """Chosen prepared parts projected into the view and, with ``clip``, cut to its extent padded by ``pad_px``
    (0 for a measure, `PAD_PX` for a drawer): (polygons, part indices kept, whether each was cut). Without ``clip``
    every part within half a canvas of it is kept whole (a target measured whole)."""
    if len(idx) == 0:
        return np.zeros(0, dtype=object), idx, np.zeros(0, dtype=bool)
    coords, ro, po = gather(parts, idx)
    x, y = fwd(view.crs).transform(coords[:, 0], coords[:, 1])
    xy = np.column_stack([np.asarray(x), np.asarray(y)])
    polys = shapely.from_ragged_array(GeometryType.POLYGON, xy, (ro, po))
    b = shapely.bounds(polys)
    x0, y0, x1, y1 = view.padded(pad_px) if clip else view.padded(1e6)
    finite = np.isfinite(b).all(axis=1)
    vx0, vy0, vx1, vy1 = view.extent
    pad = pad_px * view.mpp
    outside = ~finite | (b[:, 2] < vx0 - pad) | (b[:, 0] > vx1 + pad) | (b[:, 3] < vy0 - pad) | (b[:, 1] > vy1 + pad)
    if not clip:
        w, h = vx1 - vx0, vy1 - vy0
        outside = ~finite | (b[:, 2] < vx0 - 0.5 * w) | (b[:, 0] > vx1 + 0.5 * w) | \
            (b[:, 3] < vy0 - 0.5 * h) | (b[:, 1] > vy1 + 0.5 * h)
    inside = finite & (b[:, 0] >= x0) & (b[:, 2] <= x1) & (b[:, 1] >= y0) & (b[:, 3] <= y1)
    cross = ~outside & ~inside
    pole = ~outside & polar(parts)[idx]
    if pole.any():
        e = POLE_OPEN_PX * view.mpp
        fixed = shapely.make_valid(polys[pole])
        fixed = shapely.buffer(shapely.buffer(fixed, e, join_style="mitre"), -e, join_style="mitre")
        fixed = shapely.buffer(shapely.buffer(fixed, -e, join_style="mitre"), e, join_style="mitre")
        polys[pole] = np.asarray([areal(g) for g in fixed], dtype=object)
    if clip and cross.any():
        polys[cross] = shapely.clip_by_rect(make_valid_within(polys[cross], (x0, y0, x1, y1)), x0, y0, x1, y1)
    keep = ~outside & ~shapely.is_empty(polys)
    return polys[keep], idx[keep], cross[keep]


def project_geoms(geoms, crs: str):
    """Shapely lon/lat geometries projected, one pyproj call for all of them (not made valid)."""
    arr = np.asarray(geoms, dtype=object)
    if arr.size == 0:
        return arr
    t = fwd(crs)

    def f(xy):
        x, y = t.transform(xy[:, 0], xy[:, 1])
        return np.column_stack([np.asarray(x), np.asarray(y)])
    return shapely.transform(arr, f)


_CENTRE = re.compile(r"\+lat_0=(-?[\d.eE+]+) \+lon_0=(-?[\d.eE+]+)")


def centre_of(crs: str) -> tuple[float, float]:
    """A card's LAEA projection's centre (lon, lat), read off its proj string."""
    m = _CENTRE.search(crs)
    if not m:
        raise ValueError(f"no laea centre in {crs!r}")
    lat0, lon0 = map(float, m.groups())
    return lon0, lat0


def bbox_cull(b: np.ndarray, lon: float, lat: float, reach_km: float) -> np.ndarray:
    """Indices of lon/lat boxes (N, 4) within `reach_km` of a point (`render._bbox_distance_km`)."""
    if len(b) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.nonzero(bbox_distance_km(b, lon, lat) <= reach_km)[0]


def _simple_parts(geoms) -> np.ndarray:
    arr = np.asarray([g for g in geoms if g is not None], dtype=object)
    if arr.size == 0:
        return np.zeros(0, dtype=object)
    parts = shapely.get_parts(arr)
    while True:
        multi = shapely.get_type_id(parts) >= 4
        if not multi.any():
            return parts
        parts = np.concatenate([parts[~multi], shapely.get_parts(parts[multi])])


def explode_polygons(geoms) -> np.ndarray:
    """Every Polygon part of the given geometries (collections and multipolygons opened, lines dropped)."""
    parts = _simple_parts(geoms)
    if len(parts) == 0:
        return parts
    return parts[(shapely.get_type_id(parts) == 3) & ~shapely.is_empty(parts)]


def union(polys):
    """The polygons as one valid geometry, or None where there are none."""
    polys = [p for p in polys if p is not None and not p.is_empty]
    if not polys:
        return None
    u = areal(shapely.union_all(make_valid_within(np.asarray(polys, dtype=object))))
    return None if u.is_empty else u


class Entries:
    """The store's entries on disk, loaded on first use and kept: the world's for the process, a country's while
    its cards are drawn (a worker's batch is one country, so the last ``keep`` countries are held)."""

    def __init__(self, root: Path, keep: int = 2):
        self.root = Path(root)
        self.keep = keep
        self._world = self._sea = None
        self._countries: dict = {}

    @property
    def world(self) -> World:
        if self._world is None:
            self._world = load(entry_path(self.root, "world"))
            self._world.lakes.index()
        return self._world

    @property
    def sea(self) -> Sea:
        if self._sea is None:
            self._sea = load(entry_path(self.root, "sea"))
        return self._sea

    def country(self, iso3: str) -> tuple:
        """(country entry, supply, disputed entry or None): a country's, or a defunct card's own under its code."""
        if iso3 not in self._countries:
            path = entry_path(self.root, "country", iso3)
            if not path.exists():
                raise FileNotFoundError(f"no prepared store for {iso3} in {self.root} "
                                        f"(uv run python -m src.prepared --build {iso3})")
            dpath = entry_path(self.root, "disputed", iso3)
            entry = (load(path), load(entry_path(self.root, "supply", iso3)), load(dpath) if dpath.exists() else None)
            while len(self._countries) >= self.keep:
                self._countries.pop(next(iter(self._countries)))
            self._countries[iso3] = entry
        return self._countries[iso3]

    def panel(self, code: str) -> dict:
        """A wrapped detail panel's entry (`build_panel`), loaded each time it is asked for: one card reads it."""
        path = entry_path(self.root, "panel", code)
        if not path.exists():
            raise FileNotFoundError(f"no prepared panel entry for {code} in {self.root} "
                                    f"(uv run python -m src.prepared --build)")
        return load(path)


def lake_fractions(world: World, view: View) -> dict:
    """Each nearby lake's share inside the canvas (1 wholly inside, 0 outside), by its parts at the canvas's level."""
    lk = world.lakes
    parts = lk.levels[view.level]
    idx = cull(parts, *view.reach)
    if len(idx) == 0:
        return {}
    coords, ro, po = gather(parts, idx)
    x, y = fwd(view.crs).transform(coords[:, 0], coords[:, 1])
    polys = shapely.from_ragged_array(GeometryType.POLYGON, np.column_stack([x, y]), (ro, po))
    whole = shapely.area(polys)
    clipped = shapely.area(shapely.clip_by_rect(shapely.make_valid(polys), *view.extent))
    acc: dict = {}
    for li, w_, c_ in zip(parts.part_row[idx], whole, clipped):
        a = acc.setdefault(int(li), [0.0, 0.0])
        a[0] += w_
        a[1] += c_
    return {li: (c_ / w_ if w_ > 0 else 0.0) for li, (w_, c_) in acc.items()}


def locator_extent_m(area_m2: float, spec=SPEC, main_width_m: float | None = None) -> float:
    """`render.locator_extent_m` from the region's stored geodesic area: what it measures in the locator's
    equal-area projection, without projecting the region. With ``main_width_m`` - the main map's canvas width, given
    only for a card whose locator the caller floors on its main map - at least `LOCATOR_MAIN_FLOOR` times it, at most
    `locator_max_extent_km`."""
    floor = spec.inset_extent_km * 1000.0
    cap = spec.locator_max_extent_km * 1000.0
    if not (area_m2 > 0 and math.isfinite(area_m2)) or area_m2 <= spec.locator_max_region_share * floor ** 2:
        width = floor
    else:
        width = min(math.sqrt(area_m2 / spec.locator_max_region_share), cap)
    if main_width_m is not None and main_width_m > 0:
        width = max(width, min(LOCATOR_MAIN_FLOOR * main_width_m, cap))
    return width


# --- the locator's floor on the main map -------------------------------------------------------------------
# **The locator is at least LOCATOR_MAIN_FLOOR times the main map, at most `locator_max_extent_km`**: a locator no
# wider than its main map zooms *in* - the US Minor Outlying Islands' 15,600 km main map over a 12,000 km locator,
# Russia's shared 10,800 km frame drawn as a wedge or past the locator's edge on all its subdivision cards. A caller
# passes `locator_extent_m` the main map's width only for the cards it applies the floor to, so every other card's
# locator is drawn exactly as before. A module constant, not a `RenderSpec` field (whose hash reaches every map).
LOCATOR_MAIN_FLOOR = 1.5
