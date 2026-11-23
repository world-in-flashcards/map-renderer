"""Readers and repairs for the boundary datasets a map is drawn from, apart from any one project's tables.

Three kinds of thing live here, each taking the tables that switch it on as arguments:

**Cells.** A dataset cell arrives as str, None, NaN or R's literal ``NA`` (`_text`); GADM's identifiers, unit types
and native names, Natural Earth's attributes and geoBoundaries' codes each have a normaliser that reads the shape
the dataset writes (`normalise_gid`, `gadm_type`, `native_name`, `_first_valid`, `normalise_iso3166_2`).

**Repairs.** A dataset files ground under the wrong unit, swaps two units' polygons, leaves a unit's islands out,
or lags a law that moved ground or made a unit. Each repair here is keyed on the defective code or value, never on
a name, and **guarded by points from a source independent of the dataset**: it raises where the dataset has been
fixed (so the entry is removed rather than applied twice) or where the data moved under the entry. The caller
passes the entries and a ``label`` naming its table in the messages.

**Overture Maps.** The `divisions` and `base` themes of one pinned release, read from a local mirror with DuckDB,
never remotely: a reader's rows come back in `id` order, selected by geometry, subtype and class, never by name,
and an absent or half-pulled mirror is refused rather than silently replaced by another source.
"""

from __future__ import annotations

import hashlib
import re
import threading
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely import make_valid, union_all
from shapely.geometry.base import BaseGeometry


# --- cells ------------------------------------------------------------------------------------------------

# Natural Earth's placeholders for a missing value.
NE_MISSING = {"-99", "", "NA", None}

# GADM's GID_1 reads <ISO3>.<n>_<v> in all but one file: Ghana's has no separator (GHA1_2 ... GHA16_2). Inserting
# the missing dot is lossless and unambiguous: no well-formed GID_1 has digits right after its three letters.
GADM_GID_NODOT_RE = re.compile(r"^([A-Za-z]{3})(\d+)(_\d+)$")

# Which half of a pipe-separated native name a country keeps (`native_name`).
FIRST, SECOND = 0, 1


def _text(value) -> str:
    """Dataset cells arrive as str, None, NaN or the literal 'NA'. Normalise to str."""
    if value is None:
        return ""
    text = str(value).strip()
    if text in {"NA", "nan", "None", "<NA>"}:
        return ""
    return text


def _category(value) -> str:
    """A region type as one lowercase noun.

    Neither source gives one cleanly: Natural Earth stores alternatives pipe-separated
    ("Commune|Municipality", "Voivodeship|Province") and GADM wraps some in literal quotes
    ("'autonomous region'"). Take the first alternative and drop the quoting.
    """
    text = _text(value).split("|")[0].strip().strip("\"'").strip()
    return text.lower()


def _first_valid(gdf: gpd.GeoDataFrame, columns: tuple[str, ...]):
    """First non-placeholder value across a set of columns, row-wise."""
    result = None
    for column in columns:
        if column not in gdf.columns:
            continue
        series = gdf[column].astype("string").str.strip()
        series = series.where(~series.isin(list(NE_MISSING - {None})))
        result = series if result is None else result.fillna(series)
    if result is None:
        raise KeyError(f"none of {columns} present in Natural Earth attributes")
    return result


def normalise_gid(value) -> str:
    """``GHA1_2`` -> ``GHA.1_2``. Anything already canonical is returned unchanged."""
    text = _text(value)
    m = GADM_GID_NODOT_RE.match(text)
    return f"{m.group(1)}.{m.group(2)}{m.group(3)}" if m else text


def normalise_iso3166_2(value: str, iso3: str, alpha2: str) -> str:
    """One country's subdivision code in ISO 3166-2 form.

    geoBoundaries records the right codes in five different shapes, and the four that are
    not ``XX-nn`` made six countries unusable: Belgium writes ``BRU``, South Africa ``EC``,
    North Korea ``KP01``, Slovenia ``SI03``, Zimbabwe ``ZW10``, Syria ``SYR-DI``. Each is
    the correct code with the prefix or hyphen missing, so this recovers them mechanically
    from the country's own alpha-2 rather than by a table of exceptions.

    A value that is just the country's own code is not a subdivision code at all - China
    puts ``CHN`` on all 34 provinces - so it is left alone to be rejected upstream.
    """
    value = _text(value)  # "NA" is R's null marker, not a two-letter subdivision code
    if not value or not alpha2:
        return value
    if value in {iso3, alpha2}:
        return value
    if re.fullmatch(rf"{alpha2}-\S+", value):  # already ISO 3166-2
        return value
    if re.fullmatch(rf"{alpha2}[^A-Z0-9]\S+", value):  # wrong separator: AF_KAN, CF=OP
        return f"{alpha2}-{value[len(alpha2) + 1:]}"
    if re.fullmatch(rf"{iso3}-(\S+)", value):  # alpha-3 prefix: SYR-DI
        return f"{alpha2}-{value[len(iso3) + 1:]}"
    if re.fullmatch(rf"{alpha2}[A-Z0-9]+", value):  # no hyphen: KP01, SI03, ZW10
        return f"{alpha2}-{value[len(alpha2):]}"
    if re.fullmatch(r"[A-Z0-9]{1,3}", value):  # no prefix: EC, BRU
        return f"{alpha2}-{value}"
    return value


def is_placeholder_code(value) -> bool:
    """Whether Natural Earth invented this ISO 3166-2 code rather than reading it.

    It marks them with a trailing "~" - 176 rows across 56 countries - plus one
    X-numbered code without the marker. They pass an ISO 3166-2 pattern check but are not
    identity: Natural Earth may later assign a real one, and anything keyed on the invented
    code would then lose its unit.
    """
    text = _text(value)
    return "~" in text or bool(re.match(r"^[A-Z]{2}-X\d", text))


def drop_unidentified(gdf: gpd.GeoDataFrame, column: str) -> gpd.GeoDataFrame:
    """Rows whose identifying column is missing.

    GADM is generated in R and writes missing values as the literal string "NA". GBR
    ships an ADM1 row that is "NA" in every column including GID_1, which would otherwise
    become a region whose code is the string "NA". A row without a code has no identity
    and cannot be a region.
    """
    return gdf[gdf[column].map(_text) != ""]


def repair_truncation(value, truncations: dict) -> str:
    """Undo GADM's 32-character truncation where ``truncations`` (defective value -> full value) knows the
    full value."""
    text = _text(value)
    return truncations.get(text, text)


def gadm_type(value, truncations: dict, spelling: dict) -> str:
    """GADM's unit type as one lowercase noun, with its own defects repaired.

    ``truncations`` and ``spelling`` map a defective value to its repair: the first GADM's 32-character
    truncation (`repair_truncation`), the second a misspelt type.
    """
    text = _category(repair_truncation(value, truncations))
    return spelling.get(text, text)


def native_name(value, iso3: str = "", code: str = "", *, separators: dict, by_country: dict,
                by_code: dict) -> str:
    """One native name out of a cell that may hold several.

    Alternatives identical after stripping collapse to one - four Chinese rows are the same
    string written twice, where the pipe carries nothing at all. A cell with no pipe is
    returned unchanged. ``separators`` repairs a cell whose separator the dataset wrote wrong (defective value ->
    repaired value); which half to keep is ``by_code`` (the unit's code -> `FIRST` or `SECOND`), else
    ``by_country`` (alpha-3 -> the same), else `FIRST`.
    """
    text = _text(value)
    text = separators.get(text, text)
    if "|" not in text:
        return text
    parts = [p.strip() for p in text.split("|")]
    parts = list(dict.fromkeys(p for p in parts if p))
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    wanted = by_code.get(code)
    if wanted is None:
        wanted = by_country.get(iso3, FIRST)
    return parts[min(wanted, len(parts) - 1)]


# --- geometry ---------------------------------------------------------------------------------------------

# How close, in degrees (about a centimetre), a fragment cut off a giving unit must lie to a unit to count as
# touching it (`move_pieces`): the fragment and the receiver share an edge computed from the same geometry, so
# anything above floating-point noise means they do not touch.
PIECE_TOUCH_DEG = 1e-7
# The opening, in degrees (about 2 km), that finds the strips a cut leaves a giver where the clip's line runs just
# inside the dataset's: what the opening removes from the giver, and lies within the reach of the unit, goes to the
# unit (`cut_units`, `move_gadm_ground`).
OVERTURE_UNIT_STRIP_DEG = 0.02
OVERTURE_UNIT_STRIP_REACH_DEG = 0.03
# The country's uncovered land within this reach of an added polygon goes with it (`add_gadm_ground`): about 2 km.
GADM_GROUND_ADDED_REACH_DEG = 0.02
# The reach of a repair point of the kind ``"near"``: the giver's nearest part moves only within it, in metres.
GADM_MISFILED_NEAR_M = 250.0
# An island part a dataset's units already overlap by more than this share is the coast's mismatch, not an island
# they left out (`add_gb_islands`).
GB_ISLANDS_MAX_SHARED = 0.5
# A zone no card's land is keyed to is a card's where at least the share of its land lies within the reach of it
# (`card_for_zone`, `zone_islands`).
EEZ_UNKEYED_REACH_KM = 30.0
EEZ_UNKEYED_MIN_SHARE = 0.9
NAUTICAL_MILE_M = 1852.0
# A piece of Antarctica's unclaimed land under this area is a slit between two claims' limits (`_unclaimed_land`).
ANTARCTIC_SLIVER_KM2 = 1.0


def _polygonal(geometry: BaseGeometry | None) -> BaseGeometry | None:
    """The polygonal part of a geometry - a clip's stray lines and points dropped - or None."""
    from shapely import get_parts
    from shapely.geometry import MultiPolygon, Polygon

    if geometry is None or geometry.is_empty:
        return None
    if isinstance(geometry, (Polygon, MultiPolygon)):
        return geometry
    parts = [p for p in get_parts(geometry) if isinstance(p, (Polygon, MultiPolygon))]
    return union_all(parts) if parts else None


def _parts_of(geometry: BaseGeometry) -> list:
    """The polygons of a geometry."""
    from shapely import get_parts

    return [q for q in get_parts(geometry) if q.geom_type == "Polygon" and not q.is_empty]


def gadm_gid_level(gid: str) -> int:
    """The GADM level a GID names, read off its own shape: ``GIN.8_1`` is 1, ``GIN.8.1_1`` 2, ``GIN.8.4.6_1`` 3."""
    return str(gid).split("_")[0].count(".")


def _without_cut_off(original: BaseGeometry, clipped: BaseGeometry) -> BaseGeometry:
    """``clipped`` less every piece the trim cut off: **of each of the original's parts only its
    largest remaining piece is drawn**, so a sliver the clip detaches is not drawn as if it were an exclave.
    A part the unit already had - an island - stays; a trim never splits one part into two. What is dropped
    is ground no subdivision draws."""
    from shapely import union_all

    def parts(g):
        return list(getattr(g, "geoms", [g]))

    pieces = [p for p in parts(clipped) if not p.is_empty and p.area > 0]
    kept = []
    for part in parts(original):
        mine = [p for p in pieces if p.intersection(part).area > 0.5 * p.area]
        if mine:
            kept.append(max(mine, key=lambda p: p.area))
    return union_all(kept) if kept else clipped


def cut_own_ground(world: gpd.GeoDataFrame, own: BaseGeometry | None,
                   min_share: float = 0.5) -> gpd.GeoDataFrame:
    """`world` with `own` cut out of every row holding at least `min_share` of it.

    A row that contains most of the card's own country is a fold (France around Reunion), and a
    row that merely borders it overlaps it by nothing, so it is left exactly as it was.
    """
    if own is None or own.is_empty:
        return world
    own = make_valid(own)
    touching = world.geometry.intersects(own)
    if not touching.any() or own.area == 0:
        return world
    cut = world.copy()
    for index in world.index[touching]:
        geometry = make_valid(world.geometry.loc[index])
        if geometry.intersection(own).area >= min_share * own.area:
            cut.loc[index, "geometry"] = geometry.difference(own)
    return cut


def internal_waters(land: BaseGeometry, zone: BaseGeometry, blockers, reach_m: float | None = None) -> BaseGeometry | None:
    """The water a country's land and zone enclose that nothing else claims, in lon/lat.

    The holes of (land union zone) that touch the land, less every geometry in `blockers` - all
    land, and every
    other maritime polygon of any kind. Land keeps an enclaved state out (Lesotho is a hole in
    South Africa and not its water); the maritime polygons keep a contested area out, since the
    caller keeps overlapping claims and joint regimes out of every zone so that no card attributes them,
    and a hole in one country's zone must not bring them back.

    ``reach_m`` (a territorial sea's breadth, in metres) also takes a hole within that geodesic distance of the
    land: no high-seas pocket comes within a territorial sea of a coast.
    """
    from shapely import get_parts
    from shapely.geometry import Polygon

    try:
        joined = make_valid(union_all([make_valid(land), make_valid(zone)]))
    except Exception:  # noqa: BLE001 - a cosmetic addition; the zone still draws without it
        return None
    # Only a hole touching the land. Internal waters lie on the landward side of a baseline, so
    # they always meet the coast; a hole bounded by the zone alone is a high-seas pocket -
    # international water no state owns. Japan's zone encloses one south of Honshu, and filling
    # every hole tinted it as Japan's, which is exactly the false claim this module refuses to
    # make with contested water.
    #
    # **With ``reach_m``, a hole within a territorial sea of the land is the country's too**: Marine Regions cuts
    # its zones round reefs, drying banks and islets its own coastline draws and Natural Earth's land does not, so
    # they would stay white inside the tinted sea (Mayotte's barrier reef). A pocket of high seas lies beyond 200 nm
    # of every coast, so a hole reaching within a territorial sea of the land is not one; Japan's pocket south of
    # Honshu (267 km) and the Sea of Okhotsk's (192 km) stay white.
    land = make_valid(land)
    rings = [Polygon(ring) for part in get_parts(joined) if part.geom_type == "Polygon" for ring in part.interiors]
    holes = [hole for hole in rings if hole.distance(land) < 1e-6
             or (reach_m is not None and geodesic_gap_m(hole, land) <= reach_m)]
    if not holes:
        return None
    water = make_valid(union_all(holes))
    near = [make_valid(g) for g in blockers if g is not None and not g.is_empty and g.intersects(water)]
    if near:
        try:
            water = make_valid(water.difference(union_all(near)))
        except Exception:  # noqa: BLE001 - never tint water we could not clear of claims
            return None
    # An emptied difference is still a Polygon - `POLYGON EMPTY` - so the empties are dropped
    # explicitly, or an enclave cleared by its own land came back as water of no area.
    polys = [p for p in get_parts(water)
             if p.geom_type in ("Polygon", "MultiPolygon") and not p.is_empty]
    return union_all(polys) if polys else None


def geodesic_gap_m(a: BaseGeometry, b: BaseGeometry) -> float:
    """The geodesic distance in metres between the nearest points of two lon/lat geometries."""
    from pyproj import Geod
    from shapely.ops import nearest_points

    p, q = nearest_points(a, b)
    return float(Geod(ellps="WGS84").inv(p.x, p.y, q.x, q.y)[2])


def card_for_zone(zone, lands, reach_km: float = EEZ_UNKEYED_REACH_KM,
                  min_share: float = EEZ_UNKEYED_MIN_SHARE) -> str | None:
    """The card whose land lies almost wholly within `reach_km` of `zone`, or None.

    `zone` and every land geometry are in one equal-area CRS, in metres. Of several cards
    the smallest wins: the island, never a continent that reaches the same water.
    """
    reach = zone.buffer(reach_km * 1000.0)
    best = None
    for code, land in lands:
        if land is None or land.is_empty or land.area == 0 or not land.intersects(reach):
            continue
        if land.intersection(reach).area / land.area >= min_share:
            if best is None or land.area < best[1]:
                best = (code, land.area)
    return best[0] if best else None


def zone_islands(zone, lands, reach_km: float = EEZ_UNKEYED_REACH_KM,
                 min_share: float = EEZ_UNKEYED_MIN_SHARE) -> tuple[str | None, list[int]]:
    """The card a zone no card holds is tinted on, and the indices of the parts of its land that are
    the zone's islands: ``(None, [])`` where no card has one.

    ``lands`` is ``[(code, [part, ...])]``. A part is an island of the zone where at least
    ``min_share`` of it lies within ``reach_km`` of it - `card_for_zone`'s test, taken part by part, so
    a continent whose coast meets the zone (Alaska's mainland, West Timor beside Oecusse) is not an
    island and an island off it is; of several cards the one with the most island area. ``zone`` and
    every part are in one equal-area CRS, in metres.
    """
    reach = zone.buffer(reach_km * 1000.0)
    rx0, ry0, rx1, ry1 = reach.bounds
    best: tuple[str | None, list[int], float] = (None, [], 0.0)
    for code, parts in lands:
        found, area = [], 0.0
        for index, part in enumerate(parts):
            if part is None or part.is_empty or part.area <= 0:
                continue
            px0, py0, px1, py1 = part.bounds
            if px0 > rx1 or rx0 > px1 or py0 > ry1 or ry0 > py1 or not part.intersects(reach):
                continue
            if part.intersection(reach).area / part.area >= min_share:
                found.append(index)
                area += part.area
        if found and area > best[2]:
            best = (code, found, area)
    return best[0], best[1]


def territorial_sea(land: BaseGeometry, nautical_miles: float) -> BaseGeometry:
    """The band of ``nautical_miles`` around ``land``, land included, in EPSG:4326 - buffered on an
    azimuthal equidistant projection centred on the land, so the breadth is true in every direction."""
    centre = land.centroid
    local = (f"+proj=aeqd +lat_0={centre.y} +lon_0={centre.x} +x_0=0 +y_0=0 "
             "+datum=WGS84 +units=m +no_defs")
    shape = gpd.GeoSeries([land], crs="EPSG:4326").to_crs(local)
    band = shape.buffer(nautical_miles * NAUTICAL_MILE_M, resolution=64)
    return make_valid(band.to_crs("EPSG:4326").iloc[0])


def _unclaimed_land(land: BaseGeometry, claims, crs) -> BaseGeometry | None:
    """Antarctica's land no claim covers: `land` less the union of `claims`,
    every piece under `ANTARCTIC_SLIVER_KM2` (measured on EPSG:3031, the polar equal-area view)
    dropped - the subtraction leaves zero-area slits where two claims' limits meet, and a slit drawn
    as land would be a stray piece on the card. None where nothing is left."""
    from shapely import get_parts
    from shapely.geometry import MultiPolygon

    claimed = make_valid(union_all([make_valid(g) for g in claims]))
    rest = _polygonal(make_valid(make_valid(land).difference(claimed)))
    if rest is None:
        return None
    pieces = [p for p in get_parts(rest) if not p.is_empty]
    areas = gpd.GeoSeries(pieces, crs=crs).to_crs("EPSG:3031").area / 1e6
    kept = [p for p, km2 in zip(pieces, areas) if km2 >= ANTARCTIC_SLIVER_KM2]
    return MultiPolygon(kept) if kept else None


def boxes_and_shapes_meet_lonlat(a: BaseGeometry, b: BaseGeometry) -> bool:
    """Whether two lon/lat geometries meet, their boxes compared first."""
    ax0, ay0, ax1, ay1 = a.bounds
    bx0, by0, bx1, by1 = b.bounds
    if ax0 > bx1 or bx0 > ax1 or ay0 > by1 or by0 > ay1:
        return False
    return bool(a.intersects(b))


def _metres_to(geometry: BaseGeometry, lon: float, lat: float) -> float:
    """The distance in metres from ``geometry`` to the point, in an azimuthal projection centred on the point: exact
    enough within the few hundred metres and tens of kilometres the repairs measure."""
    from pyproj import Transformer
    from shapely.geometry import Point
    from shapely.ops import transform

    project = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m",
                                   always_xy=True).transform
    return transform(project, geometry).distance(Point(0.0, 0.0))


def _part_at(geometry: BaseGeometry | None, kind: str, lon: float, lat: float):
    """The polygon part of ``geometry`` a repair's point names: the one covering it (``"part"``, ``"row"``), else for
    ``"near"`` the nearest within `GADM_MISFILED_NEAR_M`; None where none does."""
    from shapely.geometry import Point

    if geometry is None or geometry.is_empty:
        return None
    parts = list(getattr(geometry, "geoms", [geometry]))
    point = Point(lon, lat)
    covering = next((p for p in parts if p.covers(point)), None)
    if covering is not None or kind != "near":
        return covering
    distance, nearest = min(((_metres_to(p, lon, lat), p) for p in parts), key=lambda pair: pair[0])
    return nearest if distance <= GADM_MISFILED_NEAR_M else None


# --- repairs ----------------------------------------------------------------------------------------------

def move_pieces(frame: gpd.GeoDataFrame, code: str, pieces: list[BaseGeometry], *,
                label: str = "the moved pieces") -> gpd.GeoDataFrame:
    """``frame`` with ``pieces`` added to the unit ``code`` and removed from every other unit.

    ``frame`` is indexed by code, one row a unit; ``label`` names the caller's table in the messages.

    **A fragment the move cuts off a giver goes with the pieces**: a part of a giving unit that did
    not exist before the move, is not its largest part, and touches the receiving unit and no other.
    A clip from another dataset never follows Overture's lines exactly, and what lies between the
    two lines would otherwise stay behind as an enclave of the giver - Halabja's strip, clipped by
    COD-AB's subdistrict, left 0.08 km2 of Darbandikhan Central between it and the Iranian border.
    """
    from shapely import union_all

    if code not in frame.index:
        raise LookupError(f"{label} names {code}, which the dataset does not draw")
    idle = [i for i, piece in enumerate(pieces) if piece.difference(frame.loc[code, "geometry"]).area <= 0]
    if idle:
        raise LookupError(f"{label}: piece {', '.join(map(str, idle))} of {code} "
                          "adds no ground to it - the table is stale or the clip misses the division")
    moved = union_all(pieces)
    frame = frame.copy()
    before = {c: g for c, g in zip(frame.index, frame.geometry)}
    others = frame.index != code
    frame.loc[others, "geometry"] = frame.loc[others, "geometry"].difference(moved)
    target = before[code].union(moved)
    cut_off = []
    for giver in frame.index[others]:
        now = frame.loc[giver, "geometry"]
        if before[giver].equals(now) or not hasattr(now, "geoms"):
            continue
        old_parts = list(getattr(before[giver], "geoms", [before[giver]]))
        parts = sorted(now.geoms, key=lambda p: p.area)
        kept = [parts[-1]]
        for part in parts[:-1]:
            existed = any(abs(part.area - q.area) <= 1e-9 * q.area and part.intersects(q) for q in old_parts)
            neighbours = [c for c, g in zip(frame.index, frame.geometry)
                          if c not in (giver, code) and part.distance(g) <= PIECE_TOUCH_DEG]
            if not existed and not neighbours and part.distance(target) <= PIECE_TOUCH_DEG:
                cut_off.append(part)
            else:
                kept.append(part)
        if len(kept) < len(parts):
            frame.loc[giver, "geometry"] = union_all(kept)
    frame.loc[code, "geometry"] = union_all([target, *cut_off]) if cut_off else target
    return frame


def cut_units(frame: gpd.GeoDataFrame, units: dict[str, tuple[str, str, str, tuple[str, ...], BaseGeometry]],
              *, local_type: str, label: str = "the cut units") -> gpd.GeoDataFrame:
    """``frame`` with each unit of ``units`` (code -> (name_en, name_local, item, givers, clip)) added, cut
    out of its givers by ``clip``, the givers' strips along the cut going with it, each new row typed
    ``local_type``. ``frame`` is indexed by code; ``label`` names the caller's table in the messages."""
    frame = frame.copy()
    before_cut = {c: g for c, g in zip(frame.index, frame.geometry)}
    for code, (name_en, name_local, qid, givers, clip) in units.items():
        if code in frame.index:
            raise LookupError(f"{label}: {code} is already drawn by the dataset - "
                              "the table is stale")
        missing = [g for g in givers if g not in frame.index]
        if missing:
            raise LookupError(f"{label}: {code}'s givers {missing} are not drawn")
        piece = union_all([frame.loc[g, "geometry"].intersection(clip) for g in givers])
        if piece.is_empty or piece.area <= 0:
            raise LookupError(f"{label}: {code} adds no ground - the clip misses its givers")
        for giver in givers:
            rest = frame.loc[giver, "geometry"].difference(piece)
            opened = rest.buffer(-OVERTURE_UNIT_STRIP_DEG).buffer(OVERTURE_UNIT_STRIP_DEG)
            strip = rest.difference(opened).intersection(piece.buffer(OVERTURE_UNIT_STRIP_REACH_DEG))
            frame.loc[giver, "geometry"] = _polygonal(make_valid(rest.difference(strip)))
            piece = union_all([piece, strip])
        row = {column: "" for column in frame.columns if column != "geometry"}
        row.update({"code": code, "name_en": name_en, "name_local": name_local, "local_type": local_type,
                    "wikidata": qid})
        added = gpd.GeoDataFrame([row], geometry=[_polygonal(make_valid(piece))], crs=frame.crs)
        frame = pd.concat([frame, added.set_index(pd.Index([code]))])
    # A fragment the cuts left - a part of a unit that did not exist before, and is not its largest - is an
    # enclave of nobody's making: it goes to the unit it shares the longest edge with.
    touched = {g for entry in units.values() for g in entry[3]} | set(units)
    for code in sorted(touched):
        geometry = frame.loc[code, "geometry"]
        parts = sorted(getattr(geometry, "geoms", [geometry]), key=lambda p: p.area)
        if len(parts) < 2:
            continue
        old = [] if code in units else list(getattr(before_cut[code], "geoms", [before_cut[code]]))
        kept = [parts[-1]]
        for part in parts[:-1]:
            if any(abs(part.area - q.area) <= 1e-9 * q.area and part.intersects(q) for q in old):
                kept.append(part)
                continue
            edges = {other: part.boundary.intersection(g.buffer(PIECE_TOUCH_DEG)).length
                     for other, g in zip(frame.index, frame.geometry) if other != code}
            best = max(edges, key=edges.get) if edges else None
            if best is None or edges[best] <= 0:
                kept.append(part)
                continue
            frame.loc[best, "geometry"] = _polygonal(make_valid(union_all([frame.loc[best, "geometry"], part])))
        if len(kept) < len(parts):
            frame.loc[code, "geometry"] = union_all(kept)
    return frame.sort_index()


def move_gadm_ground(adm1: gpd.GeoDataFrame, moves: dict[str, tuple[str, BaseGeometry]],
                     guards: dict[str, tuple[tuple[float, float], ...]], *,
                     label: str = "the moved ground") -> gpd.GeoDataFrame:
    """``adm1`` (indexed by GID_1) with, for each receiver -> (giver, clip), the giver's ground inside the
    clip moved to the receiver. ``guards`` gives each receiver points independent of GADM that the move takes:
    each must lie in the giver before it (else GADM has been fixed) and in the receiver after it."""
    adm1 = adm1.copy()
    for receiver, (giver, clip) in moves.items():
        missing = [c for c in (receiver, giver) if c not in adm1.index]
        if missing:
            raise LookupError(f"{label} names {missing}, which the GADM file lacks")
        points = guards.get(receiver, ())
        held = [(lon, lat) for lon, lat in points if _part_at(adm1.loc[giver, "geometry"], "near", lon, lat) is None]
        if points and len(held) == len(points):
            raise LookupError(f"{label}: no guard point of {receiver} lies in "
                              f"{giver} any more, so GADM has been fixed - remove the entry")
        moved = adm1.loc[giver, "geometry"].intersection(clip)
        if moved.is_empty or moved.area <= 0:
            raise LookupError(f"{label}: the clip adds no ground of {giver} to {receiver}")
        rest = adm1.loc[giver, "geometry"].difference(moved)
        opened = rest.buffer(-OVERTURE_UNIT_STRIP_DEG).buffer(OVERTURE_UNIT_STRIP_DEG)
        strip = rest.difference(opened).intersection(moved.buffer(OVERTURE_UNIT_STRIP_REACH_DEG))
        adm1.loc[giver, "geometry"] = _polygonal(make_valid(rest.difference(strip)))
        adm1.loc[receiver, "geometry"] = _polygonal(make_valid(union_all([adm1.loc[receiver, "geometry"], moved, strip])))
        lost = [(lon, lat) for lon, lat in guards.get(receiver, ())
                if _part_at(adm1.loc[receiver, "geometry"], "near", lon, lat) is None]
        if lost:
            raise LookupError(f"{label}: {lost} not in {receiver} after the move (the data moved "
                              "under the entry)")
    return adm1


def add_gadm_ground(adm1: gpd.GeoDataFrame, additions: dict[str, BaseGeometry], outline: BaseGeometry,
                    iso3: str, guards: dict[str, tuple[tuple[float, float], ...]], *,
                    label: str = "the added ground") -> gpd.GeoDataFrame:
    """``adm1`` (indexed by GID_1) with, for each receiver -> source polygon, the part of the polygon inside the
    country's ``outline`` and in no GADM unit added to the receiver. **Raises LookupError** where a receiver's
    guard point (``guards``) already lies in a GADM unit (fixed: remove the entry) or outside the added ground."""
    from shapely.geometry import Point, Polygon

    adm1 = adm1.copy()
    for receiver, source in additions.items():
        if receiver not in adm1.index:
            raise LookupError(f"{label} names {receiver}, which {iso3}'s GADM file lacks")
        units = make_valid(union_all([make_valid(g) for g in adm1.geometry if g is not None]))
        ground = _polygonal(make_valid(make_valid(source).intersection(make_valid(outline)).difference(units)))
        problems = []
        for lon, lat in guards[receiver]:
            point = Point(lon, lat)
            if units.covers(point):
                problems.append(f"{lon:g} {lat:g} already lies in a GADM unit of {iso3} (GADM has drawn it: remove the entry)")
            elif ground is None or not ground.covers(point):
                problems.append(f"{lon:g} {lat:g} is not in the ground added to {receiver}")
        if problems:
            raise LookupError(f"{label}: " + "; ".join(problems))
        # The two lines never meet exactly: the country's uncovered land lying wholly within the reach of the polygon
        # goes with it, and a hole the receiver then encloses within that reach and no other unit holds is filled:
        # slivers along the old line would otherwise draw as stray lines inside the receiver.
        reach = make_valid(source).buffer(GADM_GROUND_ADDED_REACH_DEG)
        rest = make_valid(make_valid(outline).difference(units).difference(ground))
        ground = union_all([ground] + [q for q in _parts_of(rest) if q.within(reach)])
        whole = make_valid(union_all([adm1.loc[receiver, "geometry"], ground]))
        others = make_valid(union_all([make_valid(g) for code, g in adm1.geometry.items() if code != receiver]))
        holes = [h for h in (Polygon(r) for q in _parts_of(whole) for r in q.interiors)
                 if h.within(reach) and h.intersection(others).area <= 1e-12]
        adm1.loc[receiver, "geometry"] = _polygonal(make_valid(union_all([whole, *holes])))
    return adm1


def carved_levels(iso3: str, carved: dict) -> set[int]:
    """The GADM levels ``carved`` (`carve_gadm`'s table) names for ``iso3``'s carved units."""
    return {gadm_gid_level(g) for entry in carved.values() if entry[0] == iso3 for g in entry[3]}


def carve_gadm(adm1: gpd.GeoDataFrame, adm2: gpd.GeoDataFrame, iso3: str,
               adm3: gpd.GeoDataFrame | None = None, *, carved: dict,
               label: str = "the carved units") -> gpd.GeoDataFrame:
    """``adm1`` (indexed by GID_1) with every unit ``carved`` names for ``iso3`` added and removed from its parent:
    ``carved`` is code -> (country, English name, English type, the GADM units by GID).

    A unit is made of second-level GIDs (looked up in ``adm2``, indexed by GID_2) and third-level ones (in
    ``adm3``, indexed by GID_3). The unit's row copies its parent's columns, with its own code, name and
    type; its native name is left empty. A GID the file does not hold, a
    third-level GID with no ``adm3``, a GID of another level, or one filed under another first-level unit
    than the rest, refuses the country."""
    carved = {code: entry for code, entry in carved.items() if entry[0] == iso3}
    if not carved:
        return adm1
    adm1 = adm1.copy()
    frames = {2: adm2, 3: adm3}
    for code, (_, name, engtype, gids) in carved.items():
        wrong = [g for g in gids if gadm_gid_level(g) not in frames]
        if wrong:
            raise LookupError(f"{label}: {code} names {wrong}, not a second- or third-level GADM unit")
        missing = [g for g in gids if frames[gadm_gid_level(g)] is None or g not in frames[gadm_gid_level(g)].index]
        if missing:
            raise LookupError(f"{label}: {code} names {missing}, which GADM's {iso3} file lacks")
        rows = [frames[gadm_gid_level(g)].loc[g] for g in gids]
        parents = sorted({str(r["GID_1"]) for r in rows})
        if len(parents) != 1 or parents[0] not in adm1.index:
            raise LookupError(f"{label}: {code}'s units lie under {parents}, not one unit of {iso3}")
        piece = _polygonal(make_valid(union_all([r.geometry for r in rows])))
        parent = parents[0]
        adm1.loc[parent, "geometry"] = _polygonal(make_valid(adm1.loc[parent, "geometry"].difference(piece)))
        row = adm1.loc[[parent]].copy()
        row.index = pd.Index([code])
        row["GID_1"] = code
        for column, value in (("NAME_1", name), ("VARNAME_1", ""), ("NL_NAME_1", ""), ("ENGTYPE_1", engtype),
                              ("TYPE_1", ""), ("HASC_1", ""), ("CC_1", ""), ("ISO_1", "")):
            if column in row.columns:
                row[column] = value
        row = row.set_geometry([piece], crs=adm1.crs)
        adm1 = pd.concat([adm1, row])
    return adm1


def swap_gb_geometry(gdf: gpd.GeoDataFrame, iso3: str, entries: dict[str, tuple[str, float, float]] | None, *,
                     label: str = "the swapped polygons") -> gpd.GeoDataFrame:
    """``gdf`` (geoBoundaries' first level of ``iso3``, indexed by code) with the polygons ``entries`` names
    moved back to their own rows; ``gdf`` itself where it names none. ``entries`` is code -> (the code whose row
    holds this code's polygon, a point this code's own ground covers: lon, lat), each answered by its partner.

    **Raises LookupError** where the file no longer holds the swap: every listed row's polygon covering
    its own point (geoBoundaries fixed it - remove the entry), or a row whose polygon covers neither
    its own point nor its partner's (the data moved under the entry)."""
    if not entries:
        return gdf
    from shapely.geometry import Point

    column = gdf.geometry.name
    problems, fixed = [], []
    for code, (other, lon, lat) in sorted(entries.items()):
        if code not in gdf.index or other not in gdf.index:
            problems.append(f"{code} or {other} is not in geoBoundaries' {iso3} file")
            continue
        if entries.get(other, (None,))[0] != code:
            problems.append(f"{code} -> {other} is not answered by {other} -> {code}")
            continue
        point = Point(lon, lat)
        own, partner = gdf.at[code, column], gdf.at[other, column]
        if own is not None and own.covers(point):
            fixed.append(code)
        elif partner is None or not partner.covers(point):
            problems.append(f"neither {code}'s nor {other}'s polygon covers {code}'s point {lon:g} {lat:g}")
    if fixed and len(fixed) == len(entries) and not problems:
        raise LookupError(
            f"geoBoundaries' {iso3} file no longer swaps {', '.join(fixed)}: each row's polygon covers its "
            f"own point, so the dataset has been fixed - remove {iso3} from {label}")
    if fixed:
        problems.append(f"{', '.join(fixed)} already cover their own points while their partners do not")
    if problems:
        raise LookupError(f"geoBoundaries' {iso3} file no longer matches {label}: "
                          + "; ".join(problems))
    # The rows trade places and the polygons stay where they are: every polygon keeps its position
    # in the frame, so the siblings are painted in the same order as before and a card that draws
    # the pair as siblings is drawn byte for byte as it was. Only the two codes' own cards move.
    position = {code: gdf.index.get_loc(code) for code in entries}
    order = list(range(len(gdf)))
    for code, (other, _lon, _lat) in entries.items():
        order[position[other]] = position[code]
    moved = gdf.iloc[order].copy()
    moved[column] = gdf[column].values
    return moved.set_geometry(column)


def repair_gb_codes(raw: pd.Series, iso3: str, level: int, repairs: dict[str, str] | None, *,
                    label: str = "the code repairs") -> pd.Series:
    """``raw`` (one geoBoundaries file's `shapeISO`, stripped and upper-cased) with the defective values
    ``repairs`` names rewritten (the value as the file writes it -> the register's code); ``raw`` itself where it
    names none.

    **Raises LookupError** where a listed value is not in the file: geoBoundaries fixed it, or the data moved under
    the entry - either way the entry is removed, never left to rewrite nothing."""
    if not repairs:
        return raw
    present = set(raw.tolist())
    gone = sorted(value for value in repairs if value not in present)
    if gone:
        raise LookupError(
            f"geoBoundaries' {iso3} ADM{level} file no longer writes {', '.join(gone)}: the dataset has been "
            f"fixed, or moved under the entry - remove them from {label}[({iso3!r}, {level})]")
    return raw.map(lambda value: repairs.get(value, value))


def _refile_ground(gdf: gpd.GeoDataFrame, iso3: str, moves, dataset: str, label: str) -> gpd.GeoDataFrame:
    """``gdf`` (one dataset's first level of ``iso3``, indexed by code) with each move of ``moves`` made: ``(giver,
    receiver, kind, lon, lat)``, the giver's ground the point names (``"row"`` its whole row, ``"part"`` the part
    covering the point, ``"near"`` the part nearest it within `GADM_MISFILED_NEAR_M`) moved to the receiver;
    ``gdf`` itself where there are none. ``dataset`` names the file, ``label`` the caller's table.

    **Raises LookupError** where the file no longer holds the defect: every point already in its receiver and in
    no giver (the dataset has been fixed - remove the entry), or a point its giver does not cover (the data
    moved under the entry)."""
    if not moves:
        return gdf
    from shapely.geometry import Point

    column = gdf.geometry.name
    missing = sorted({gid for giver, receiver, *_ in moves for gid in (giver, receiver) if gid not in gdf.index})
    if missing:
        raise LookupError(f"{dataset} {iso3} file has no {', '.join(missing)}, which "
                          f"{label} names")
    fixed = [(giver, receiver) for giver, receiver, kind, lon, lat in moves
             if _part_at(gdf.at[receiver, column], kind, lon, lat) is not None
             and _part_at(gdf.at[giver, column], kind, lon, lat) is None]
    if len(fixed) == len(moves):
        raise LookupError(
            f"{dataset} {iso3} file no longer misfiles {', '.join(f'{g} -> {r}' for g, r in fixed)}: each "
            f"point is already in its own unit, so the dataset has been fixed - remove {iso3} from "
            f"{label}")
    gdf = gdf.copy()
    problems = []
    for giver, receiver, kind, lon, lat in moves:
        point = Point(lon, lat)
        given = gdf.at[giver, column]
        if kind not in ("row", "part", "near"):
            raise ValueError(f"{label}: unknown kind {kind!r} for {giver}")
        if kind != "near" and (given is None or given.is_empty or not given.covers(point)):
            problems.append(f"{giver} does not cover the point {lon:g} {lat:g} it is said to misfile")
            continue
        if kind == "row":
            ground = given
        else:
            ground = _part_at(given, kind, lon, lat)
            if ground is None:      # "part": the point on a seam between two parts; "near": no part within reach
                problems.append(f"no single part of {giver} {'covers' if kind == 'part' else 'lies near'} "
                                f"{lon:g} {lat:g}")
                continue
        rest = given.difference(ground)
        gdf.at[giver, column] = rest if not rest.is_empty else None
        own = gdf.at[receiver, column]
        gdf.at[receiver, column] = make_valid(own.union(ground)) if own is not None and not own.is_empty else ground
    empty = [gid for gid in gdf.index if gdf.at[gid, column] is None or gdf.at[gid, column].is_empty]
    if empty:
        problems.append(f"{', '.join(empty)} would be left with no ground")
    if problems:
        raise LookupError(f"{dataset} {iso3} file no longer matches {label}: "
                          + "; ".join(problems))
    return gdf


def _refile_parts(gdf: gpd.GeoDataFrame, iso3: str, moves, label: str) -> gpd.GeoDataFrame:
    """``gdf`` with every box move of ``moves`` made: ``(giver, receiver, (west, south, east, north), moved points,
    kept points)``, every part of the giver whose representative point lies in the box moved to the receiver,
    each moved point in a moved part and each kept point in a kept one. **Raises LookupError** where no part lies
    in a box (the dataset has been fixed) or a guard fails (the data moved under the entry)."""
    if not moves:
        return gdf
    from shapely.geometry import box

    column = gdf.geometry.name
    gdf = gdf.copy()
    problems = []
    for giver, receiver, bbox, moved_points, kept_points in moves:
        missing = [gid for gid in (giver, receiver) if gid not in gdf.index]
        if missing:
            raise LookupError(f"GADM's {iso3} file has no {', '.join(missing)}, which {label} names")
        within = box(*bbox)
        given = gdf.at[giver, column]
        parts = list(getattr(given, "geoms", [given])) if given is not None and not given.is_empty else []
        moved = [p for p in parts if within.contains(p.representative_point())]
        kept = [p for p in parts if not within.contains(p.representative_point())]
        if not moved:
            problems.append(f"no part of {giver} lies in {bbox}, so GADM has been fixed - remove the entry")
            continue
        moved_union = union_all(moved)
        kept_union = union_all(kept) if kept else None
        for lon, lat in moved_points:
            if _part_at(moved_union, "near", lon, lat) is None:
                problems.append(f"{lon:g} {lat:g} is in no part of {giver} the box moves")
        for lon, lat in kept_points:
            if _part_at(kept_union, "near", lon, lat) is None:
                problems.append(f"{lon:g} {lat:g} is in no part of {giver} the box keeps")
        if not kept:
            problems.append(f"the box would leave {giver} with no ground")
            continue
        gdf.at[giver, column] = make_valid(kept_union)
        own = gdf.at[receiver, column]
        gdf.at[receiver, column] = make_valid(union_all([own, moved_union])) if own is not None else moved_union
    if problems:
        raise LookupError(f"GADM's {iso3} file no longer matches {label}: " + "; ".join(problems))
    return gdf


def _drop_ground(gdf: gpd.GeoDataFrame, iso3: str, drops: dict, label: str) -> gpd.GeoDataFrame:
    """``gdf`` with every entry of ``drops`` applied: ``GID -> ((lon, lat) the unit's own point, reach in metres,
    (dropped points, ...))``, the unit keeping only its parts within the reach of its point. **Raises LookupError**
    where nothing lies beyond the reach (the dataset has been fixed) or a dropped point is in no dropped part."""
    if not drops:
        return gdf
    column = gdf.geometry.name
    gdf = gdf.copy()
    problems = []
    for gid, ((lon, lat), reach_m, dropped_points) in sorted(drops.items()):
        if gid not in gdf.index:
            raise LookupError(f"GADM's {iso3} file has no {gid}, which {label} names")
        geometry = gdf.at[gid, column]
        parts = list(getattr(geometry, "geoms", [geometry]))
        keep = [p for p in parts if _metres_to(p, lon, lat) <= reach_m]
        drop = [p for p in parts if _metres_to(p, lon, lat) > reach_m]
        if not drop:
            problems.append(f"{gid} has no part beyond {reach_m:g} m of {lon:g} {lat:g}, so GADM has been fixed - "
                            "remove the entry")
            continue
        if not keep:
            problems.append(f"{gid} has no part within {reach_m:g} m of {lon:g} {lat:g}")
            continue
        dropped = union_all(drop)
        for plon, plat in dropped_points:
            if _part_at(dropped, "near", plon, plat) is None:
                problems.append(f"{plon:g} {plat:g} is in no part of {gid} the entry drops")
        gdf.at[gid, column] = make_valid(union_all(keep))
    if problems:
        raise LookupError(f"GADM's {iso3} file no longer matches {label}: " + "; ".join(problems))
    return gdf


def add_gb_islands(gdf: gpd.GeoDataFrame, iso3: str, entries: dict[str, tuple[tuple[float, float], ...]] | None,
                   read_rows, *, label: str = "the added islands") -> gpd.GeoDataFrame:
    """``gdf`` (geoBoundaries' first level of ``iso3``, indexed by code) with the islands ``entries`` names added
    from another dataset's region of the same code: ``entries`` is code -> (points, ...), each point an island the
    unit gains; ``read_rows(code)`` gives that region's land as stored WKB (`read_ground_clip_rows`). Each unit takes
    every part of its region at most `GB_ISLANDS_MAX_SHARED` inside geoBoundaries' units, less those units: the
    islands, never the coast's mismatch. ``gdf`` itself where ``entries`` is empty. **Raises** where the region
    cannot be read (no fallback), every point already lies in a geoBoundaries unit (fixed - remove the entry), or a
    point is not in its unit's added ground (the data moved under the entry)."""
    if not entries:
        return gdf
    from shapely import union_all, wkb
    from shapely.geometry import Point
    from shapely.prepared import prep

    column = gdf.geometry.name
    missing = sorted(code for code in entries if code not in gdf.index)
    if missing:
        raise LookupError(f"geoBoundaries' {iso3} file has no {', '.join(missing)}, which "
                          f"{label} names")
    drawn = make_valid(union_all([g for g in gdf.geometry if g is not None]))
    inside = prep(drawn)
    points = [(code, Point(lon, lat)) for code, pts in entries.items() for lon, lat in pts]
    if all(inside.covers(point) for _code, point in points):
        raise LookupError(f"geoBoundaries' {iso3} file now draws every island {label} "
                          f"guards, so the dataset has been fixed - remove {iso3} from the table")
    gdf = gdf.copy()
    problems = []
    for code in sorted(entries):
        region = union_all([wkb.loads(blob) for blob in read_rows(code)])
        added = []
        for part in getattr(region, "geoms", [region]):
            if not inside.intersects(part):
                added.append(part)
            elif part.intersection(drawn).area <= GB_ISLANDS_MAX_SHARED * part.area:
                rest = part.difference(drawn)
                if not rest.is_empty:
                    added.append(rest)
        islands = make_valid(union_all(added)) if added else None
        for lon, lat in entries[code]:
            point = Point(lon, lat)
            if inside.covers(point):
                problems.append(f"geoBoundaries' units already cover {code}'s point {lon:g} {lat:g}")
            elif islands is None or not islands.covers(point):
                problems.append(f"Overture's {code} adds no island covering {lon:g} {lat:g}")
        if islands is not None:
            gdf.at[code, column] = make_valid(gdf.at[code, column].union(islands))
    if problems:
        raise LookupError(f"geoBoundaries' {iso3} file no longer matches {label}: "
                          + "; ".join(problems))
    return gdf


def overture_land_cut(areas: dict[str, list[BaseGeometry]], land: list[BaseGeometry], *,
                      label: str = "the land cut") -> dict[str, BaseGeometry]:
    """``code -> its region's area (every row, land and maritime) cut to ``land``, polygons only``.

    **Raises** LookupError naming every code the cut leaves no land - a card with no ground is a data
    change to look at, not a card to draw empty."""
    land_union = make_valid(union_all([make_valid(g) for g in land if g is not None and not g.is_empty]))
    out, empty = {}, []
    for code in sorted(areas):
        area = make_valid(union_all([make_valid(g) for g in areas[code] if g is not None and not g.is_empty]))
        cut = _polygonal(make_valid(area.intersection(land_union)))
        if cut is None or cut.is_empty:
            empty.append(code)
        else:
            out[code] = cut
    if empty:
        raise LookupError(f"{label}: Overture's base land leaves no ground in "
                          f"{', '.join(empty)}")
    return out


# --- Overture Maps: the local mirror of one pinned release ------------------------------------------------

# A pull's stamp, written once every file of a theme (or of some of its types) is mirrored.
OVERTURE_STAMP = "PULLED"
# Which of Overture's `base` water features are inland water a panel punches out of the land: lakes (with oxbows and
# lagoons), reservoirs, and the generic `water`/`water` polygons OSM's `natural=water` becomes. **Polygons only**:
# streams and rivers are lines. Ponds, basins, pools, canals and ditches are left out - at panel scale they are specks
# or human works, not the shape of a place. Keyed ``subtype -> classes``.
OVERTURE_WATER_KINDS = {
    "lake": ("lagoon", "lake", "oxbow"),
    "reservoir": ("reservoir",),
    "water": ("water",),
}
# The water a deeper panel on Overture's coast punches: the same, and a river's own polygon.
PANEL_ZOOM_WATER_KINDS = {**OVERTURE_WATER_KINDS, "river": ("river",)}
# Overture's coast: `base` land of this subtype in these classes.
OVERTURE_COAST_SUBTYPE = "land"
OVERTURE_COAST_CLASSES = ("island", "islet", "land")
# A reef: `base` land of this subtype.
REEF_SUBTYPE = "reef"


def overture_prefix(release: str, theme: str = "divisions", kind: str | None = None) -> str:
    """The mirror's (and the bucket's) prefix of a theme of ``release``, or of one type within it."""
    base = f"release/{release}/theme={theme}/"
    return base + f"type={kind}/" if kind else base


def overture_glob(kind: str, overture_dir: Path, release: str, theme: str = "divisions") -> str:
    """The `read_parquet` pattern for one type of ``release`` in the mirror at ``overture_dir``: `division`,
    `division_area` or `division_boundary`, or with ``theme="base"`` one of that theme's types (`water`, `land`)."""
    return (Path(overture_dir) / overture_prefix(release, theme) / f"type={kind}" / "*.parquet").as_posix()


def _overture_water_wanted(kinds: dict | None = None) -> str:
    """The SQL predicate for ``kinds`` (`OVERTURE_WATER_KINDS` by default), from constants only."""
    parts = []
    for subtype, classes in sorted((OVERTURE_WATER_KINDS if kinds is None else kinds).items()):
        listed = ", ".join(f"'{c}'" for c in sorted(classes))
        parts.append(f"(subtype = '{subtype}' AND class IN ({listed}))")
    return " OR ".join(parts)


def overture_base_dir(overture_dir: Path, kind: str, release: str) -> Path:
    """Where one type of Overture's `base` theme (`water`, `land`) of ``release`` is mirrored."""
    return Path(overture_dir) / overture_prefix(release, "base", kind)


def check_overture_base(overture_dir: Path, kind: str, release: str, how: str | None = None) -> Path:
    """The mirrored ``kind`` type of ``release``'s `base` theme, or a loud error saying how to get it (``how``, else
    a plain sentence).

    **Never a silent fallback to Natural Earth.** A listed card drawn with the lakes it was
    listed for getting wrong would be cached as fresh under a key that says Overture drew it.
    So an absent mirror, a file still downloading (`.part`) and a pull that never wrote its
    stamp are all refused.
    """
    where = overture_base_dir(overture_dir, kind, release)
    if how is None:
        how = f"mirror the `base` theme's `{kind}` type of release {release}"
    if not list(where.glob("*.parquet")):
        raise FileNotFoundError(f"no Overture {kind} mirror at {where}; {how}")
    if list(where.glob("*.part")):
        raise RuntimeError(f"the Overture {kind} mirror at {where} is still downloading; {how}")
    release_dir = Path(overture_dir) / f"release/{release}"
    stamps = [p for p in release_dir.glob(f"{OVERTURE_STAMP}-base-*") if kind in p.name.split("-")]
    if not stamps:
        raise RuntimeError(f"the Overture {kind} mirror at {where} has no pull stamp, so it may be "
                           f"incomplete; {how}")
    return where


def read_overture_land(wanted: dict[str, tuple[str, float, float]], overture_dir: Path,
                       release: str) -> dict[str, tuple[str, str, BaseGeometry]]:
    """``code -> (name, class, geometry)`` for each ``code -> (id, lon, lat)`` in ``wanted``: the
    `base` land row with that **id** whose bbox holds the point, from ``release``'s local mirror.

    The point only prunes the read - the files' row-group statistics on `bbox` skip the rest of
    the world, as :func:`read_overture_water` does - and the id selects; never a name. A code with
    no such row, or with more than one, is left out, for the caller to refuse. Refuses an absent or
    half-pulled mirror (:func:`check_overture_base`).
    """
    import duckdb
    from shapely import wkb

    where = check_overture_base(overture_dir, "land", release)
    out: dict[str, tuple[str, str, BaseGeometry]] = {}
    con = duckdb.connect()
    try:
        # WKB as stored, not through the spatial extension, which would be a runtime download.
        con.execute("SET enable_geoparquet_conversion = false")
        for code, (row_id, lon, lat) in sorted(wanted.items()):
            rows = con.execute(f"""
                SELECT names.primary, class, geometry
                FROM read_parquet('{(where / "*.parquet").as_posix()}')
                WHERE bbox.xmin <= ? AND bbox.xmax >= ? AND bbox.ymin <= ? AND bbox.ymax >= ?
                  AND id = ?""", [float(lon), float(lon), float(lat), float(lat), row_id]).fetchall()
            if len(rows) == 1:
                name, klass, blob = rows[0]
                out[code] = (str(name or ""), str(klass or ""), wkb.loads(bytes(blob)))
    finally:
        con.close()
    return out


def read_ground_clip_rows(region: str, overture_dir: Path, release: str,
                          label: str = "a ground clip") -> list[bytes]:
    """The stored WKB of an Overture region's land area (subtype `region`, `is_land`) in ``release``'s mirror, by
    its region code: one read for a repair's drawing and for a cache key holding its polygons. ``label`` names what
    asked, in the messages. **Raises** where the mirror or the region is absent."""
    import duckdb

    overture_dir = Path(overture_dir)
    area = overture_glob("division_area", overture_dir, release)
    if not list((overture_dir / overture_prefix(release)).glob("type=division_area/*.parquet")):
        raise FileNotFoundError(f"no Overture mirror at {overture_dir}; {label} needs {region}")
    con = duckdb.connect()
    try:
        con.execute("SET enable_geoparquet_conversion = false")
        rows = con.execute(f"""SELECT geometry FROM read_parquet('{area}')
                                WHERE region = ? AND subtype = 'region' AND is_land""", [region]).fetchall()
    finally:
        con.close()
    if not rows:
        raise LookupError(f"{label}: Overture {release} has no region {region}")
    return [bytes(r[0]) for r in rows]


def cut_unheld(geometry, point: tuple[float, float], reach_m: float, max_km2: float, code: str = "", *,
               release: str = "", label: str = "the unheld ground"):
    """``geometry`` (lon/lat) less every polygon part within ``reach_m`` of ``point`` and under ``max_km2``: ground
    nobody holds, cut out of the region that draws it. **Raises** where no part cut covers the point - the ground
    moved or is gone."""
    from shapely import get_parts, union_all
    from shapely.geometry import Point

    lon, lat = point
    local = f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m"
    parts = list(get_parts(make_valid(geometry)))
    metric = gpd.GeoSeries(parts, crs="EPSG:4326").to_crs(local)
    here = Point(0.0, 0.0)
    cut = [i for i, m in enumerate(metric)
           if m.geom_type in ("Polygon", "MultiPolygon") and m.distance(here) <= reach_m and m.area <= max_km2 * 1e6]
    if not any(parts[i].covers(Point(lon, lat)) for i in cut):
        raise LookupError(f"{label}: no part of {code} under {max_km2} km2 covers {point} "
                          f"in Overture {release} - remove or re-measure the entry")
    kept = [p for i, p in enumerate(parts) if i not in set(cut)]
    return make_valid(union_all(kept))


def read_overture_parts(entries: dict[str, tuple[str, tuple[tuple[float, float], ...]]], overture_dir: Path,
                        release: str, *, label: str = "the disputed parts") -> dict[str, BaseGeometry]:
    """``key -> polygon`` for each ``key -> (region code, guard points)`` of ``entries``: the one part of the
    region's land area (subtype `region`, `is_land`) in ``release`` that covers every guard point. **Raises LookupError** where the
    region is absent, no part or more than one covers the points, or the part is the region's largest - the
    data moved under the entry. Joined on the region's code; the points select; never a name."""
    import duckdb
    from shapely import get_parts, wkb
    from shapely.geometry import Point

    area = overture_glob("division_area", overture_dir, release)
    out: dict[str, BaseGeometry] = {}
    problems: list[str] = []
    con = duckdb.connect()
    try:
        con.execute("SET enable_geoparquet_conversion = false")
        for key in sorted(entries):
            region, points = entries[key]
            rows = con.execute(f"""SELECT geometry FROM read_parquet('{area}')
                WHERE region = ? AND subtype = 'region' AND is_land""", [region]).fetchall()
            parts = [make_valid(p) for r in rows for p in get_parts(wkb.loads(bytes(r[0])))]
            hit = [p for p in parts if all(p.covers(Point(*xy)) for xy in points)]
            if len(hit) != 1:
                problems.append(f"{key}: {len(hit)} parts of {region} cover {points}")
            elif hit[0].area >= max(p.area for p in parts):
                problems.append(f"{key}: the part of {region} covering {points} is its largest, not a detached part")
            else:
                out[key] = hit[0]
    finally:
        con.close()
    if problems:
        raise LookupError(f"Overture {release} no longer matches {label}: "
                          + "; ".join(problems))
    return out


def read_overture_unassigned(alpha2: str, entries, overture_dir: Path, release: str, *,
                             label: str = "the unassigned ground") -> dict[str, BaseGeometry]:
    """``region code -> polygon`` for each ``code -> (guard point, (west, south, east, north))`` of ``entries``, one
    country's: the one polygon of the country's land rows (subtype `country`, `is_land`) less every one of its
    regions' land rows that covers the entry's guard point, in ``release``. **Raises LookupError** where the country has no land row, no piece or
    more than one covers the point, or the piece is not inside the entry's box - the data moved under the entry.
    Joined on the country's and the regions' codes; the point selects; never a name."""
    import duckdb
    from shapely import get_parts, union_all, wkb
    from shapely.geometry import Point, box

    area = overture_glob("division_area", overture_dir, release)
    con = duckdb.connect()
    try:
        con.execute("SET enable_geoparquet_conversion = false")
        rows = con.execute(f"""SELECT subtype, geometry FROM read_parquet('{area}')
            WHERE country = ? AND subtype IN ('country', 'region') AND is_land""", [alpha2]).fetchall()
    finally:
        con.close()
    country = [make_valid(wkb.loads(bytes(blob))) for subtype, blob in rows if subtype == "country"]
    regions = [make_valid(wkb.loads(bytes(blob))) for subtype, blob in rows if subtype == "region"]
    if not country:
        raise LookupError(f"{label}: Overture {release} has no land row "
                          f"for the country {alpha2}")
    left = make_valid(union_all(country).difference(union_all(regions)))
    parts = [p for p in get_parts(left) if not p.is_empty]
    out: dict[str, BaseGeometry] = {}
    problems: list[str] = []
    for code, (point, bounds) in sorted(dict(entries).items()):
        hit = [p for p in parts if p.covers(Point(*point))]
        if len(hit) != 1:
            problems.append(f"{code}: {len(hit)} pieces of {alpha2}'s land in no region cover {point}")
        elif not box(*bounds).covers(hit[0]):
            problems.append(f"{code}: the piece covering {point} leaves its box {bounds} "
                            f"(bounds {tuple(round(v, 3) for v in hit[0].bounds)})")
        else:
            out[code] = hit[0]
    if problems:
        raise LookupError(f"Overture {release} no longer matches {label}: "
                          + "; ".join(problems))
    return out


def _base_selection(which: str, kinds: dict | None = None) -> tuple[str, str, list, str]:
    """``(type, predicate, parameters, columns)`` of one `base` reader below: the coast, the reefs, the water a
    panel draws (``water``, `OVERTURE_WATER_KINDS`) or ``kinds``, and the water a deeper panel on Overture's coast
    punches (``zoom_water``, `PANEL_ZOOM_WATER_KINDS`). **One place**, so the drawing (`read_overture_*`) and a
    cache key (`overture_base_digest`) select the same rows."""
    if which == "reefs":
        return "land", "subtype = ?", [REEF_SUBTYPE], "id, geometry"
    if which == "coast":
        classes = ", ".join(f"'{c}'" for c in sorted(OVERTURE_COAST_CLASSES))
        return "land", f"subtype = ? AND class IN ({classes})", [OVERTURE_COAST_SUBTYPE], "id, geometry"
    if which in ("water", "zoom_water"):
        wanted = kinds if kinds is not None else (PANEL_ZOOM_WATER_KINDS if which == "zoom_water" else None)
        return "water", _overture_water_wanted(wanted), [], "id, subtype, class, geometry"
    raise ValueError(f"no Overture base selection {which!r}")


def _read_base(which: str, bbox: tuple[float, float, float, float], overture_dir: Path, release: str,
               kinds: dict | None = None, with_bbox: bool = False) -> list[tuple]:
    """The rows :func:`_base_selection` names whose bounding box meets ``bbox`` (lon/lat), in `id` order, from
    ``release``'s local mirror: the files' row-group statistics on `bbox` prune the rest of the world. Refuses an
    absent or half-pulled mirror (:func:`check_overture_base`). ``with_bbox`` puts each row's own `bbox`
    (xmin, xmax, ymin, ymax) after its `id`, for a store of the rows (`read_overture_base_rows`)."""
    kind, predicate, params, columns = _base_selection(which, kinds)
    if with_bbox:
        columns = columns.replace("id, ", "id, bbox.xmin, bbox.xmax, bbox.ymin, bbox.ymax, ", 1)
    where = check_overture_base(overture_dir, kind, release)
    x0, y0, x1, y1 = (float(v) for v in bbox)
    return _base_connection().execute(f"""
        SELECT {columns} FROM read_parquet('{(where / "*.parquet").as_posix()}')
        WHERE bbox.xmin <= ? AND bbox.xmax >= ? AND bbox.ymin <= ? AND bbox.ymax >= ?
          AND ({predicate})
        ORDER BY id""", [x1, x0, y1, y0, *params]).fetchall()


_BASE_CONNECTIONS = threading.local()


def _base_connection():
    """One DuckDB connection per thread for :func:`_read_base`, kept with Parquet's metadata cached: a fresh
    connection re-reads the footers of every water file on every box, about twice the time of a kept one for the
    same rows. The mirror is pinned and never rewritten in place, so a cached footer cannot go stale within a
    process."""
    con = getattr(_BASE_CONNECTIONS, "con", None)
    if con is None:
        import duckdb

        con = duckdb.connect()
        # WKB as stored, not through the spatial extension, which would be a runtime download.
        con.execute("SET enable_geoparquet_conversion = false")
        con.execute("SET parquet_metadata_cache = true")
        _BASE_CONNECTIONS.con = con
    return con


def _areal_row(blob) -> BaseGeometry | None:
    """A `base` row's geometry where a reader keeps it - a non-empty polygon - else None (lines, points)."""
    from shapely import wkb

    geom = wkb.loads(bytes(blob))
    return geom if geom.geom_type in ("Polygon", "MultiPolygon") and not geom.is_empty else None


def overture_base_digest(which: str, bbox: tuple[float, float, float, float], overture_dir: Path,
                         release: str) -> list[list[str]]:
    """``[[id, sha256 of its WKB as stored], ...]`` of every row the reader ``which`` keeps in ``bbox``, in `id`
    order: what a cache key can hold in place of the release, so that a new release moves a map's key only where
    the rows it can read changed. Raises as the readers do."""
    out = []
    for row in _read_base(which, bbox, overture_dir, release):
        if _areal_row(row[-1]) is not None:
            out.append([str(row[0]), hashlib.sha256(bytes(row[-1])).hexdigest()])
    return out


def read_overture_base_rows(which: str, bbox: tuple[float, float, float, float], overture_dir: Path,
                            release: str) -> list[tuple]:
    """``[(id, (xmin, xmax, ymin, ymax), kind, geometry), ...]``: the rows the reader ``which`` (``coast``,
    ``reefs``, ``water``, ``zoom_water``) keeps in ``bbox``, in `id` order, each with its own `bbox` as stored and,
    for water, its ``subtype/class`` (None otherwise): what a store keeps of a detail panel's Overture
    (`store.StoredBase`), which then answers any box inside ``bbox`` exactly as the reader would. Raises as the
    readers do."""
    out = []
    for row in _read_base(which, bbox, overture_dir, release, with_bbox=True):
        geom = _areal_row(row[-1])
        if geom is None:
            continue
        kind = f"{row[5]}/{row[6]}" if which in ("water", "zoom_water") else None
        out.append((str(row[0]), tuple(float(v) for v in row[1:5]), kind, geom))
    return out


def read_overture_reefs(bbox: tuple[float, float, float, float], overture_dir: Path,
                        release: str) -> list[BaseGeometry]:
    """``release``'s `base` land polygons of subtype `REEF_SUBTYPE` whose bounding box meets ``bbox`` (lon/lat),
    in `id` order: by geometry and subtype, never by name. Refuses an absent or
    half-pulled mirror (:func:`check_overture_base`)."""
    return [g for g in (_areal_row(blob) for _row_id, blob in _read_base("reefs", bbox, overture_dir, release))
            if g is not None]


def read_overture_coast(bbox: tuple[float, float, float, float], overture_dir: Path,
                        release: str) -> list[BaseGeometry]:
    """``release``'s coast in a lon/lat box: `base` land of subtype `OVERTURE_COAST_SUBTYPE` in
    `OVERTURE_COAST_CLASSES` whose bounding box meets ``bbox``, polygons only, in `id` order. By
    geometry, subtype and class, never by name. Refuses an absent or half-pulled mirror
    (:func:`check_overture_base`)."""
    return [g for g in (_areal_row(blob) for _row_id, blob in _read_base("coast", bbox, overture_dir, release))
            if g is not None]


def read_overture_water(bbox: tuple[float, float, float, float], overture_dir: Path, release: str,
                        kinds: dict | None = None) -> gpd.GeoDataFrame:
    """Overture's inland water polygons whose bounding box meets ``bbox`` (lon/lat).

    **Selected by geometry and kind, never by name**: Lake Titicaca is two polygons with
    different names, and a swap by name drew its Lago Menor as land. Read with DuckDB from
    the local mirror, bbox-filtered on the row's own `bbox` column, which the files' row-group
    statistics prune on. Rows come back in `id` order, so what is unioned from them does not
    depend on how DuckDB scheduled the read. Lines and points are dropped.
    """
    ids, kinds_out, geoms = [], [], []
    for row_id, subtype, klass, blob in _read_base("water", bbox, overture_dir, release, kinds):
        geom = _areal_row(blob)
        if geom is None:
            continue
        ids.append(row_id)
        kinds_out.append(f"{subtype}/{klass}")
        geoms.append(geom)
    return gpd.GeoDataFrame({"id": ids, "kind": kinds_out}, geometry=geoms, crs="EPSG:4326")
