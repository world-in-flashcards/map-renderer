"""Geometry -> map picture. Owns every render constant.

The whole point of this module is that a set of maps is *consistent*: same height, same
styling, same projection rule, one region highlighted against neutral context. No caller
passes a colour, a size or a padding - they pass a :class:`RenderSpec` or accept the default.

Output: PNG, 8-bit RGBA, transparent background, height pinned, width floating with the
region's aspect ratio.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

import geopandas as gpd
import pandas as pd
import matplotlib
import numpy as np
import shapely
from matplotlib.patches import Circle
from shapely.geometry import GeometryCollection, MultiPolygon, Point, box
from shapely.geometry.base import BaseGeometry
from shapely import STRtree, make_valid, set_precision, union_all
from shapely import get_parts as shapely_get_parts
from shapely import transform as shapely_transform
from shapely.affinity import translate as shapely_translate
from shapely.errors import GEOSException

matplotlib.use("Agg")  # no GUI, ever; set before anything imports pyplot

# Bump when anything upstream of the pixels changes: the drawing logic, or how the geometry passed in is
# assembled. A caller's cache key holds it, so a bump invalidates every cached map - which a change in
# geometry needs, since the key knows nothing about the datasets themselves.
RENDER_ALGORITHM_VERSION = 26

WGS84 = "EPSG:4326"

# Bump when the off-canvas fallback changes: a subdivision framed on its waters whose country's primary
# frame misses its own land is framed on itself instead. A caller keys only the maps that can take the
# fallback on it, never every map as `RENDER_ALGORITHM_VERSION` does.
OFF_CANVAS_ALGORITHM_VERSION = 1

# A region framed on itself whose significant parts all lie within this many kilometres - the larger
# side of their box, in the map's projection - is framed on all of them, not on its largest 400 km
# cluster: a scattered territory such as the Scattered Islands (1,507 km) keeps every island, while
# Spain with the Canaries (2,063 km), Portugal (2,127 km) and Japan (2,157 km) lie just beyond it and
# keep their clusters.
# Not a `RenderSpec` field: with `FRAME_SPAN_ALGORITHM_VERSION` a caller keys only the maps whose frame
# the rule decides.
FRAME_WHOLE_SPAN_KM = 2000.0
FRAME_SPAN_ALGORITHM_VERSION = 1   # bump when the span rule changes what it frames

# A subdivision is **overseas** - framed on itself, its parent anonymised (`_anonymise`) - where more
# than this many kilometres separate it from its parent's mainland: the parent's primary frame less the
# region's own parts (`mainland_distance_km`). A distance, never a share of the parent, so that an island
# close offshore (Prince Edward Island, 15 km; Pemba, 51 km) is framed with its country however big the
# country, as Corsica (166 km) and Sardinia (186 km) are. A region within it that the parent's frame
# misses is framed on that frame and itself (`choose_frame`).
# Not a `RenderSpec` field: with `OVERSEAS_ALGORITHM_VERSION` a caller keys only the maps whose frame or
# detached flag the rule decides.
OVERSEAS_MIN_KM = 400.0
# **Framing counts grounded land**: the mainland the distance is measured to is the primary frame of the
# parent's *grounded* land - its ground less what floats, such as Antarctica's ice shelves (passed as
# ``ungrounded``) - wherever the two meet (`overseas_frame`). The shelves are drawn as land and the canvas
# is still framed on them; only the distance does not count them, so Peter I Island, 387 km from the
# nearest shelf front and 416 km from the grounded frame, is overseas. A frame no floating ice meets is
# measured on its whole land.
# A part of the parent's frame at least this much inside the region is the region's own, and is no
# mainland to measure from - Sardinia is measured to Tuscany, not to itself. Never the frame's largest
# part, which is the mainland whoever covers it.
OWN_PART_MIN_SHARE = 0.5
OVERSEAS_ALGORITHM_VERSION = 1     # bump when the overseas test or the claimed-ground frame changes

# --- disputed areas and border lines ---------------------------------------------------------------
#
# Fill follows the ground, border lines follow international recognition. The caller decides what is
# drawn where; how it looks is here. **Module constants, not `RenderSpec` fields**: with
# `OVERLAY_ALGORITHM_VERSION` a caller keys only the maps that draw a disputed area or a changed line,
# and a map given no overlays never reaches this code.
OVERLAY_ALGORITHM_VERSION = 5      # bump when how an overlay or a line change is drawn changes; a cache key holds it
# An area too small to show meaningfully is left out: under this many square pixels on the canvas, or
# thinner on average (2 x area / perimeter) than this many pixels.
OVERLAY_MIN_AREA_PX = 150.0
OVERLAY_MIN_WIDTH_PX = 2.5
# The width is measured after a closing by this many pixels, out and back in, so a ragged coast or an
# archipelago's channels does not thin an area that reads whole (the Falklands on Argentina's map: 1.57 px
# wide as drawn, 3.43 closed). The area floor is measured on the area as drawn.
OVERLAY_WIDTH_CLOSING_PX = 1.0
# The hatch styles. Every length in output pixels.
HATCH_SPACING_PX = 8.0
HELD_HATCH = (45.0, 1.5, "#7a2318")        # angle, width, colour: over the card's own fill
# The claimed hatch and outline: the ring's dark red, not the highlight's red, which would read as the
# card's own fill under the hatch. One constant for both.
CLAIMED_COLOUR = "#7a2318"
CLAIMED_HATCH = (45.0, 1.7, CLAIMED_COLOUR)   # over grey: the card's fill is painted out first
CLAIMED_OUTLINE = (CLAIMED_COLOUR, 1.2, None)  # colour, width, dash (None: solid)
NEUTRAL_TINT = ("#ffffff", 0.5)            # colour, alpha: over grey, as for a claim
NEUTRAL_HATCH = (135.0, 1.2, "#6e6e6e")
NEUTRAL_OUTLINE = ("#5a5a5a", 1.2, (3.0, 2.0))
# A part of an overlay that fewer than this many hatch lines cross, each at least a hatch spacing long, is
# drawn as its outline alone, in the hatch colour, this wide (or the hatch's width where that is wider).
OVERLAY_HATCH_MIN_LINES = 3.0
# ... or whose mean width (2 x area / perimeter) is under this many hatch spacings: a frayed coastal scrap.
OVERLAY_HATCH_MIN_WIDTH = 1.0
OVERLAY_BARE_OUTLINE_PX = 1.5
# A held part too narrow for the hatch is hatched at this share of the spacing and of the line width,
# wherever it passes the same test (`_hatchable_parts`) there: a bare outline in the held hatch's colour,
# over the card's own fill and outline, would show nothing (a narrow strip such as the Golan on Israel's
# panel). Only what fails the finer test too is drawn bare.
HELD_FINE_HATCH = (0.5, 0.75)             # spacing share, width share
OVERLAY_ZORDER_MAIN = 30.0               # over the highlight and lake borders, under the ring (40)
OVERLAY_ZORDER_PANEL = 8.0                 # over the panel's region (5) and its lake edges and contours (6)
# A claimant-subdivision card's own ground: drawn as the style it maps to, but never left out for size -
# the floor is for an area on a map, and this is the card's own region, which the ring and the detail
# panel make findable - and never a claim that widens the panel.
OWN_STYLES = {"own-held": "held", "own-claimed": "claimed"}
# What `overlays_on_canvas` keeps of a claimed or neutral area the floor leaves out: its style with this
# suffix, painted out of the card's own land and nothing more, so it never draws as the card's own fill -
# and with `BARE_ONLY`, an area passing the area floor but not the width floor (the southern Kurils on
# Japan's map, 2.24 px wide), painted out and drawn as its bare outline. Neither weights a border line
# (`own_ground`) or widens a panel (`panel_claims` reads the raw overlays).
PAINT_ONLY = "/paint"
BARE_ONLY = "/bare"
# The border lines, on top of every fill. A recognised border no fill edge draws is solid; a line
# where no border is recognised is dashed, and a fill edge that is such a line has its solid stroke
# painted out from under the dashes first.
# Strong enough to read at country scale (a 1 px line vanished there), but not so heavy that short pieces
# on small, far areas read as black blots.
BORDER_LINE_COLOUR = "#262626"
BORDER_LINE_WIDTH_PX = 1.6
BORDER_DASH_PX = (8.0, 4.0)                # on, off
BORDER_ERASE_PX = 1.5                      # half-width of the strip a restyled edge's stroke leaves
BORDER_LINE_MIN_PX = 10.0                  # a piece of line shorter than this on a canvas is not drawn
LINES_ZORDER_MAIN = 35.0
LINES_ZORDER_PANEL = 9.0
# A border line is weighted by where it runs, so dashed lines do not stand out on other nations' maps. A
# piece within `BORDER_OWN_NEAR_PX` of the card's own country - its region, the land of `BORDER_OWN_ROLES`,
# and the ground its overlays draw (what it holds and what it claims) - keeps the strong style above;
# elsewhere it is drawn light, close to a foreign border (`context_edge`, 0.55 px #a8a8a8) and still
# dashed. A strong piece shorter than `BORDER_LINE_MIN_PX` is drawn light with the rest of its line,
# never a scrap of its own.
BORDER_OWN_NEAR_PX = 2.5
BORDER_LIGHT_COLOUR = "#7a7a7a"
BORDER_LIGHT_WIDTH_PX = 0.9
BORDER_LIGHT_DASH_PX = (4.0, 2.5)          # on, off
# **A line drawn above the highlight is drawn in the overlay too.** A map stacked as a shared base and a
# card's overlay would otherwise lose the base's border lines and disputed overlays, drawn above the
# highlight on the whole map, under the overlay's opaque highlight. The overlay draws them again above its
# highlight, decided on the whole canvas as the whole map decides them and clipped to the highlight's
# drawn land grown by `above_highlight_reach_px` - half the strong line, half the highlight's stroke and
# a pixel of antialiasing - each dashed line running on through the cut (`_clip_segments`). The base is
# unchanged. The caller switches it on per card and keys only those overlays on
# `ABOVE_HIGHLIGHT_ALGORITHM_VERSION`, never a base.
ABOVE_HIGHLIGHT_ALGORITHM_VERSION = 1
ABOVE_HIGHLIGHT_AA_PX = 1.0


def above_highlight_reach_px(spec) -> float:
    """How far past the highlight's land the overlay's above-highlight layer reaches, in canvas pixels."""
    return BORDER_LINE_WIDTH_PX / 2.0 + spec.highlight_linewidth * spec.dpi / 72.0 / 2.0 + ABOVE_HIGHLIGHT_AA_PX


def above_highlight_clip(target_polys, metres_per_px: float, spec):
    """The canvas polygon a stacked card's overlay redraws its lines and disputed overlays in: the highlight's drawn
    land grown by `above_highlight_reach_px`; None where the card draws no land on the canvas."""
    parts = [make_valid(g) for g in target_polys if g is not None and not g.is_empty]
    if not parts:
        return None
    return union_all(parts).buffer(above_highlight_reach_px(spec) * metres_per_px)

# --- Antarctica: the ice shelves, the polar orientation and the full-circle box -----------------------
#
# Ice shelves passed in as land are drawn lighter; a polar frame keeps a fixed turn; and a box spanning
# every longitude holds every longitude. **Module constants, not `RenderSpec` fields**: with
# `ICE_SHELF_DRAWING_VERSION` a caller keys only the maps that draw the shelves or a polar frame.
ICE_SHELF_DRAWING_VERSION = 1      # bump when the tint, the polar rule or the full-circle test changes
# The shelves are washed with this colour at this alpha over whatever fill the land under them gets: a
# lighter highlight on a card's own shelf, a lighter grey on Antarctica as context - floating ice reads
# as ice and the continent keeps its familiar shape.
SHELF_TINT = ("#ffffff", 0.45)     # colour, alpha
# **A frame centred within this many degrees of a pole is drawn in the polar aspect**, the pole at the
# projection's origin, with the meridian `POLAR_UP_LON` names pointing up, and is never re-centred
# (`centred_on`, `recentre`). Near a pole the longitude of a centre says almost nothing - Antarctica's
# centroid is 2 degrees from the pole, and a small change to its land can move that centroid tens of
# degrees of longitude, turning the whole map with it. The rule pins the turn instead. 8 degrees:
# Antarctica's frame (-87.9, or -89.0 with its shelves) and its centroid (about -85) lie inside it; the
# most polar of the other frames, Svalbard's at 78.9 N and the Ross Dependency's own land at -78.8, lie
# 3 degrees outside.
POLAR_FRAME_DEG = 8.0
# The meridian a polar frame puts up, per pole: for the south pole, the one a map centred on 86.002392 S
# 11.306427 E puts up, with the Antarctic Peninsula upper left; the polar aspect keeps it vertical. For the
# north pole, where no frame falls today (Svalbard's, the nearest, is at 78.9 N), Greenwich, the usual
# convention, so that a future one has a fixed turn too.
POLAR_UP_LON = {-90.0: 11.306427, 90.0: 0.0}
# A lon/lat box spanning at least this many degrees of longitude holds every longitude (`_bbox_distance_km`):
# 360 less the meridian snap tolerance at each end (`RenderSpec.meridian_snap_deg`, 0.01). Without it such
# a box would never count as holding the map's longitude, so Antarctica's mainland - the one part on Earth
# whose box is the whole circle - would be measured to the antimeridian and dropped from the canvases of
# South Georgia, Bouvet, Heard Island and the other maps far from 180 degrees.
FULL_CIRCLE_DEG = 359.98

# --- outlying parts, the locator, outlying sea zones and reefs ---------------------------------------
#
# On a map framed on its own region (a country, a detached subdivision): **a part the frame would cut is
# brought in where the whole set stays within `FRAME_WHOLE_SPAN_KM`, otherwise left out entirely, never
# cut** - framed with the rest where the frame and the cut parts span no more than the span, else the
# canvas moved the least distance that puts the part wholly off it, the frame kept inside
# (`clear_of_cut_parts`); **the locator is drawn whenever a part is left out** (fewer parts framed than
# the region has), and **wherever the land is too small to read and its parts too far apart for one
# detail panel**. On every map: **a sea zone no card holds is tinted on its sovereign's map where its
# island is on the main map or in the detail panel**, never for the locator alone; **the locator's dot
# marks the region's largest landmass, or each landmass where they are few, wherever the region's
# centroid falls outside the region** (`locator_dots`); and **a region whose land is a bank draws its
# reef in the detail panel** (`REEF_STYLE`). **Module constants, not `RenderSpec` fields**: the caller
# switches the rules on per card and keys only those maps on `OUTLYING_ALGORITHM_VERSION`, so every other
# map is drawn exactly as without them.
OUTLYING_ALGORITHM_VERSION = 2     # bump when any of the rules changes what it draws
# **An outlying zone is tinted less the card's own waters**: drawn as two translucent fills, an overlap
# would be tinted twice (a joint regime over an island group's zone, such as Ecuador's with Costa Rica
# over the Galapagos). Bump when that subtraction changes; the caller keys only the maps whose outlying
# zone overlaps their own waters on it, and a zone that overlaps nothing is drawn as before.
ZONE_LESS_OWN_ALGORITHM_VERSION = 1
# A part left out is moved at least this many output pixels clear of the canvas's edge, so neither its
# outline nor the re-centred projection brings a sliver of it back.
OUTLYING_CLEAR_PX = 4.0
# Growing the frame or moving the canvas can cut another part; the steps are bounded.
OUTLYING_MAX_STEPS = 8
# A part counts as framed when at least this share of it lies on the canvas (`_describe_frame`'s test).
FRAMED_PART_SHARE = 0.999
# Where the region's centroid falls outside it, the locator marks each landmass - its parts grouped as
# `primary_frame` groups them, within `frame_cluster_link_km` - where there are at most this many, else
# the largest alone.
LOCATOR_DOTS_MAX = 3
# A dot that would move less than this many locator pixels stays at the centroid: an atoll whose centroid
# falls in its own lagoon keeps its dot there, since a sub-pixel shift changes nothing visible.
LOCATOR_DOT_SAME_PX = 1.0
# **A map framed on its country takes a locator centred on that frame**, so a country's subdivision maps
# can share one: wherever its region's centre lies within this share of the locator's half-width from the
# frame's centre, its dot on the region; else its own, centred on the region. 0.45 is wide enough for a
# country's provinces to share (Nova Scotia in Canada's lies at 0.43).
LOCATOR_SHARE_SHIFT = 0.45
# The panel frames: each view outlines the next closer one - the locator the main map's canvas, the main
# map the detail panel's - in the ring's colour (`highlight_ring_color`), `PANEL_FRAME_PX` wide. A frame
# under `PANEL_FRAME_MIN_PX` is not drawn (the dot or the ring says it); **a big one is, however big, for
# consistency** (a locator the main map all but fills, as Russia's for one of its republics); **a detail
# frame drawn replaces the main map's ring**, which stays wherever no frame is drawn.
PANEL_FRAME_MIN_PX = 8.0
PANEL_FRAME_PX = 1.5
# **A useful panel is at least this much finer than the map**, and **a panel under it that rings nothing
# is declined**: the caller switches the rule on per card and keys only those maps on
# `WEAK_PANEL_ALGORITHM_VERSION`.
PANEL_USEFUL_ZOOM = 1.5
WEAK_PANEL_ALGORITHM_VERSION = 1
# Set off by a caller measuring what a declined panel would draw: the panel's ring rules decide whether a
# panel is weak, so they must be measured on the panel as if drawn, or the two rules would undo each other.
WEAK_PANELS_DECLINED = True
# **A question tile's gutter preview always shows the tile's box**: a box smaller than `PANEL_FRAME_MIN_PX`
# would be left out and the preview say nothing, so it is drawn at this size, centred on the tile's true
# box. The caller lists the maps that apply it and keys them on `OVERVIEW_FRAME_VERSION`; a map whose
# tile would need it unlisted raises.
# **The floor holds as drawn**: the preview's size is measured at the panel's drawn scale
# (`panel_drawn_mpp`), not at the gutter rectangle's width - the panel's equal-aspect axes shrink to the
# whole map's shape, so on a map taller than the gutter the box would be drawn up to 1.5x smaller than
# measured.
OVERVIEW_FRAME_MIN_PX = 8.0
OVERVIEW_FRAME_VERSION = 2


def panel_drawn_mpp(extent, rect, fig_size_px: tuple[float, float]) -> float:
    """The metres per pixel a gutter panel is drawn at: its axes (`_panel_axes`, equal aspect, adjustable box) shrink
    the rectangle ``rect`` (figure fractions) to the shape of ``extent``, so the coarser of the two sides decides."""
    w_px, h_px = rect[2] * fig_size_px[0], rect[3] * fig_size_px[1]
    return max((extent[2] - extent[0]) / max(w_px, 1e-9), (extent[3] - extent[1]) / max(h_px, 1e-9))
# **A detail frame reaching past the main map is cut at the map's edge and closed along it**: clipped by
# the axes alone, the rectangle would be left open where the detail panel reaches into the sea beyond the
# main map. Drawn half its width inside the edge. The main map's frame on the locator is not cut: the
# locator is a bordered panel, whose own edge closes it.
# Applied only where the caller passes ``clip=True`` to `_draw_panel_frame`, keying those maps on
# `PANEL_FRAME_CLIP_ALGORITHM_VERSION`; every other frame lies inside its view.
PANEL_FRAME_CLIP_ALGORITHM_VERSION = 1
# **The ring returns where the detail frame would be smaller than it**: a phone shows a map at about
# 0.29x, so an 8 px frame is under 3 px there. On the main map only, the detail frame is drawn only where
# its longer side is at least the ring's diameter (2 x the card's `marker_radius`), else the ring - never
# both; **nor where the panel is no finer than the map** (the panel's metres per pixel at least the
# map's), the ring then applying where the card has one. The locator keeps `PANEL_FRAME_MIN_PX`.
# **A card whose panel is no finer than its map is ringed only where the ring is the ordinary one**: its
# radius at most `highlight_ring_px`, 60 px across; a wider region shows no mark on the main map
# (`coarse_ring_drawn`). Likewise the ring replaces a small frame only where it is the ordinary one: a
# scattered region's ring can be far larger than its frame and run off the map, so such a card keeps its
# frame. The caller switches the rule on per card and keys those maps on `FRAME_RING_ALGORITHM_VERSION`.
FRAME_RING_ALGORITHM_VERSION = 2
# **Parts the main map's mark leaves out are ringed** (2026-11-29): on a card the caller lists, the main map rings
# each group of the region's land too small to read (`renders_too_small`) whose centre neither the detail frame drawn
# on the map nor the card's ring covers - the parts a frame on one cluster leaves outside it, and the islands of a
# region so scattered that no single ring is drawn. Parts nearer than `PART_RING_LINK_PX` share a ring, sized as the
# card's ring is (`marker_radius_px`): its span times `highlight_ring_span_factor`, at least `highlight_ring_px`, and
# none past `highlight_ring_max_fraction` of the canvas. Drawn on the overlay only; the caller keys the listed maps on
# `PART_RINGS_ALGORITHM_VERSION`.
PART_RINGS_ALGORITHM_VERSION = 1
PART_RING_LINK_PX = 60.0
# **Growth counts the card's own region** (2026-11-29): `context_target_land_share` measured on the context land
# alone (the world, the parent's gap and the siblings, never the card's own region) gives the cards of one frame
# different canvases where their own land is a large share of it - Grenada's St Andrew grown to 445 km, its
# siblings kept at 68. On a card the caller lists, framed on its country's frame, the growth measures the region too,
# so every card of the frame meets the target on the same land; the caller keys those maps on
# `FRAME_GROWTH_ALGORITHM_VERSION`.
FRAME_GROWTH_ALGORITHM_VERSION = 1
# **A dendritic added lake is drawn without its sub-pixel arms** (2026-11-29): an Overture reservoir drawn to the
# pixel (`to_pixel`) keeps arms far narrower than a pixel, and its stroked shore paints them as a dark blot (the Mape
# Reservoir on Cameroon's cards, Wushantou on Taiwan's). On a card the caller lists, each added lake whose arms
# narrower than 2 x `LAKE_OPEN_PX` hold at least `LAKE_OPEN_MIN_SHARE` of its drawn area on a canvas is drawn there
# as its opening at `LAKE_OPEN_PX` (not at all where nothing is left); any other lake as before. The caller keys the
# listed maps on `LAKE_OPEN_ALGORITHM_VERSION`.
LAKE_OPEN_ALGORITHM_VERSION = 1
LAKE_OPEN_PX = 0.5
LAKE_OPEN_MIN_SHARE = 0.4
# **A detail panel draws only the polygon parts of its region's own water**: where the water only touches
# the region, `region.intersection(water)` holds points and lines, which geopandas would draw as
# matplotlib's default blue (`#1f77b4`) dots. Applied to the cards the caller lists (``own_water_cards``), whose
# keys hold `PANEL_OWN_WATER_VERSION`; any other card whose panel water holds such parts raises
# (`StrayPanelWater`), so it is listed rather than drawn.
PANEL_OWN_WATER_VERSION = 1


# **A detail panel's lake edges are drawn as lines only**: where the region's boundary only touches its
# water, `borders_in_water` holds points, which geopandas would draw as 8 px markers in the highlight
# edge's dark red (`#7a2318`). Applied to the cards the caller lists (``lake_edge_cards``), whose keys hold
# `PANEL_LAKE_EDGE_VERSION`; any other card whose panel lake edges hold a point raises
# (`StrayPanelLakeEdge`), so it is measured and listed.
PANEL_LAKE_EDGE_VERSION = 1


class StrayPanelWater(RuntimeError):
    """A detail panel's own water holds point or line parts on a card its list does not name."""


class StrayPanelLakeEdge(StrayPanelWater):
    """A detail panel's lake edges hold point parts on a card its list does not name."""


def panel_lake_edges(lake_edges, code: str | None, cards=frozenset()):
    """A detail panel's lake edges (a GeoSeries, or None) as they are drawn: on a card ``cards`` lists,
    their line parts only (None where none is left) - a point part would draw as an 8 px dark-red marker; on any other
    card unchanged, or `StrayPanelLakeEdge` where they hold a point."""
    if lake_edges is None:
        return None
    stray = any(p.geom_type in ("Point", "MultiPoint")
                for g in lake_edges.values if g is not None for p in shapely_get_parts(g))
    if not stray:
        return lake_edges
    if code not in cards:
        raise StrayPanelLakeEdge(f"{code}: its detail panel's lake edges hold point parts; "
                                 "measure it and add it to the lake-edge list")

    def lines(g):
        kept = [p for p in shapely_get_parts(g) if p.geom_type not in ("Point", "MultiPoint") and not p.is_empty]
        return shapely.GeometryCollection(kept) if kept else shapely.GeometryCollection()

    kept = lake_edges.apply(lines)
    kept = kept[~kept.is_empty]
    return kept if len(kept) else None


def panel_own_water(own_water, code: str | None, cards=frozenset()):
    """A detail panel's own water (a GeoSeries) as it is drawn: on a card ``cards`` lists, its polygon
    parts only (None where none is left) - a point or line part would draw as matplotlib's default-blue dot; on any
    other card unchanged, or `StrayPanelWater` where it holds such a part, so it is measured and listed, not drawn."""
    stray = any(p.geom_type not in ("Polygon", "MultiPolygon")
                for g in own_water.values if g is not None for p in shapely_get_parts(g))
    if not stray:
        return own_water
    if code not in cards:
        raise StrayPanelWater(f"{code}: its detail panel's own water holds point or line parts; "
                              "measure it and add it to the own-water list")
    areal = own_water.apply(_areal)
    areal = areal[~areal.is_empty]
    return areal if len(areal) else None


def main_frame_drawn(outline, main_mpp: float, marker_radius_px: float | None, detail_mpp: float | None,
                     ordinary_ring_px: float) -> bool:
    """Whether the main map draws the detail panel's frame under `FRAME_RING_ALGORITHM_VERSION` (the ring otherwise,
    where the card has one): the panel finer than the map, and the frame's longer side at least `PANEL_FRAME_MIN_PX`
    and at least the ring's diameter - unless the ring is wider than the ordinary one (radius over
    ``ordinary_ring_px``, the spec's `highlight_ring_px`), when the frame stays: a ring larger than the frame it
    would replace marks the region less precisely."""
    if outline is None:
        return False
    if panel_coarse(main_mpp, detail_mpp):
        return False
    b = outline.bounds
    side_px = max(b[2] - b[0], b[3] - b[1]) / main_mpp
    if side_px < PANEL_FRAME_MIN_PX:
        return False
    if marker_radius_px is None or marker_radius_px > ordinary_ring_px + 1e-6:
        return True
    return side_px >= 2.0 * marker_radius_px


def panel_coarse(main_mpp: float, detail_mpp: float | None) -> bool:
    """Whether the detail panel is no finer than the main map (its metres per pixel at least the map's)."""
    return detail_mpp is not None and detail_mpp >= main_mpp


def coarse_ring_drawn(marker_radius_px: float | None, spec) -> bool:
    """Whether a card whose panel is no finer than its map draws its ring: only an ordinary ring, its radius at most
    `spec.highlight_ring_px`."""
    return marker_radius_px is not None and marker_radius_px <= spec.highlight_ring_px
# The sea layers on the main map, PNG and SVG alike: the maritime borders and the tinted waters are drawn under opaque
# land, and most of their vertices are a coast within half a pixel of the land's own, showing as a faint blue-grey
# fringe round coasts and islands. The borders are drawn less the land grown by `SEASIDE_COAST_PX`, and a tinted water
# is grown under that land to a coarse line up to `SEASIDE_INLAND_PX` inland: the fringe goes, and most of the sea
# layers' vertices with it.
SEASIDE_COAST_PX = 0.5
SEASIDE_INLAND_PX = 3.0
SEASIDE_GRID_PX = 0.001        # the grid an operation is retried on where GEOS meets a robustness failure
# The lean SVG writer: every vertex on a grid of `LEAN_SVG_GRID_PX` (written as integers under one scale), every line
# and ring Douglas-Peucker'd arc by arc at `LEAN_SVG_SIMPLIFY_PX` - the most a removed vertex may move the drawn line,
# in canvas pixels (about 0.2 px at the largest magnification a phone gives a map).
LEAN_SVG_GRID_PX = 0.1
LEAN_SVG_SIMPLIFY_PX = 0.2
# A bank's reef in the detail panel: the highlight's colour, washed, and its edge - the card's own ground, lighter,
# as the ice shelves are drawn. Facecolour, alpha, edgecolour, line width in output pixels.
REEF_STYLE = ("#e05a47", 0.35, "#7a2318", 0.8)
OUTLYING_EVERYWHERE = False
OUTLYING_OBSERVER = None

# --- the detail panel's rings ---------------------------------------------------------------------------
#
# The detail panel rings a part of the region too small to read (`contour_shapes`): a ring marks a part out
# at sea. Three rules, all applied by `contour_shapes` when it is given the region as its dataset draws it
# (``enclosure``):
# 1. **An island in the card's own lake is ringed only where its ring fits in the lake's open water**: the
#    panel punches its lakes out of the region first, so every island in one becomes a part of its own, and a
#    lake-strewn country would ring its lake islands beside its real outlying ones. A small part inside the
#    filled outline of a readable part of the region *as the dataset draws it* - before any lake is punched,
#    its holes filled - is ringed only where the ring's line, widened by its line width, lies wholly within the
#    panel's water and so touches no shore (`ring_fits_in_water`). A part that is an island of its own in the
#    dataset - such as Likoma, a unit in its own right - is no lake island.
# 2. **A small part is ringed only where it lies farther than one ring-width - `detail_contour_px`, the
#    distance a ring is drawn out from its part - from a readable part of the region**: a ring that would
#    reach the shape it sits beside marks nothing (rocks off a headland, a harbour breakwater).
# 3. **Rings whose lines would overlap are merged into one** (an atoll's islets): rings closer than twice the
#    ring's line width are joined by closing over the gap; a ring alone keeps exactly its shape.
# **Module constants, not `RenderSpec` fields**, whose hash reaches every map: the rules apply only where the
# caller passes ``panel_rings``, so a caller keying its maps on `PANEL_RING_ALGORITHM_VERSION` need re-key only
# the cards it switches them on for; every other card is drawn exactly as without them.
PANEL_RING_ALGORITHM_VERSION = 1   # bump when a rule changes which rings it draws
PANEL_RING_RULES = ("lake", "near", "merge")
# A caller measuring what the rules would change sets this: told, on every card with a detail panel, what they
# would change there (`panel_ring_change`), before anything is drawn. None in an ordinary render.
PANEL_RING_OBSERVER = None

# --- a deeper detail panel for the near-empty cards -------------------------------------------------
#
# **Only where the caller passes ``panel_zoom``** (a `PanelZoom`): the detail panel is framed on its floor instead of
# `RenderSpec.min_extent_m`, for the panel only; and where Overture's readers are given the panel is drawn from
# Overture's `base` land (`overture_panel`): its coast, its inland water punched (a river's own polygon too), its
# reefs - **the card's own in `REEF_STYLE`, every other in `NEUTRAL_REEF_STYLE`**, a pale blue-grey wash that
# cannot read as land.
# **A panel never mixes Overture's coast with a dataset's polygons** (they disagree by up to ~300 m and
# leave slivers): Overture's land is divided among the units the datasets draw - the card, its siblings,
# foreign countries - by their polygons, and the land and reef outside every polygon go to the nearest
# unit within `OVERTURE_UNIT_REACH_M` and land farther from every polygon to nobody (`panel_partition`),
# so the card's outline is its own share of Overture's coast, its land borders the dataset's.
# **Module constants, not `RenderSpec` fields**, whose hash reaches every map: a caller keys only the listed cards on
# `PANEL_ZOOM_ALGORITHM_VERSION`, and a card it leaves out never reaches this code.
PANEL_ZOOM_ALGORITHM_VERSION = 4    # bump when how a listed panel is framed or drawn changes
# Facecolour, alpha, edgecolour, line width in output pixels: the maritime borders' blue-grey, washed.
NEUTRAL_REEF_STYLE = ("#9fb8c4", 0.3, "#8aa5b3", 0.6)
# **Overture's land is a unit's only where it overlaps the unit's dataset polygon, or lies within this
# many metres of it** - the coasts' mismatch, around 300 m - and **land farther from every polygon is
# nobody's**, drawn as plain country land in the sibling fill, attributed to no unit. **A reef is the card's
# only where it touches the card's land** (within `OVERTURE_REEF_TOUCH_M`) **and no other land** - neither
# another unit's (a sibling's, a peer's, the parent's or a foreign country's, within the reach) nor land that is
# nobody's - else it is neutral as a whole, drawn in `NEUTRAL_REEF_STYLE`.
OVERTURE_UNIT_REACH_M = 400.0
OVERTURE_REEF_TOUCH_M = 1.0
# **Land that is nobody's lying on the card's own atoll is the card's**, and so is its reef: islets the dataset
# leaves out still belong to the atoll it draws. An atoll is found by geometry alone (`atolls`): a reef ring whose
# largest hole is at least `ATOLL_LAGOON_MIN_SHARE` of its filled outline, or one filling at most
# `ATOLL_RING_MAX_FILL` of its convex hull that a ray from the hull's centre meets in at least
# `ATOLL_ENCLOSE_MIN_SHARE` of `ATOLL_RAYS` directions; its islets are the land on that outline or hull. The second
# test catches an atoll whose ring is open at its passes (a thin ring filling little of its hull, its largest hole
# small), and leaves out a broad reef band that fills most of its hull.
ATOLL_LAGOON_MIN_SHARE = 0.25
ATOLL_RING_MAX_FILL = 0.4
ATOLL_ENCLOSE_MIN_SHARE = 0.75
ATOLL_RAYS = 32
# The spacing of the points each unit's outline is sampled at to share out the land outside every
# polygon (`panel_partition`), in panel pixels.
PANEL_PARTITION_STEP_PX = 2.0
# How far, as a share of that step, each sample point is moved to keep the Voronoi diagram out of GEOS's
# degenerate cases, and the seed of the generator that moves it (`panel_partition`).
PANEL_PARTITION_JITTER = 0.01
PANEL_PARTITION_SEED = 75
# **A listed panel may frame on the part of the region a point names** (`PanelZoom.frame_point`): a unit seated on a
# small island framed there rather than on a larger atoll it also governs, which stays a locator dot. The part is
# chosen by geometry alone (`part_at`): the polygon holding the point, else the one nearest it, measured in an
# equal-area projection centred on the point. A caller keys a panel with a point on this; bump it when `part_at`
# changes.
PART_AT_RULE = "polygon-holding-else-nearest/1"


@dataclass(frozen=True)
class PanelZoom:
    """A listed card's detail panel: its floor, and Overture's readers where it draws Overture.

    ``coast`` and ``reefs`` are readers ``(lon/lat bbox) -> [lon/lat polygons]`` of Overture's `base` land
    and reefs, given only where the panel is to be drawn from Overture; None draws the panel from the card's
    datasets, as every other panel is.

    ``frame_point`` is ``(lon, lat)``: the panel frames on the part of the region holding it, else the nearest
    (`part_at`), instead of `primary_frame`'s landmass.
    """

    floor_m: float
    coast: object = None
    reefs: object = None
    frame_point: tuple | None = None

    @property
    def overture(self) -> bool:
        return self.coast is not None


@dataclass(frozen=True)
class RenderSpec:
    """Every render constant, in one place. Hashed into the media cache key."""

    # geometry -> canvas
    output_height_px: int = 768
    min_width_px: int = 512
    max_width_px: int = 1536
    dpi: int = 96
    pad_fraction: float = 0.18  # of the region's larger projected dimension
    min_extent_m: float = 40_000.0  # keeps tiny regions from zooming absurdly
    context_window_deg: float = 2.0  # lon/lat margin around the canvas when selecting context
    simplify_px: float = 0.4  # geometry simplification, in output pixels

    # How much surrounding area to show. Padding proportional to the region is useless
    # for small islands - it shrinks exactly when context is needed most - so the canvas
    # instead grows until it actually contains land to locate the region against.
    # Malta needs 435 km to reach Sicily, Fiji needs 10,000, and no single padding
    # constant can serve both.
    context_target_land_share: float = 0.05  # of the canvas, how much other land to find
    context_max_extent_km: float = 6000.0  # stop growing here, however empty the ocean
    # Inland water is punched out of the land so a lake looks like the ocean does - the
    # background - in both light and dark themes. Whether a given lake is drawn is decided per
    # canvas, not globally: a lake narrower than this many pixels is a speck rather than
    # a shape, and Canada at country scale has thousands of them.
    lake_min_px: float = 4.0
    # The parent-country backfill is a repair for where two datasets disagree about a
    # border, so only the hairline part of that disagreement is drawn. Anything wider is
    # not a seam but one dataset's coarser idea of the coast, and it reads as a stray
    # island beside the region.
    backfill_max_px: float = 5.0
    context_growth_factor: float = 1.6  # canvas multiplier per step
    context_max_growth_steps: int = 12

    # Absolute floor on canvas width, so a small country is shown inside a recognisable
    # continent rather than alone with its immediate neighbours. Applied by the caller at
    # country level only - a province
    # framed at continental scale would be a speck, and its parent country is already
    # the context that card needs.
    min_canvas_km: float = 3000.0

    # Locator inset: a wider view in the gutter with the region marked - "where in the world".
    # Drawn on every card.
    inset_enabled: bool = True
    # The locator's width - its floor: **a region whose land would take more than
    # `locator_max_region_share` of the locator's area is given a wider one**, so that it
    # takes that share, up to `locator_max_extent_km` (`locator_extent_m`). At 12,000 km
    # Russia's land would take 12% of the panel and its mainland two-thirds of the width, so
    # its locator would all but repeat its main map.
    inset_extent_km: float = 12000.0
    locator_max_region_share: float = 0.05
    locator_max_extent_km: float = 18000.0
    # Panels live in a gutter beside the map, each half its height: the zoomed-in detail
    # above, the zoomed-out locator below. They answer different questions - "what shape
    # is it" and "where in the world is it" - and a small country needs both, because the
    # scale that locates it is the scale at which it is a speck.
    inset_panel_fraction: float = 0.5
    inset_margin_fraction: float = 0.022
    detail_enabled: bool = True
    detail_pad_fraction: float = 0.25  # air around the region in the detail panel
    # Its own thresholds, deliberately looser than the ring's. The ring is an annotation
    # and should stay rare; a detail panel costs nothing but gutter, and a country you
    # can see but not read the shape of still wants one. Fiji at 512 px2 is the case:
    # visible on the map, not legible as Viti Levu and Vanua Levu.
    detail_min_px: float = 60.0
    detail_min_area_px: float = 2500.0  # about a 50x50 px block of visible land
    # **Every card is offered the panel**: a region readable on the map (past the two
    # thresholds above) but under this much visible land is offered one too, where it would
    # be closer than the map - its metres per pixel at most the map's over `detail_min_zoom`.
    # The panel's magnification falls as the region's visible land grows: a median 2.4 at
    # 2,500-5,000 px2, 1.8 at 5,000-10,000, 1.3 at 10,000-20,000 and below 1 - smaller than
    # on the map - at 20,000-40,000: 10,000 is where "closer than the map" ends.
    detail_offer_area_px: float = 10000.0
    detail_min_zoom: float = 1.0
    # A panel has to show something meaningfully closer than the map already does.
    # Kiribati's groups span 4000 km against a 6768 km canvas, so its "detail" would be
    # very nearly the map again; Tuvalu's 600 km chain against 6000 is a real zoom.
    # Refuse a panel that would merely repeat the map. Generous because of contours:
    # a chain of specks spread across a whole EEZ has no readable land on the
    # main map at all, and its panel is the only thing that shows the archipelago's
    # shape - the Maldives' double chain is unmistakable there and invisible without it.
    # Kiribati and Saint Helena are still refused, being spread wider than their own
    # canvas, which is the case this guard exists for.
    detail_max_canvas_share: float = 0.75
    # Islands too small to read at panel scale get a contour drawn at a fixed distance
    # out from their own outline, so a chain shows both its arrangement and the shape of
    # each island: an elongated atoll reads as elongated, where a circle said only
    # "here". True specks are skipped, or a country with a hundred islets becomes a
    # hundred contours.
    detail_contour_min_px: float = 10.0  # contour parts that render smaller than this
    detail_contour_px: float = 7.0  # distance out from the island's own edge
    detail_contour_part_min_share: float = 0.0005  # of the region's area

    inset_facecolor: str = "#ffffff"
    inset_edge: str = "#7a7a7a"
    inset_linewidth: float = 1.0
    inset_land_fill: str = "#b4b4b4"
    inset_land_edge: str = "#8f8f8f"
    inset_marker_px: float = 7.0

    # highlighted region
    highlight_fill: str = "#e05a47"
    highlight_edge: str = "#7a2318"
    highlight_linewidth: float = 1.1
    highlight_alpha: float = 1.0

    # A region that renders smaller than this gets a ring drawn round it. At a
    # continental floor Malta is a few pixels of red on a grey continent: findable only
    # if you already know where to look, which is the opposite of what the map asks.
    # The ring is open, so the shape stays visible inside it and nothing is misrepresented.
    highlight_min_px: float = 26.0  # 0 disables the marker
    # Span alone is not enough: a scattered archipelago has a wide bounding box and
    # almost no visible land, so French Polynesia would measure "large" while rendering as
    # a few dozen stray pixels. Rendered area catches that case.
    highlight_min_area_px: float = 400.0  # about a 20x20 px block of visible region
    highlight_ring_px: float = 30.0  # minimum ring radius
    highlight_ring_span_factor: float = 0.62  # ring grows to enclose a scattered region
    highlight_ring_max_fraction: float = 0.45  # of the shorter side; past this, no ring
    highlight_ring_linewidth: float = 1.8
    highlight_ring_color: str = "#7a2318"

    # neutral context: foreign land
    context_fill: str = "#dcdcdc"
    context_edge: str = "#a8a8a8"
    context_linewidth: float = 0.55
    context_alpha: float = 1.0

    # neutral context: the rest of the *same* country, at subdivision level. Drawn
    # differently so a province card shows which country it sits in.
    sibling_fill: str = "#eeeae4"
    sibling_edge: str = "#8c8c8c"
    sibling_linewidth: float = 0.8
    # The third tint, for a level-2 card: the other second-level units inside the same
    # first-level one. Sits between the sibling tone and the highlight, so the three
    # tiers read outward - foreign land, other first-level units, then the block the
    # region belongs to - without any of them competing with the highlight itself.
    peer_fill: str = "#f0e2d0"
    peer_edge: str = "#7d7d7d"
    peer_linewidth: float = 0.7
    # Drawn opaque, unlike the other land layers. Stacked at context_alpha it would composite
    # over world *and* siblings and come out at the same lightness as foreign grey, which
    # is the one thing this tint must not look like.
    peer_alpha: float = 1.0

    # Frame a subdivision on its whole parent country rather than on itself. Without
    # this a province fills the canvas and the map asks the impossible: locate a shape
    # with nothing around it. Part of the fingerprint, so flipping it re-renders.
    frame_on_parent: bool = True

    # An overseas subdivision is framed on itself, so it has neither its parent nor a
    # sibling on the canvas and can end up alone in open water. A floor gives it
    # something to sit against - for the Canaries, the African coast - while staying
    # clear of the parent: framing the two together, or tinting the parent in the panel,
    # both hand the learner the answer.
    detached_min_canvas_km: float = 1500.0

    # Frame on the dominant landmass rather than on every part. France's bounds span
    # 118 degrees of longitude because of Reunion and French Guiana, which zooms
    # metropolitan France down to a smudge. See :func:`primary_frame` for the rule; it
    # is geometric and dataset-driven, never a list of countries.
    # North is exactly up only at the projection's origin. Putting that origin at the
    # canvas centre rather than at the region's centroid makes the map north-up where a
    # reader looks, instead of a degree or twelve off.
    recentre_on_canvas: bool = True
    frame_primary_cluster: bool = True
    frame_cluster_link_km: float = 400.0  # parts closer than this belong to one landmass
    frame_min_area_share: float = 0.7  # below this the "mainland" isn't dominant: show all
    frame_part_min_share: float = 0.001  # parts smaller than this don't affect framing

    # Maritime boundaries drawn for every country, the way land borders are: outlines
    # only, under the land. An empty ocean gives a learner nothing to reason from; a
    # partitioned one at least shows whose water adjoins whose.
    eez_border_edge: str = "#9fb8c4"
    eez_border_linewidth: float = 0.5
    eez_border_alpha: float = 0.9

    # Exclusive economic zone, drawn under the land when supplied. For an atoll nation
    # the waters are the shape worth learning: Kiribati is 811 km2 of land inside
    # 3,440,000 km2 of sea, and a map of the land alone is close to unanswerable.
    # Room made for tinted waters when the map is framed on the land. Bounded: most
    # countries need under 15% more canvas (Indonesia 8%, Russia 5%, the US 13%), while
    # Japan would need 103% for zones 1700 km south of Honshu. Past the bound the waters
    # are simply cropped, which is better than shrinking the country to a smear.
    eez_frame_slack: float = 0.25
    # ...but only where the waters would otherwise crowd the land's own padding. A region
    # already spanning this much of the canvas does not need the room: Mexico would grow 25%
    # to make space for generic 200 nm arcs and draw its land a quarter smaller for them,
    # which is a poor trade when the land is what the map asks about.
    eez_pad_max_land_span: float = 0.5

    # Closes the antimeridian seam. Deliberately tiny and absolute rather than scaled to
    # the canvas: the two halves meet along a thin sliver, so buffering out by more than
    # its width and back again severs the join instead of healing it. One metre is below
    # a pixel at every scale this renders.
    seam_merge_m: float = 1.0
    # How far from +/-180 a vertex of a split geometry may lie and still be on the cut. The
    # 1 m snap above closes a seam whose halves meet exactly, as Natural Earth's do; a dataset
    # may cut a region (Chukotka, in GADM) at exactly +180 on one side and wobble up to a few
    # hundred metres off -180 on the other, which no metre-scale snap can bridge. Snapping
    # longitudes in lon/lat, before projecting, makes the halves coincide; 0.01 degrees covers
    # that and moves nothing that is not within a kilometre of the meridian.
    meridian_snap_deg: float = 0.01

    eez_fill: str = "#e05a47"
    eez_alpha: float = 0.20
    eez_edge: str = "#c04a38"
    # The region's own maritime boundary, drawn over its fill so it reads as crisply as
    # every other zone's on the map. A zone cut at the antimeridian rejoins along a
    # zero-width sliver that a stroke would draw as a spike; stitching the halves properly
    # (see merge_seam) is what makes the stroke safe.
    eez_linewidth: float = 0.9

    # canvas
    background_alpha: float = 0.0  # 0.0 == transparent

    def fingerprint(self) -> str:
        """Stable hash of the constants; changing any of them invalidates the cache."""
        payload = json.dumps(
            {"algorithm": RENDER_ALGORITHM_VERSION, **asdict(self)},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


DEFAULT_SPEC = RenderSpec()

WORLD = "world"
SIBLINGS = "siblings"
EEZ_BORDERS = "eez"

# Roles that count as land when measuring whether a canvas has enough context. Maritime
# zones must never count: they tile most of the ocean, so counting them would report any
# Pacific canvas as full of context and suppress the growth and the inset that the map
# actually needs.
# The parent country under its own subdivisions, filling the hairline gaps where two
# datasets disagree about a border. It is a repair, not a layer a reader should see: at
# main-map scale the mismatch is a hairline, but a detail panel is zoomed enough that
# the parent's coarser outline stops hiding under the finer subdivisions and sticks
# out as a grey crescent beside the region. So where it touches the sea only its seam-thin
# parts are drawn, at every scale; along a land border all of it is (`backfill`).
PARENT = "parent"
# The same repair on a detached card, whose parent is drawn as foreign land (`_anonymise`).
# Drawn exactly as PARENT is - only its seam-thin parts where it meets the sea - but styled
# as WORLD: styled as PARENT, its seams would keep the sibling fill beside a parent drawn in
# the foreign one, a faint lighter line along every place the datasets disagree.
ANON_PARENT = "parent-anonymised"
BACKFILL_ROLES = {PARENT, ANON_PARENT}

PEERS = "peers"

LAND_ROLES = {WORLD, SIBLINGS, PARENT, ANON_PARENT, PEERS}
BORDER_OWN_ROLES = (SIBLINGS, PARENT, ANON_PARENT)   # the card's own country, for `_draw_border_lines`


@dataclass(frozen=True)
class ContextLayer:
    """A neutral layer drawn under the highlight, plus the role that styles it.

    Built by the caller from whatever its boundary data returned; this module stays the
    only place that decides what a role looks like.
    """

    frame: gpd.GeoDataFrame
    role: str = WORLD


def _context_alpha(role: str, spec: RenderSpec) -> float:
    if role == EEZ_BORDERS:
        return spec.eez_border_alpha
    if role == PEERS:
        return spec.peer_alpha
    return spec.context_alpha


def _context_style(role: str, spec: RenderSpec) -> dict:
    if role == EEZ_BORDERS:
        return {
            "facecolor": "none",
            "edgecolor": spec.eez_border_edge,
            "linewidth": spec.eez_border_linewidth,
        }
    if role == PEERS:
        return {
            "facecolor": spec.peer_fill,
            "edgecolor": spec.peer_edge,
            "linewidth": spec.peer_linewidth,
        }
    if role in (SIBLINGS, PARENT):
        return {
            "facecolor": spec.sibling_fill,
            "edgecolor": spec.sibling_edge,
            "linewidth": spec.sibling_linewidth,
        }
    return {
        "facecolor": spec.context_fill,
        "edgecolor": spec.context_edge,
        "linewidth": spec.context_linewidth,
    }


# --- projection ---------------------------------------------------------------


def spherical_centroid(geometry: BaseGeometry) -> tuple[float, float]:
    """Centroid as a mean of unit vectors, so antimeridian-crossing regions behave.

    A planar centroid of Fiji in EPSG:4326 lands near longitude 0, on the far side of
    the planet. Averaging on the sphere puts it where it belongs.
    """
    coords = np.asarray(_sample_coords(geometry), dtype=float)
    lon = np.radians(coords[:, 0])
    lat = np.radians(coords[:, 1])
    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)
    mx, my, mz = x.mean(), y.mean(), z.mean()
    if math.isclose(mx, 0.0, abs_tol=1e-12) and math.isclose(my, 0.0, abs_tol=1e-12):
        return 0.0, math.degrees(math.asin(max(-1.0, min(1.0, mz))))
    lon_c = math.degrees(math.atan2(my, mx))
    lat_c = math.degrees(math.atan2(mz, math.hypot(mx, my)))
    return lon_c, lat_c


def _sample_coords(geometry: BaseGeometry) -> np.ndarray:
    """Every exterior vertex of a (possibly multipart) geometry, as an (n, 2) array in part order.

    Gathered by shapely in one vectorised call rather than a loop over each part's coordinates. The order is
    fixed, so the mean - the projection centre of every map - is reproducible to the bit."""
    geoms = np.asarray(list(getattr(geometry, "geoms", [geometry])), dtype=object)
    lines = geoms.copy()
    if len(geoms):
        polygon = shapely.get_type_id(geoms) == 3
        lines[polygon] = shapely.get_exterior_ring(geoms[polygon])
    coords, index = shapely.get_coordinates(lines, return_index=True) if len(lines) else (np.zeros((0, 2)), [])
    if len(coords):
        index = np.asarray(index)
        starts = np.flatnonzero(np.r_[True, index[1:] != index[:-1]])
        ends = np.r_[starts[1:], len(index)] - 1
        # A closed ring repeats its first vertex; counting it twice biases the mean
        # towards whichever corner happens to be first.
        closed = (ends > starts) & (coords[starts] == coords[ends]).all(axis=1)
        coords = np.delete(coords, ends[closed], axis=0)
    if not len(coords):  # pragma: no cover - degenerate geometry
        centroid = geometry.centroid
        coords = np.asarray([[centroid.x, centroid.y]], dtype=float)
    return coords


def laea(lon: float, lat: float) -> str:
    """Lambert azimuthal equal-area centred on a point."""
    return (
        f"+proj=laea +lat_0={lat:.6f} +lon_0={lon:.6f} "
        "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    )


def _pole_near(lat: float) -> float | None:
    """The pole a centre at this latitude lies within `POLAR_FRAME_DEG` of, or None."""
    if lat <= -90.0 + POLAR_FRAME_DEG:
        return -90.0
    if lat >= 90.0 - POLAR_FRAME_DEG:
        return 90.0
    return None


def centred_on(lon: float, lat: float) -> str:
    """The projection a canvas centred on this point is drawn in: Lambert azimuthal equal-area centred
    on it - or, within `POLAR_FRAME_DEG` of a pole, on the pole with `POLAR_UP_LON`'s meridian up."""
    pole = _pole_near(lat)
    if pole is None:
        return laea(lon, lat)
    return laea(POLAR_UP_LON[pole], pole)


def is_polar(crs: str) -> bool:
    """Whether a projection is one `centred_on` gives a polar frame."""
    return any(crs == laea(up, pole) for pole, up in POLAR_UP_LON.items())


def projection_for(geometry: BaseGeometry) -> str:
    """Lambert azimuthal equal-area centred on the region.

    Chosen per region, not globally: one world projection distorts high-latitude
    regions badly, and centring on the region also removes the antimeridian seam.
    A region centred near a pole is drawn on the pole, its turn pinned (`centred_on`).
    """
    return centred_on(*spherical_centroid(geometry))


def recentre(extent: tuple, crs: str) -> tuple[str, tuple]:
    """Re-project so the *canvas centre* is the projection's origin.

    North is exactly up at an azimuthal projection's origin and tilts away from it. The
    region's centroid and the centre of the frame's bounding box are not the same point, so
    with the origin on the centroid north would sit off vertical in the middle of the canvas
    (by a degree or two on Finland, by about 12 on Russia). Re-centring costs one
    reprojection and makes the property exact by construction.

    Returns the new CRS and an extent of the same size centred on its origin.

    **A polar frame is not re-centred** (`POLAR_FRAME_DEG`): north is no direction at the pole, and
    following the canvas centre's longitude there would turn the map. A canvas whose centre falls
    within the polar cap moves into the polar projection, its extent kept centred on the same point.
    """
    if is_polar(crs):
        return crs, extent
    cx, cy = (extent[0] + extent[2]) / 2, (extent[1] + extent[3]) / 2
    try:
        centre = gpd.GeoSeries([Point(cx, cy)], crs=crs).to_crs(WGS84).iloc[0]
        moved = centred_on(float(centre.x), float(centre.y))
        half_w, half_h = (extent[2] - extent[0]) / 2, (extent[3] - extent[1]) / 2
        if is_polar(moved):
            at = gpd.GeoSeries([centre], crs=WGS84).to_crs(moved).iloc[0]
            return moved, (at.x - half_w, at.y - half_h, at.x + half_w, at.y + half_h)
    except Exception:  # noqa: BLE001 - alignment is cosmetic; never fail a render
        return crs, extent
    return moved, (-half_w, -half_h, half_w, half_h)


# --- which parts to frame on ---------------------------------------------------


def _parts(geometry: BaseGeometry) -> list[BaseGeometry]:
    return list(getattr(geometry, "geoms", [geometry]))


def primary_frame(geometry: BaseGeometry, spec: RenderSpec = DEFAULT_SPEC,
                  whole_within_km: float | None = None) -> BaseGeometry:
    """The dominant landmass of a multipart region, or the whole thing if there isn't one.

    Distant possessions wreck the extent: framing France on all 21 of its parts spans an
    ocean and renders the part a learner needs at thumbnail scale. The rule, in order:

    1. Ignore parts too small to matter (``frame_part_min_share``).
    2. Group the rest into landmasses by single-linkage proximity: two parts join when
       they are within ``frame_cluster_link_km``. Island chains stay together - Indonesia
       is one landmass - while Alaska, Hawaii and Reunion each stand alone.
    3. Take the largest group by area. If it holds at least ``frame_min_area_share`` of
       the total, frame on it. If it does not, the region genuinely is dispersed - an
       atoll nation, not a mainland with possessions - so frame on everything.
    4. With ``whole_within_km``: where the parts that matter span no more than that in the
       region's projection, frame on all of them rather than the largest group - a group of
       islands about 1,500 km across, such as the Scattered Islands, would otherwise lose its
       outliers off the canvas. Specks under ``frame_part_min_share`` still do not move the
       frame. `FRAME_WHOLE_SPAN_KM` is passed only where a map is framed on its own region
       (`choose_frame`), never on a parent all its siblings share.

    Nothing here knows a country's name. Parts outside the frame are still drawn; they
    simply fall off the canvas.
    """
    parts = _parts(geometry)
    indices, _ = _framed_parts(geometry, spec, whole_within_km)
    if indices is None or len(indices) == len(parts):
        return geometry
    chosen = [parts[i] for i in indices]
    return chosen[0] if len(chosen) == 1 else MultiPolygon([p for p in chosen if p.geom_type == "Polygon"])


def frames_whole_within(geometry: BaseGeometry, spec: RenderSpec = DEFAULT_SPEC,
                        whole_within_km: float | None = None) -> bool:
    """Whether step 4 of `primary_frame` decides this geometry's frame: without it the frame
    would be the largest cluster, with it every significant part. Exactly the test `primary_frame`
    makes, so a caller can tell which maps the rule changes."""
    whole_within_km = FRAME_WHOLE_SPAN_KM if whole_within_km is None else whole_within_km
    if len(_parts(geometry)) < 2 or _reach_km(geometry) < spec.frame_cluster_link_km:
        # Every part within the cluster link of every other: one cluster, nothing for the rule
        # to add. Settles nearly every subdivision without projecting it.
        return False
    return _framed_parts(geometry, spec, whole_within_km)[1]


def _reach_km(geometry: BaseGeometry) -> float:
    """An upper bound on the distance between two points of a geometry, from its lon/lat box:
    the box's diagonal measured along its widest parallel, with a margin for the projection."""
    minx, miny, maxx, maxy = geometry.bounds
    widest = 0.0 if miny <= 0.0 <= maxy else min(abs(miny), abs(maxy))
    dx = (maxx - minx) * 111.32 * math.cos(math.radians(widest))
    dy = (maxy - miny) * 111.32
    return 1.1 * math.hypot(dx, dy)


def _framed_parts(geometry: BaseGeometry, spec: RenderSpec,
                  whole_within_km: float | None) -> tuple[list[int] | None, bool]:
    """The indices of the parts `primary_frame` frames on (None: all of them), and whether the
    span rule (step 4) is what chose them."""
    parts = _parts(geometry)
    if len(parts) < 2:
        return None, False

    crs = projection_for(geometry)
    projected = gpd.GeoSeries(parts, crs=WGS84).to_crs(crs)
    areas = projected.area.to_numpy()
    total = float(areas.sum())
    if total <= 0:
        return None, False

    significant = [i for i in range(len(parts)) if areas[i] >= spec.frame_part_min_share * total]
    if not significant:
        return None, False

    members = _largest_cluster(
        [projected.iloc[i] for i in significant],
        [areas[i] for i in significant],
        spec.frame_cluster_link_km * 1000.0,
    )
    cluster_indices = [significant[i] for i in members]
    cluster_area = float(sum(areas[i] for i in cluster_indices))

    if cluster_area / total < spec.frame_min_area_share:
        return None, False  # dispersed by nature; there is no mainland to prefer
    if len(cluster_indices) == len(parts):
        return None, False
    if (whole_within_km is not None and len(cluster_indices) < len(significant)
            and _span_m([projected.iloc[i] for i in significant]) <= whole_within_km * 1000.0):
        # Every part that matters fits one card: framed together, not on the largest cluster.
        return significant, True
    return cluster_indices, False


def _span_m(geoms: list) -> float:
    """The larger side of the box holding these projected parts, in metres."""
    bounds = np.array([g.bounds for g in geoms])
    return float(max(bounds[:, 2].max() - bounds[:, 0].min(), bounds[:, 3].max() - bounds[:, 1].min()))


def _largest_cluster(geoms: list, areas: list[float], link_m: float) -> list[int]:
    """Single-linkage grouping by distance, returning the largest group's indices by area."""
    parent = list(range(len(geoms)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    tree = STRtree(geoms)
    for i, geom in enumerate(geoms):
        for j in tree.query(geom, predicate="dwithin", distance=link_m):
            union(i, int(j))

    groups: dict[int, list[int]] = {}
    for i in range(len(geoms)):
        groups.setdefault(find(i), []).append(i)
    return max(groups.values(), key=lambda members: sum(areas[i] for i in members))


# --- extent -------------------------------------------------------------------


def _canvas(bounds: tuple[float, float, float, float], spec: RenderSpec):
    """Pad the region's bounds, then reconcile them with the pinned output height.

    Width follows the aspect ratio but is clamped; when it clamps, the *extent* is
    widened or heightened to match, so nothing is ever squashed.
    """
    minx, miny, maxx, maxy = bounds
    width_m = max(maxx - minx, spec.min_extent_m)
    height_m = max(maxy - miny, spec.min_extent_m)
    pad = spec.pad_fraction * max(width_m, height_m)
    width_m += 2 * pad
    height_m += 2 * pad

    height_px = spec.output_height_px
    width_px = int(round(height_px * (width_m / height_m)))
    width_px = max(spec.min_width_px, min(spec.max_width_px, width_px))
    width_px += width_px % 2  # even dimensions; avoids half-pixel resampling later

    target_ratio = width_px / height_px
    if width_m / height_m > target_ratio:
        height_m = width_m / target_ratio
    else:
        width_m = height_m * target_ratio

    cx = (minx + maxx) / 2
    cy = (miny + maxy) / 2
    extent = (cx - width_m / 2, cy - height_m / 2, cx + width_m / 2, cy + height_m / 2)
    return extent, width_px, height_px


def widen_to_minimum(extent: tuple[float, float, float, float], min_km: float | None) -> tuple:
    """Enforce a floor on canvas width, preserving the aspect the pixels were sized from."""
    if not min_km:
        return extent
    width = extent[2] - extent[0]
    floor_m = min_km * 1000.0
    if width >= floor_m:
        return extent
    return _scale_extent(extent, floor_m / width)


def merge_seam(geom: BaseGeometry, eps: float) -> BaseGeometry:
    """Merge parts a dataset split at 180 degrees back into one shape.

    Maritime zones are stored cut at the antimeridian, so Fiji's zone arrives as two
    polygons either side of it. Those are distinct coordinates in lon/lat but the same
    meridian, so once projected the halves coincide - and drawing them separately lays a
    straight line down the middle of a country's own waters.

    A plain union does not do it: the projected halves overlap, yet their rings are
    degenerate enough that the union keeps two parts. Buffering out and back by a metre
    - far below one pixel at any scale this renders - closes them into one.
    """
    # Validate *after* projecting. These zones are valid in lon/lat and stop being so
    # once transformed, and buffering or unioning an invalid polygon produces nonsense
    # rather than a repair: the seam left untouched and holes invented.
    geom = make_valid(geom)
    parts = list(getattr(geom, "geoms", [geom]))
    if len(parts) < 2:
        return geom
    try:
        # Snapping to a 1 m grid makes the coincident edges identical, and the union then
        # dissolves them. Buffering out and back also works but is some thirty times slower
        # on a zone as large as Russia's, and a buffer wide enough to bridge the join also
        # severs the thin waist the two halves meet along.
        merged = union_all([set_precision(p, eps) for p in parts])
    except Exception:  # noqa: BLE001 - cosmetic repair; never worth failing a render
        return geom
    return geom if merged.is_empty else merged


def crosses_antimeridian(frame: gpd.GeoDataFrame) -> "pd.Series":
    """Rows whose geometry reaches both edges of the lon/lat world - the split ones.

    Checked before projecting, so only the handful of territories that actually straddle
    the meridian pay for the repair.
    """
    bounds = frame.bounds
    return (bounds["minx"] < -179.5) & (bounds["maxx"] > 179.5)


def snap_to_meridian(geom: BaseGeometry, tolerance_deg: float) -> BaseGeometry:
    """A lon/lat geometry with every longitude within `tolerance_deg` of +/-180 set to it.

    A dataset cuts a polygon at the antimeridian and stores two halves. Where the cut is
    exact they coincide once projected and `merge_seam` dissolves them; where one half
    stops short of the meridian - by up to a few hundred metres in some datasets' Chukotka -
    they never meet, and the outline is stroked straight through the land. Snapping the cut
    back onto the meridian is the repair; it is only ever applied to a geometry that
    reaches both edges of the world.
    """
    def snap(coords):
        coords = coords.copy()
        x = coords[:, 0]
        x[x > 180.0 - tolerance_deg] = 180.0
        x[x < -180.0 + tolerance_deg] = -180.0
        return coords

    return shapely_transform(geom, snap)


def join_across_meridian(geom: BaseGeometry) -> BaseGeometry:
    """A split lon/lat geometry with its two halves unioned into one, still in lon/lat.

    Every part lying wholly west of 0 is moved east by 360 degrees, so the half that stopped
    at -180 now stops at +180 - the same x, exactly, as the half it was cut from. The union
    then dissolves the shared edge exactly, which unioning after projection cannot promise:
    each half's edge projects to its own chain of chords along a curved meridian, so even
    halves that meet exactly in lon/lat, such as Fiji's, can keep a few kilometres of seam.
    Longitudes beyond 180 project to the same place as their wrapped twins, so the result
    goes straight to `to_crs`.
    """
    parts = [make_valid(p) for p in shapely_get_parts(geom)]
    moved = [shapely_translate(p, xoff=360.0) if p.bounds[2] <= 0 else p for p in parts]
    try:
        return union_all(moved)
    except Exception:  # noqa: BLE001 - cosmetic repair; the snapped geometry still draws
        return geom


def _areal(geom: BaseGeometry) -> BaseGeometry:
    """The polygons of a geometry, as one. Snapping a cut onto the meridian collapses the odd
    sliver to a line, and `make_valid` keeps it beside the polygons as a collection - which
    has no boundary to stroke and would draw the line besides."""
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    polys = [p for p in shapely_get_parts(geom) if p.geom_type in ("Polygon", "MultiPolygon")]
    return union_all(polys) if polys else GeometryCollection()


def project_healed(frame, crs, spec: "RenderSpec"):
    """Project lon/lat geometries, closing any seam a dataset cut at 180 degrees.

    **Every path that draws a polygon goes through this**: the region, the main map's context,
    the waters, the locator and detail panels. Any path that skips it draws the cut as a line -
    across Antarctica from the Ross Ice Shelf to the pole, across Chukotka, across Taveuni.

    Takes a GeoSeries or a GeoDataFrame in lon/lat and returns the same kind, projected and
    made valid. Only rows reaching both edges of the world pay for the repair.
    """
    is_frame = isinstance(frame, gpd.GeoDataFrame)
    series = frame.geometry if is_frame else frame
    split = crosses_antimeridian(series) if len(series) else pd.Series(dtype=bool)
    if split.any():
        series = gpd.GeoSeries(
            [join_across_meridian(snap_to_meridian(g, spec.meridian_snap_deg))
             if cut and g is not None else g
             for g, cut in zip(series, split)],
            index=series.index, crs=series.crs)
    projected = series.to_crs(crs).make_valid()
    if split.any():
        projected = gpd.GeoSeries(
            [_areal(merge_seam(g, spec.seam_merge_m)) if cut and g is not None and not g.is_empty else g
             for g, cut in zip(projected, split)],
            index=projected.index, crs=projected.crs)
    if not is_frame:
        return projected
    return frame.set_geometry(projected)


def _union_bounds(a, b) -> tuple[float, float, float, float]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _scale_extent(extent: tuple[float, float, float, float], factor: float) -> tuple:
    cx = (extent[0] + extent[2]) / 2
    cy = (extent[1] + extent[3]) / 2
    half_w = (extent[2] - extent[0]) / 2 * factor
    half_h = (extent[3] - extent[1]) / 2 * factor
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


EARTH_RADIUS_KM = 6371.0


def _bbox_distance_km(bounds, lon: float, lat: float) -> np.ndarray:
    """Great-circle distance from a point to the nearest point of each bounding box."""
    minx = bounds["minx"].to_numpy()
    maxx = bounds["maxx"].to_numpy()
    miny = bounds["miny"].to_numpy()
    maxy = bounds["maxy"].to_numpy()

    nearest_lat = np.clip(lat, miny, maxy)
    # Longitude wraps, so "outside the box" is whichever edge is nearer the short way
    # round - which is what puts Fiji next to its neighbours rather than a world apart.
    to_min = (minx - lon + 180.0) % 360.0 - 180.0
    to_max = (maxx - lon + 180.0) % 360.0 - 180.0
    # A box spanning the whole circle holds every longitude, whichever way its edges wrap: both edges
    # sit on the antimeridian, and the wrap test alone would measure such a box (Antarctica's
    # mainland) to the antimeridian.
    inside = ((to_min <= 0) & (to_max >= 0)) | ((maxx - minx) >= FULL_CIRCLE_DEG)
    offset = np.where(np.abs(to_min) < np.abs(to_max), to_min, to_max)
    nearest_lon = np.where(inside, lon, lon + offset)

    lam1, phi1 = np.radians(nearest_lon), np.radians(nearest_lat)
    lam0, phi0 = math.radians(lon), math.radians(lat)
    havers = (
        np.sin((phi1 - phi0) / 2) ** 2
        + np.cos(phi0) * np.cos(phi1) * np.sin((lam1 - lam0) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(havers, 0.0, 1.0)))


def within_arc(frame: gpd.GeoDataFrame, lon: float, lat: float, radius_km: float) -> gpd.GeoDataFrame:
    """Rows reduced to the parts that come within ``radius_km`` of a point.

    Filtered per *part*, not per row, because a country's bounding box says almost
    nothing about where its land is: France's spans from Clipperton to Reunion, so a
    whole-box test either drops metropolitan France from Spain's map or drags it, 15,000
    km distorted, onto a Pacific one. Per part, Spain's map gets metropolitan France and
    the Pacific map gets Clipperton alone.

    Rows survive with their near parts recombined, so anything reading a row's geometry
    afterwards - the antimeridian seam repair, which needs both halves of a split zone -
    still sees one geometry per territory.
    """
    if frame.empty:
        return frame
    exploded = frame.explode(index_parts=False)
    near = exploded[_bbox_distance_km(exploded.bounds, lon, lat) <= radius_km]
    if near.empty:
        return frame.iloc[0:0]

    kept = frame.loc[near.index.unique()].copy()
    # Disjoint by construction, so assembled rather than unioned: Australia has 99 parts
    # and a union of them each render would cost more than the drawing.
    combined = near.groupby(level=0)["geometry"].apply(_assemble_parts)
    kept["geometry"] = combined
    return kept


def _assemble_parts(geometries) -> BaseGeometry:
    polygons: list[BaseGeometry] = []
    for geom in geometries:
        polygons.extend(getattr(geom, "geoms", [geom]))
    usable = [p for p in polygons if p.geom_type == "Polygon"]
    if not usable:
        return polygons[0]
    return usable[0] if len(usable) == 1 else MultiPolygon(usable)


# --- the canvas -------------------------------------------------------------------

# Told every map's canvases - the main map's and the detail panel's projection, extent and
# metres a pixel - once the framing is settled and before anything is drawn. A caller measuring
# what each map would show sets this; it may raise to stop the map there, recording a canvas
# without paying for the drawing. None by default, and it changes nothing a map draws.
CANVAS_OBSERVER = None


def canvas_reach(extent: tuple[float, float, float, float], crs: str) -> tuple[float, float, float]:
    """Lon/lat boxes covering the canvas, bounded by arc distance from its centre.

    Deriving this from the *projected* canvas instead fails: an azimuthal projection smears
    near-antipodal geometry across the whole plane, so Africa - French Polynesia's antipode -
    would be drawn over the entire Pacific and counted as context land, suppressing the inset
    the map needs. Selecting in degrees keeps the far side of the
    planet out of both the drawing and the measurement.
    """
    cx = (extent[0] + extent[2]) / 2
    cy = (extent[1] + extent[3]) / 2
    try:
        centre = gpd.GeoSeries([Point(cx, cy)], crs=crs).to_crs(WGS84).iloc[0]
        lon, lat = float(centre.x), float(centre.y)
    except Exception:  # pragma: no cover - unprojectable centre
        lon, lat = 0.0, 0.0
    half_diagonal_km = math.hypot(extent[2] - extent[0], extent[3] - extent[1]) / 2 / 1000
    return lon, lat, min(13_000.0, half_diagonal_km * 1.15 + 100.0)


# --- rendering ----------------------------------------------------------------


@dataclass(frozen=True)
class FrameInfo:
    """How much of the region the finished image actually shows.

    Framing on the dominant landmass means a map can omit real territory - Reunion is
    not on France's map. That decision is invisible in the picture, so it is recorded
    here for the caller.
    """

    area_share: float  # of the region's area, how much lies inside the canvas
    parts_total: int
    parts_framed: int
    canvas_km: int  # width of the canvas on the ground; varies once context growth runs
    has_inset: bool  # a corner locator was drawn because the main frame lacked context
    has_marker: bool  # the region was too small on screen to find, so it was ringed
    has_detail: bool  # a zoomed-in panel shows the shape the map is too wide to convey
    uses_eez: bool  # the region's waters were drawn, and framed on

    def as_dict(self) -> dict:
        # Plain Python types only: these are written straight to JSON, and numpy scalars
        # arrive here from geometry maths without complaining until serialisation.
        return {
            "area_share": float(self.area_share),
            "parts_total": int(self.parts_total),
            "parts_framed": int(self.parts_framed),
            "canvas_km": int(self.canvas_km),
            "has_inset": bool(self.has_inset),
            "has_marker": bool(self.has_marker),
            "has_detail": bool(self.has_detail),
            "uses_eez": bool(self.uses_eez),
        }


def panel_size_px(height_px: int, spec: RenderSpec) -> tuple[float, float]:
    """The gutter's margin and a side panel's size, in output pixels: half the height *between* the
    margins, not half the image - two panels plus an outer margin each and one between them have to
    fit, and a naive half does not."""
    margin_px = spec.inset_margin_fraction * height_px
    return margin_px, spec.inset_panel_fraction * (height_px - 3 * margin_px)


def card_layout(width_px: int, height_px: int, with_detail: bool, with_inset: bool,
                spec: RenderSpec) -> dict:
    """Where a card's panels sit in its PNG: the image's size and each panel's axes rectangle,
    ``[left, bottom, width, height]`` as fractions of the figure (matplotlib's `add_axes`), None for
    a panel the map does not draw. **The one place the layout is computed**: the drawing uses it, and
    so should anything placing marks over the finished picture (`image_fraction`), so the two cannot
    drift.

    The side panels get their own gutter to the right rather than sitting on the map; the map
    keeps exactly the width it would have had, so a card with panels and one without are drawn at
    the same scale. Detail above, locator below - zoomed in over zoomed out - and a panel alone
    keeps its half, so the position itself says which kind it is."""
    margin_px, panel_px = panel_size_px(height_px, spec)
    panels = with_detail + with_inset
    gutter_px = int(round(panel_px + 2 * margin_px)) if panels else 0
    total_width_px = width_px + gutter_px
    panel_x = (width_px + margin_px) / total_width_px
    panel_w = panel_px / total_width_px
    panel_h = panel_px / height_px
    top_y = (height_px - margin_px - panel_px) / height_px
    bottom_y = margin_px / height_px
    return {
        "width": int(total_width_px),
        "height": int(height_px),
        "main": [0.0, 0.0, width_px / total_width_px, 1.0],
        "detail": [panel_x, top_y, panel_w, panel_h] if with_detail else None,
        "locator": [panel_x, bottom_y, panel_w, panel_h] if with_inset else None,
    }


def image_fraction(x: float, y: float, extent, rect) -> tuple[float, float] | None:
    """Where a projected point ``(x, y)`` falls on the PNG, as fractions of its width from the left
    and of its height from the top, for a panel drawn over ``extent`` in axes ``rect``
    (`card_layout`) - the linear map matplotlib's equal-aspect axes apply, the panel's extent having
    the axes' own aspect by construction. None where the point lies outside the panel."""
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    u = (x - extent[0]) / (extent[2] - extent[0])
    v = (y - extent[1]) / (extent[3] - extent[1])
    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        return None
    return rect[0] + u * rect[2], 1.0 - (rect[1] + v * rect[3])


def _describe_frame(
    target: gpd.GeoSeries,
    extent: tuple[float, float, float, float],
    has_inset: bool = False,
    has_marker: bool = False,
    uses_eez: bool = False,
    has_detail: bool = False,
) -> FrameInfo:
    """Measure the projected region against the canvas rectangle it was drawn into."""
    canvas = box(*extent)
    parts = gpd.GeoSeries(_parts(target.iloc[0]), crs=target.crs)
    # Boundary datasets contain self-touching rings that survive reprojection and make
    # intersection throw. Measuring must never be the thing that fails a render.
    parts = parts.make_valid()
    areas = parts.area.to_numpy()
    total = float(areas.sum())
    inside = parts.intersection(canvas).area.to_numpy()

    # A part counts as framed when essentially all of it is on the canvas; a sliver of
    # Alaska in the corner is not "Alaska is shown".
    framed = int(sum(1 for i in range(len(parts)) if areas[i] > 0 and inside[i] / areas[i] > 0.999))
    share = 1.0 if total <= 0 else float(inside.sum()) / total
    # Rounded so the record is byte-stable and a cached render reproduces it exactly.
    return FrameInfo(
        area_share=round(share, 4),
        parts_total=len(parts),
        parts_framed=framed,
        canvas_km=int(round((extent[2] - extent[0]) / 1000)),
        has_inset=has_inset,
        has_marker=has_marker,
        uses_eez=uses_eez,
        has_detail=has_detail,
    )


def framed_count(target: gpd.GeoSeries, extent: tuple[float, float, float, float]) -> tuple[int, int]:
    """``(framed, total)``: how many of a projected region's parts lie on a canvas, a part counting
    where more than `FRAMED_PART_SHARE` of it does - `_describe_frame`'s count, `FrameInfo`'s
    ``parts_framed`` and ``parts_total``. A part left out is what draws the locator."""
    info = _describe_frame(target, extent)
    return info.parts_framed, info.parts_total


def cut_parts(parts: list, crs: str, extent: tuple[float, float, float, float],
              spec: RenderSpec = DEFAULT_SPEC) -> list[int]:
    """The indices of the lon/lat ``parts`` that the canvas's edge crosses: some of each on the canvas,
    no more than `FRAMED_PART_SHARE` of it."""
    if not parts:
        return []
    projected = project_healed(gpd.GeoSeries(parts, crs=WGS84), crs, spec)
    canvas = box(*extent)
    out = []
    for i, part in enumerate(projected.values):
        if part is None or part.is_empty or part.area <= 0 or not part.intersects(canvas):
            continue
        share = part.intersection(canvas).area / part.area
        if 0.0 < share <= FRAMED_PART_SHARE:
            out.append(i)
    return out


def clear_of_cut_parts(extent: tuple[float, float, float, float], cut_bounds: list[tuple],
                       keep_bounds: tuple, clear_m: float) -> tuple | None:
    """The canvas moved the least distance, along one axis, that puts every part in ``cut_bounds``
    wholly off it with ``clear_m`` to spare, the frame's box ``keep_bounds`` still inside; or None where
    no such move exists. A part the frame would cut, and that cannot be brought in, is left out
    entirely, never cut. Every box is in the canvas's projection."""
    x0, y0, x1, y1 = extent
    k0, k1, k2, k3 = keep_bounds
    best = None
    for axis in (0, 1):
        lo, hi = (x0, x1) if axis == 0 else (y0, y1)
        keep_lo, keep_hi = (k0, k2) if axis == 0 else (k1, k3)
        # The move that clears each part on its own side: past its far edge from whichever canvas edge
        # it is nearer.
        up, down = 0.0, 0.0           # move the canvas towards +axis by `up`, or towards -axis by `down`
        for b in cut_bounds:
            p_lo, p_hi = (b[0], b[2]) if axis == 0 else (b[1], b[3])
            if p_hi - lo <= hi - p_lo:   # nearer the low edge: move the canvas up, past the part's high edge
                up = max(up, p_hi + clear_m - lo)
            else:                         # nearer the high edge: move it down, past the part's low edge
                down = max(down, hi - (p_lo - clear_m))
        if up > 0 and down > 0:
            continue                      # parts on both sides: no move along this axis clears them all
        shift = up if up > 0 else -down
        if lo + shift > keep_lo or hi + shift < keep_hi:
            continue                      # the frame would leave the canvas
        if best is None or abs(shift) < abs(best[1]):
            best = (axis, shift)
    if best is None:
        return None
    axis, shift = best
    return (x0 + shift, y0, x1 + shift, y1) if axis == 0 else (x0, y0 + shift, x1, y1 + shift)


def _clusters(geoms: list, link_m: float) -> list[list[int]]:
    """Single-linkage groups of geometries closer than ``link_m``, each in index order, the groups in
    order of their first member."""
    parent = list(range(len(geoms)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree = STRtree(geoms)
    for i, geom in enumerate(geoms):
        for j in tree.query(geom, predicate="dwithin", distance=link_m):
            ra, rb = find(i), find(int(j))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[int]] = {}
    for i in range(len(geoms)):
        groups.setdefault(find(i), []).append(i)
    return [groups[k] for k in sorted(groups)]


def locator_dots(geometry: BaseGeometry, spec: RenderSpec = DEFAULT_SPEC) -> list | None:
    """Where the locator's dot goes: None where the region's centroid - the locator's centre - lies in
    the region, and the dot stays there; otherwise ``[(lon, lat), ...]``, one on each landmass where
    there are at most `LOCATOR_DOTS_MAX`, else one on the largest. A landmass is the region's significant
    parts grouped as `primary_frame` groups them; its dot is on its largest part - that part's centroid
    where it lies in it, else a point in it. So a dot never marks a neighbour: the United States'
    centroid lies in Canada."""
    lon, lat = spherical_centroid(geometry)
    if make_valid(geometry).covers(Point(lon, lat)):
        return None
    parts = [p for p in _parts(geometry) if not p.is_empty and p.geom_type == "Polygon"]
    if not parts:
        return None
    projected = gpd.GeoSeries(parts, crs=WGS84).to_crs(projection_for(geometry)).make_valid()
    areas = projected.area.to_numpy()
    total = float(areas.sum())
    keep = [i for i in range(len(parts)) if areas[i] >= spec.frame_part_min_share * total] or \
        [int(areas.argmax())]
    groups = [[keep[i] for i in members] for members in
              _clusters([projected.iloc[i] for i in keep], spec.frame_cluster_link_km * 1000.0)]
    groups.sort(key=lambda members: -sum(areas[i] for i in members))
    if len(groups) > LOCATOR_DOTS_MAX:
        groups = groups[:1]
    dots = []
    for members in groups:
        largest = parts[max(members, key=lambda i: areas[i])]
        centre = largest.centroid
        if not largest.covers(centre):
            centre = largest.representative_point()
        dots.append((float(centre.x), float(centre.y)))
    return dots


@dataclass(frozen=True)
class VisibleSize:
    """The region as the viewer meets it: how far it spreads, how much of it is ink."""

    span_px: float
    area_px: float
    centre: tuple[float, float] | None


def renders_too_small(
    size: VisibleSize,
    spec: RenderSpec,
    min_px: float | None = None,
    min_area_px: float | None = None,
) -> bool:
    """Whether the region is too small on the map to read as a shape.

    Two triggers, because either alone misses a real case: span catches a compact speck
    like Malta, rendered area catches a scattered archipelago whose bounding box is huge
    and whose visible land is a few dozen pixels. Drives both the ring on the map and the
    detail panel beside it.
    """
    min_px = spec.highlight_min_px if min_px is None else min_px
    min_area_px = spec.highlight_min_area_px if min_area_px is None else min_area_px
    return size.span_px < min_px or size.area_px < min_area_px


def marker_radius_px(size: VisibleSize, width_px: int, height_px: int, spec: RenderSpec) -> float | None:
    """Ring radius for a region that needs marking, or None if it should not get one.

    The ring encloses whatever the region spreads across, so a compact island gets a
    small circle and a scattered archipelago gets one wide enough to contain it. A region
    already spanning most of the frame gets nothing: a ring round the whole image points
    at nothing in particular.
    """
    if spec.highlight_min_px <= 0 or not renders_too_small(size, spec) or size.centre is None:
        return None
    radius = max(spec.highlight_ring_px, size.span_px * spec.highlight_ring_span_factor)
    if radius > spec.highlight_ring_max_fraction * min(width_px, height_px):
        return None
    return radius


def ring_radius_px(visible: VisibleSize, land: VisibleSize, width_px: int, height_px: int,
                   spec: RenderSpec) -> float | None:
    """The locator ring for a card, sized on what the viewer sees, or None.

    `visible` is the region with its own tinted waters where it has them, `land` the land
    alone. **The waters may stop a ring, never start one**: a region is ringed only when its
    land, too, is too small to find. Measured on its waters alone, a country owning a sliver of
    sea would be judged on the sliver: Bosnia's few km2 of sea at Neum would ring its 51,000 km2
    of land, while landlocked Serbia, measured on its land, is left alone.
    """
    radius = marker_radius_px(visible, width_px, height_px, spec)
    if radius is not None and not renders_too_small(land, spec):
        return None
    return radius


def _draw_marker_ring(
    ax, centre: tuple[float, float], radius_px: float, metres_per_px: float, spec: RenderSpec
) -> None:
    """An open ring around a region too small to spot. Points at it without redrawing it."""
    ax.add_patch(
        Circle(
            centre,
            radius=radius_px * metres_per_px,
            facecolor="none",
            edgecolor=spec.highlight_ring_color,
            linewidth=spec.highlight_ring_linewidth,
            zorder=40,
        )
    )


def frame_outline(extent, from_crs: str, to_crs: str):
    """A canvas's rectangle, densified and carried into another panel's projection; None where it leaves the globe."""
    side = max(extent[2] - extent[0], extent[3] - extent[1])
    outline = gpd.GeoSeries([box(*extent).segmentize(side / 64)], crs=from_crs).to_crs(to_crs).iloc[0]
    if outline.is_empty or not all(math.isfinite(v) for v in outline.bounds):
        return None
    return outline


def frame_inside(extent, metres_per_px: float):
    """The box a panel frame is drawn within on a view of ``extent``: the view less half the frame's width."""
    inset = PANEL_FRAME_PX / 2.0 * metres_per_px
    return box(extent[0] + inset, extent[1] + inset, extent[2] - inset, extent[3] - inset)


def frame_crosses(outline, extent, metres_per_px: float) -> bool:
    """Whether a frame reaches past the view it is drawn on, so that clipping it would change the drawing."""
    return outline is not None and not frame_inside(extent, metres_per_px).contains(outline)


def _draw_panel_frame(ax, outline, metres_per_px: float, spec: RenderSpec, zorder: float, clip: bool = False,
                      min_px: float | None = None) -> bool:
    """The next closer view's rectangle, wherever it is big enough to see; the panel clips what it cannot hold.
    ``clip``, set by the caller per card, cuts a frame reaching past the view at its edge and closes it there,
    half the frame's width inside (`frame_inside`); the view is the axes' limits, set before the call.
    ``min_px`` (e.g. `OVERVIEW_FRAME_MIN_PX` for a small preview): a frame under `PANEL_FRAME_MIN_PX` is drawn
    grown about its box's centre until its longer side is ``min_px``, never left out. Returns whether a frame
    was drawn."""
    if outline is None:
        return False
    b = outline.bounds
    size_px = max(b[2] - b[0], b[3] - b[1]) / metres_per_px
    if size_px < PANEL_FRAME_MIN_PX:
        if min_px is None:
            return False
        from shapely.affinity import scale as shapely_scale

        k = min_px / max(size_px, 1e-9)
        outline = shapely_scale(outline, k, k, origin=((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0))
    if clip:
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        inside = frame_inside((x0, y0, x1, y1), metres_per_px)
        if not inside.contains(outline):
            cut = make_valid(shapely.Polygon(outline.exterior).intersection(inside))
            parts = [q for q in shapely_get_parts(cut) if q.geom_type == "Polygon" and not q.is_empty]
            if not parts:
                return False
            outline = max(parts, key=lambda q: q.area)
    xs, ys = outline.exterior.xy
    ax.plot(xs, ys, color=spec.highlight_ring_color, linewidth=PANEL_FRAME_PX * 72.0 / spec.dpi,
            solid_joinstyle="miter", zorder=zorder)
    return True


def _panel_axes(fig, rect, extent, spec):
    """A bordered, opaque panel in the gutter. Opaque because the map is transparent, and a locator that
    blends into whatever background the picture is shown on is not a locator."""
    ax = fig.add_axes(rect, zorder=50, facecolor=spec.inset_facecolor)
    ax.set_xlim(extent[0], extent[2])
    ax.set_ylim(extent[1], extent[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(spec.inset_edge)
        spine.set_linewidth(spec.inset_linewidth)
    return ax


def _draw_panel_context(
    ax, context_layers, crs, reach, tolerance, spec, extent=None, water=None,
    metres_per_px=None, lake_borders=False, sea=None, by_role=False, erase=None, collect=None, own=None,
):
    """Land only. Maritime cells at panel scale are noise, and would arrive as blobs over
    the whole panel.

    ``erase``, ``collect`` and ``own`` are given for a card that draws disputed ground: ``erase`` is the
    strip a restyled border's solid stroke is painted out of, each layer's fill painted over it right after
    the layer; ``collect`` gathers the land as drawn, for an overlay to be clipped to; ``own`` gathers the
    land of `BORDER_OWN_ROLES`, whole, for the border lines' weighting (`own_ground`).

    ``sea`` is a function giving the canvas's sea (:func:`sea_on`), called only when a backfill
    layer reaches the panel: :func:`backfill` is the one reader of the sea, and most canvases
    draw no parent gap, so the sea is not computed for them.

    ``by_role`` colours each layer as the main map does - sibling land apart from foreign
    land - and is what the detail panel asks for: it is the view that shows a region close
    up, and at that scale its border with a foreign country is exactly what a learner would
    use. It never shows more kinship than the main map, because a detached card's layers
    arrive here already anonymised, siblings and parent both drawn as foreign. **The locator
    never styles by role**: at its scale the siblings are the whole parent as one blob, and a
    tinted parent on the locator would give the answer away. So it stays one land fill.
    """
    for layer in context_layers:
        if layer.role not in LAND_ROLES:
            continue
        selected = within_arc(layer.frame, *reach)
        if selected.empty:
            continue
        projected = project_healed(selected, crs, spec)
        projected = projected[~projected.geometry.isna() & ~projected.geometry.is_empty]
        if extent is not None:
            # The window filter is by bounding box; drop what does not actually reach the
            # panel rather than projecting and drawing it.
            projected = projected[projected.intersects(box(*extent))]
        if projected.empty:
            continue
        if own is not None and layer.role in BORDER_OWN_ROLES:
            own.extend(projected.geometry.values)
        if layer.role in BACKFILL_ROLES:
            if callable(sea):
                sea = sea()          # computed once, here, where the one reader of it needs it
            seams = backfill(projected.geometry.values, metres_per_px or tolerance, sea, spec)
            if not seams:
                continue
            projected = gpd.GeoDataFrame(geometry=seams, crs=projected.crs)
        if by_role:
            style = _context_style(layer.role, spec)
            fill, edge, alpha = style["facecolor"], style["edgecolor"], _context_alpha(layer.role, spec)
        else:
            fill, edge, alpha = spec.inset_land_fill, spec.inset_land_edge, 1.0
        crossing = borders_in_water(projected.geometry, water) if lake_borders else None
        projected = projected.set_geometry(punch(projected.geometry, water))
        simplified = projected.geometry.simplify(tolerance)
        simplified.plot(
            ax=ax,
            facecolor=fill,
            edgecolor=edge,
            linewidth=spec.inset_linewidth * 0.5,
            alpha=alpha,
            zorder=1,
        )
        if collect is not None:
            collect.extend(simplified.values)
        if erase is not None:
            _paint_strip(ax, list(simplified.values), erase, fill, alpha, 1)
        if crossing is not None:
            crossing.plot(
                ax=ax,
                color=edge,
                linewidth=spec.inset_linewidth * 0.5,
                alpha=alpha,
                zorder=1,
            )


def _detail_extent(subject: BaseGeometry, crs: str, spec: RenderSpec, floor_m: float | None = None) -> tuple:
    """A square extent around the subject, padded, in its own projection. ``floor_m``, where the caller
    gives a card a floor of its own, replaces ``min_extent_m``."""
    # Made valid part by part: only the bounds are read, and the union of the parts' valid bounds is the whole's,
    # while making a subject of tens of thousands of vertices valid whole takes seconds.
    projected = gpd.GeoSeries([subject], crs=WGS84).explode(index_parts=False).to_crs(crs).make_valid()
    minx, miny, maxx, maxy = projected.total_bounds
    floor = spec.min_extent_m if floor_m is None else floor_m
    half = max(maxx - minx, maxy - miny, floor) / 2 * (1 + 2 * spec.detail_pad_fraction)
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    return (cx - half, cy - half, cx + half, cy + half)


def held_ground(geometry: BaseGeometry, held_elsewhere: BaseGeometry | None) -> BaseGeometry:
    """The land a card is framed on and its detail panel decided by: ``geometry`` less ``held_elsewhere``, the
    part another state holds, else ``geometry`` itself where nothing would be left."""
    if held_elsewhere is None or held_elsewhere.is_empty:
        return geometry
    own = _areal(make_valid(geometry.difference(held_elsewhere)))
    return geometry if own.is_empty else own


# The box a caller's cache key reads Overture in for a detail panel: the panel's extent as `choose_detail_subject`
# frames it, padded on every side by this share of its width - far beyond the `PANEL_WATER_CLIP_PAD_PX` a panel
# reads past its edge - so the key holds a superset of the rows the panel reads. A row outside the panel moving
# re-renders the card for nothing; one inside is never missed.
PANEL_READ_BOX_PAD = 0.25


def detail_read_box(geometry: BaseGeometry, spec: RenderSpec, floor_m: float | None = None,
                    frame_point: tuple | None = None, claims: list | None = None) -> tuple:
    """The lon/lat box around everything a card's detail panel can read from Overture, without rendering it.

    ``geometry`` is the card's `held_ground`; ``floor_m``, ``frame_point`` and ``claims`` as
    `choose_detail_subject` takes them. Framed as that function frames - the subject, its projection, its
    `_detail_extent` - and where claims may widen the panel, also on the subject with every claim the span rule
    lets in, the two boxes joined. Each extent is padded by `PANEL_READ_BOX_PAD` of its width. The tests that
    can decline a panel are not asked: a declined panel reads nothing, and a key holding more is only cautious.
    """
    boxes = [_lonlat_bounds(padded, crs)
             for _shape, crs, _extent, padded in detail_framings(geometry, spec, floor_m, frame_point, claims)]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def detail_framings(geometry: BaseGeometry, spec: RenderSpec, floor_m: float | None = None,
                    frame_point: tuple | None = None, claims: list | None = None) -> list:
    """``[(shape, crs, extent, padded extent)]``: each framing `detail_read_box` joins - the panel's subject, and
    where claims may widen it, the subject with every claim the span rule lets in - its projection, its
    `_detail_extent` and that extent padded by `PANEL_READ_BOX_PAD` of its width. A caller preparing a panel's
    context ahead of drawing can keep it within reach of these."""
    subject = primary_frame(geometry, spec) if frame_point is None else part_at(geometry, frame_point)
    framings = [(subject, floor_m)]
    if claims:
        crs = projection_for(subject)
        own_bounds = tuple(gpd.GeoSeries([subject], crs=WGS84).to_crs(crs).make_valid().total_bounds)
        kept = []
        for _key, claim in claims:
            b = _union_bounds(own_bounds,
                              tuple(gpd.GeoSeries([claim], crs=WGS84).to_crs(crs).make_valid().total_bounds))
            if max(b[2] - b[0], b[3] - b[1]) <= FRAME_WHOLE_SPAN_KM * 1000.0:
                kept.append(claim)
        if kept:
            framings.append((union_all([subject, *kept]), None))
    out = []
    for shape, floor in framings:
        crs = projection_for(shape)
        extent = _detail_extent(shape, crs, spec, floor)
        pad = PANEL_READ_BOX_PAD * (extent[2] - extent[0])
        out.append((shape, crs, extent, (extent[0] - pad, extent[1] - pad, extent[2] + pad, extent[3] + pad)))
    return out


def part_at(geometry: BaseGeometry, point: tuple) -> BaseGeometry:
    """The polygon of ``geometry`` holding ``point`` ``(lon, lat)``, else the one nearest it (`PART_AT_RULE`).

    Distances are measured in an equal-area projection centred on the point, so a part is never preferred
    for lying at a higher latitude; a tie goes to the earlier part. Raises ValueError where the geometry has
    no polygon.
    """
    parts = [p for p in _parts(geometry) if p.geom_type == "Polygon" and not p.is_empty]
    if not parts:
        raise ValueError("part_at: the geometry has no polygon")
    lon, lat = float(point[0]), float(point[1])
    projected = gpd.GeoSeries(parts, crs=WGS84).to_crs(centred_on(lon, lat))
    distances = [float(d) for d in projected.distance(Point(0.0, 0.0)).values]
    return parts[distances.index(min(distances))]


def choose_detail_subject(
    geometry: BaseGeometry,
    panel_px: float,
    spec: RenderSpec,
    canvas_width_m: float | None = None,
    claims: list | None = None,
    map_mpp: float | None = None,
    floor_m: float | None = None,
    frame_point: tuple | None = None,
):
    """Framing for the detail panel, or None when there is no shape worth showing.

    ``floor_m``, where the caller gives a card a floor of its own, is framed on in place of
    ``min_extent_m``; None otherwise.

    ``frame_point`` ``(lon, lat)``, where the caller gives one: the panel frames on the part holding it,
    else the nearest (`part_at`), in place of `primary_frame`'s landmass. None otherwise.

    ``map_mpp`` is the main map's metres per pixel, given for a region readable on the map: its
    panel must then be closer than the map - at most ``map_mpp / detail_min_zoom`` metres per panel pixel -
    or there is none. A region too small to read is not held to it: its panel shows the arrangement and
    the contours of what the map shows as specks, which for scattered archipelagos such as the Maldives or
    Micronesia is worth showing even at a coarser scale than the map's.

    ``claims`` (`panel_claims`) may widen the frame to take in what the card claims, within
    `FRAME_WHOLE_SPAN_KM` (`_widen_on_claims`); where the widened panel would merely repeat the map
    the panel keeps its own framing. None for a card that draws no disputed ground.

    Always the whole chain - the dominant cluster. Framing on the largest island instead
    does not generalise: it would cut Vanua Levu off Fiji and leave Japan as Honshu.

    Islands too small to read at panel scale are ringed rather than abandoned, so a
    scattered chain still shows its arrangement - which is most of what Tuvalu's shape
    is. The panel is dropped only when it would not be meaningfully closer than the map
    already is: Kiribati's groups span 4000 km on a 6768 km canvas, so its detail would
    be very nearly the map a second time.
    """
    subject = primary_frame(geometry, spec) if frame_point is None else part_at(geometry, frame_point)
    crs = projection_for(subject)
    extent = _detail_extent(subject, crs, spec, floor_m)
    if canvas_width_m and (extent[2] - extent[0]) > spec.detail_max_canvas_share * canvas_width_m:
        return None
    if map_mpp and (extent[2] - extent[0]) / max(panel_px, 1.0) > map_mpp / spec.detail_min_zoom:
        return None
    if claims:
        # Wider than the panel's own framing, so it can pass the share test only where that did.
        widened = _widen_on_claims(subject, claims, panel_px, spec)
        if widened is not None and not (
                canvas_width_m and (widened[2][2] - widened[2][0]) > spec.detail_max_canvas_share * canvas_width_m):
            return widened
    return subject, crs, extent


def detail_reach(subject: BaseGeometry, extent: tuple) -> tuple[float, float, float]:
    """The detail panel's selection reach ``(lon, lat, km)``: from the subject's centroid, twice the
    panel's half-width."""
    lon, lat = spherical_centroid(subject)
    return (lon, lat, (extent[2] - extent[0]) / 2 / 1000 * 2)


def _panel_water(subject_crs_extent, panel_px: float, lakes, panel_water, spec: RenderSpec):
    """The water a detail panel punches out of its land, projected: Overture's through ``panel_water``
    where the caller gives a reader for it, else Natural Earth's ``lakes`` within the panel's reach.

    A region such as Kisumu, whose shape *is* the Winam Gulf of Lake Victoria, would otherwise show the
    lake on the main map and not in the panel that exists to answer "what shape is it".
    """
    subject, crs, extent = subject_crs_extent
    metres_per_px = (extent[2] - extent[0]) / panel_px
    if panel_water is not None:
        # The tolerance computed exactly as the panel computes its own, operand for operand.
        tolerance = spec.simplify_px * (extent[2] - extent[0]) / panel_px
        return panel_water_mask(panel_water(_lonlat_bounds(extent, crs)), extent, crs, metres_per_px,
                                tolerance, spec)
    reach = detail_reach(subject, extent)
    return water_mask(within_arc(lakes, *reach) if lakes is not None else None, extent, crs,
                      metres_per_px, spec)


def panel_ring_change(geometry: BaseGeometry, subject_crs_extent, panel_px: float, lakes, panel_water,
                      spec: RenderSpec, projected: BaseGeometry | None = None) -> dict:
    """What the panel-ring rules (`PANEL_RING_RULES`) change in one card's detail panel: the rings before
    and after, whether they differ, and which rule alone would change them. Computed from the panel's own
    water and region, exactly as `_draw_detail_panel` computes them; for a caller measuring what the rules
    would change (`PANEL_RING_OBSERVER`) only. ``projected`` is the region as the panel draws it where that
    is not ``geometry`` projected: a panel drawn from Overture, the card's share of its coast (`overture_panel`)."""
    _subject, crs, extent = subject_crs_extent
    panel_px = max(1.0, panel_px)
    water = _panel_water(subject_crs_extent, panel_px, lakes, panel_water, spec)
    if projected is not None:
        region = gpd.GeoSeries([projected], crs=crs)
    else:
        region = project_healed(gpd.GeoSeries([geometry], crs=WGS84), crs, spec)
    punched = punch(region, water).iloc[0]
    metres_per_px = (extent[2] - extent[0]) / panel_px

    def drawn(shapes):
        return union_all(shapes) if shapes else GeometryCollection()

    def differs(a, b):
        return not (a.is_empty and b.is_empty) and not a.equals(b)

    before = contour_shapes(punched, metres_per_px, spec)
    after = contour_shapes(punched, metres_per_px, spec, region.iloc[0], water)
    old = drawn(before)
    rules = [rule for rule in PANEL_RING_RULES
             if differs(old, drawn(contour_shapes(punched, metres_per_px, spec, region.iloc[0], water, (rule,))))]
    return {"rings_before": len(before), "rings_after": len(after), "changed": bool(differs(old, drawn(after))),
            "rules": rules}


def _draw_detail_panel(
    fig, geometry, context_layers, spec, rect, subject_crs_extent, lakes=None, own_zone=None,
    panel_water=None, overlays=None, border_lines=None, ice_shelves=None, reefs=None,
    panel_rings: bool = False, panel_zoom: "PanelZoom | None" = None, code: str | None = None,
    own_water_cards=frozenset(), lake_edge_cards=frozenset(),
) -> None:
    """Zoomed in: what this actually looks like.

    The main map answers "where", and for a small country it answers it at a scale where
    the country is a speck. This answers "what shape".

    ``code`` is the card's: a panel whose own water holds point or line parts draws only its polygons on a card
    ``own_water_cards`` lists, and raises on any other; lake edges holding points likewise with ``lake_edge_cards``.

    ``panel_zoom``, where the caller gives a card a deeper panel: ``subject_crs_extent`` is already framed
    on its floor, and where it draws Overture the land, the card's own outline and the reefs come from
    `overture_panel` - the card's datasets then give only the borders between the units, and the
    ``reefs`` of a bank give way to the card's share of Overture's. None otherwise.

    ``panel_rings`` applies the panel-ring rules (`contour_shapes`'s ``enclosure`` and ``water``) where
    the caller passes ``panel_rings=True`` for the card; False leaves the plain contours.

    ``reefs``, lon/lat polygons, is a bank's reef, drawn under the region in `REEF_STYLE`; None where the
    card has none to draw.

    ``overlays`` and ``border_lines`` are drawn here as on the main map, for a card that draws disputed
    ground; None otherwise.

    ``panel_water``, where given, is a reader ``(lon/lat bbox) -> polygons`` that replaces
    Natural Earth's lakes in this panel and nowhere else: for a panel that zooms in far enough
    for 1:10m lakes to be visibly wrong. Everything else the panel draws is unchanged.
    """
    panel_px = max(1.0, rect[2] * fig.get_size_inches()[0] * spec.dpi)
    subject, crs, extent = subject_crs_extent

    ax = _panel_axes(fig, rect, extent, spec)
    tolerance = spec.simplify_px * (extent[2] - extent[0]) / panel_px
    reach = detail_reach(subject, extent)
    water = _panel_water(subject_crs_extent, panel_px, lakes, panel_water, spec)
    drawn_from_overture = None
    if panel_zoom is not None and panel_zoom.overture:
        drawn_from_overture = overture_panel(geometry, context_layers, crs, extent, panel_px, reach,
                                             panel_zoom, spec)
        context_layers = drawn_from_overture.layers
        _draw_reefs(ax, drawn_from_overture.other_reefs, tolerance, NEUTRAL_REEF_STYLE, 0.9, spec)
    disputed = overlays is not None or border_lines is not None
    mpp = (extent[2] - extent[0]) / panel_px
    shown_overlays = overlays_on_canvas(overlays, crs, extent, mpp, spec) if disputed else []
    shown_lines = lines_on_canvas(border_lines, crs, extent, mpp, spec) if disputed else []
    land: list | None = [] if shown_overlays else None
    own_land: list | None = [] if shown_lines else None
    _draw_panel_context(
        ax, context_layers, crs, reach, tolerance, spec, extent, water,
        (extent[2] - extent[0]) / panel_px, lake_borders=True,
        sea=lambda: sea_on(context_layers, own_zone, crs, extent, reach), by_role=True,
        erase=_erase_strip(shown_lines, mpp), collect=land, own=own_land,
    )

    if drawn_from_overture is not None:
        region = gpd.GeoSeries([drawn_from_overture.subject], crs=crs)
    else:
        region = project_healed(gpd.GeoSeries([geometry], crs=WGS84), crs, spec)
    unpunched = region.iloc[0]
    own_water = region.intersection(water) if water is not None else None
    if own_water is not None:
        own_water = own_water[~own_water.is_empty & ~own_water.isna()]
        own_water = own_water if len(own_water) else None
    if own_water is not None:
        own_water = panel_own_water(own_water, code, own_water_cards)
    lake_edges = borders_in_water(region, water)
    lake_edges = panel_lake_edges(lake_edges, code, lake_edge_cards)
    region = punch(region, water)
    if own_water is not None:
        own_water.plot(ax=ax, facecolor=spec.eez_fill, edgecolor="none",
                       alpha=spec.eez_alpha, zorder=4)
    if drawn_from_overture is not None:
        _draw_reefs(ax, drawn_from_overture.own_reefs, tolerance, REEF_STYLE, 4.5, spec)
    elif reefs is not None:
        reef = project_healed(gpd.GeoSeries([reefs], crs=WGS84), crs, spec).intersection(box(*extent))
        reef = reef[~reef.is_empty & ~reef.isna()]
        if len(reef):
            fill, alpha, edge, width = REEF_STYLE
            reef.simplify(tolerance).plot(ax=ax, facecolor=fill, alpha=alpha, edgecolor="none", zorder=4.5)
            reef.simplify(tolerance).boundary.plot(ax=ax, color=edge, linewidth=width * 72.0 / spec.dpi,
                                                   zorder=4.6)
    region.simplify(tolerance).plot(
        ax=ax,
        facecolor=spec.highlight_fill,
        edgecolor=spec.highlight_edge,
        linewidth=spec.highlight_linewidth,
        zorder=5,
    )
    _draw_ice_shelves(ax, ice_shelves, crs, extent, tolerance, spec, 5.5, water)
    if lake_edges is not None:
        lake_edges.plot(ax=ax, color=spec.highlight_edge,
                        linewidth=spec.highlight_linewidth, zorder=6)
    _contour_small_parts(ax, region.iloc[0], crs, extent, panel_px, spec,
                         unpunched if panel_rings else None, water if panel_rings else None)
    if shown_overlays:
        own_region = list(region.simplify(tolerance).values)
        land.extend(own_region)
        _draw_overlays(ax, shown_overlays, extent, mpp, OVERLAY_ZORDER_PANEL, spec, land, own=own_region)
    if shown_lines:
        _draw_border_lines(ax, shown_lines, LINES_ZORDER_PANEL, spec,
                           own_ground(own_land + [unpunched], shown_overlays), mpp)
    ax.set_xlim(extent[0], extent[2])
    ax.set_ylim(extent[1], extent[3])


def _draw_reefs(ax, reefs, tolerance: float, style: tuple, zorder: float, spec: RenderSpec) -> None:
    """Projected reef polygons in ``style`` (facecolour, alpha, edgecolour, width in output pixels), the
    wash at ``zorder`` and its edge just above; nothing where ``reefs`` is None or empty."""
    if reefs is None or reefs.is_empty:
        return
    shapes = gpd.GeoSeries([reefs]).simplify(tolerance)
    fill, alpha, edge, width = style
    shapes.plot(ax=ax, facecolor=fill, alpha=alpha, edgecolor="none", zorder=zorder)
    shapes.boundary.plot(ax=ax, color=edge, linewidth=width * 72.0 / spec.dpi, zorder=zorder + 0.1)


@dataclass(frozen=True)
class OverturePanel:
    """What a panel drawn from Overture shows, projected to the panel: ``layers`` replace the
    card's land layers (its maritime ones kept), ``subject`` is the card's own share of Overture's
    land, ``own_reefs`` and ``other_reefs`` the reefs split the same way (None where there are none)."""

    layers: list
    subject: BaseGeometry
    own_reefs: BaseGeometry | None
    other_reefs: BaseGeometry | None


# How a land layer's role is drawn when its rows divide Overture's coast: a parent country is no longer
# a repair for the gaps between two datasets (`backfill`) but the country's land outside its subdivisions.
_OVERTURE_ROLE = {PARENT: SIBLINGS, ANON_PARENT: WORLD}
# Which unit takes ground two units' polygons both cover: the card, then its peers, its siblings, its
# parent, and foreign land last.
_PARTITION_ORDER = {PEERS: 1, SIBLINGS: 2, PARENT: 3, ANON_PARENT: 4, WORLD: 4}


def panel_partition(units: list, view: tuple, step_m: float, ground: BaseGeometry | None = None) -> list:
    """The panel's ``view`` divided among ``units`` (projected polygons, in priority order): each unit
    takes its own polygon less what an earlier one took, and the ground outside every polygon goes to
    the nearest unit's outline - the Voronoi cells of points sampled every ``step_m`` along each outline.
    ``ground``, where given, limits what is shared beyond the polygons to that ground (`overture_panel`
    gives the land within reach of a polygon); the rest of the view is nobody's. An empty unit takes
    nothing. Deterministic: a point two outlines share is the earlier unit's.
    """
    from shapely import MultiPoint, get_coordinates, segmentize, voronoi_polygons

    frame = box(*view)
    zones: list = []
    taken = GeometryCollection()
    for unit in units:
        mine = GeometryCollection()
        if unit is not None and not unit.is_empty:
            mine = _areal(make_valid(unit.intersection(frame).difference(taken)))
        zones.append(mine)
        if not mine.is_empty:
            taken = _areal(make_valid(union_all([taken, mine])))
    outside = _areal(make_valid(frame.difference(taken)))
    if ground is not None:
        outside = _areal(make_valid(outside.intersection(ground))) if not ground.is_empty \
            else GeometryCollection()
    if outside.is_empty:
        return zones
    # Sampled a little past the view too, so a unit whose outline lies just outside still claims the
    # ground nearest it.
    reach = frame.buffer(8 * step_m, join_style="mitre")
    owner: dict = {}
    for index, unit in enumerate(units):
        if unit is None or unit.is_empty:
            continue
        near = _areal(make_valid(unit.intersection(reach)))
        if near.is_empty:
            continue
        for x, y in get_coordinates(segmentize(near.boundary, step_m)):
            owner.setdefault((float(x), float(y)), index)
    if not owner:
        return zones
    points = sorted(owner)
    extra: dict = {}
    if len(points) == 1:
        extra[owner[points[0]]] = outside
    else:
        # Outlines sampled at an even step are collinear and cocircular by the thousand (a dataset's
        # 4-vertex cay, a straight border), which GEOS's Voronoi diagram does not survive: it returned
        # overlapping cells, or a topology error. Each point is moved by under a hundredth of the step,
        # by a generator seeded with a constant over the sorted points, so the diagram is the same on
        # every run; ``ordered`` keeps cell i the cell of point i.
        jitter = np.random.default_rng(PANEL_PARTITION_SEED).uniform(-1.0, 1.0, (len(points), 2))
        sites = np.asarray(points) + jitter * (PANEL_PARTITION_JITTER * step_m)
        cells = list(voronoi_polygons(MultiPoint(sites), extend_to=reach, ordered=True).geoms)
        mine_cells: dict = {}
        for point, cell in zip(points, cells):
            mine_cells.setdefault(owner[point], []).append(cell)
        for index, owned in mine_cells.items():
            extra[index] = _areal(make_valid(union_all(owned).intersection(outside)))
    out = []
    for index, zone in enumerate(zones):
        more = extra.get(index)
        if more is not None and not more.is_empty:
            zone = _areal(make_valid(union_all([zone, more]))) if not zone.is_empty else more
        out.append(zone)
    return out


def _encloses(ring: BaseGeometry, centre: Point) -> float:
    """The share of `ATOLL_RAYS` directions out of ``centre`` in which a ray meets ``ring``."""
    from shapely.geometry import LineString

    minx, miny, maxx, maxy = ring.bounds
    far = 2.0 * max(maxx - minx, maxy - miny, 1.0)
    hits = 0
    for k in range(ATOLL_RAYS):
        angle = 2.0 * math.pi * k / ATOLL_RAYS
        ray = LineString([(centre.x, centre.y), (centre.x + far * math.cos(angle), centre.y + far * math.sin(angle))])
        hits += bool(ray.intersects(ring))
    return hits / ATOLL_RAYS


def atolls(reefs: list) -> list:
    """The atolls among projected reef polygons, by geometry alone: ``[(ring, extent)]``
    for each connected piece of the reefs that is a ring round a lagoon, ``extent`` the ground the atoll
    holds. A piece is an atoll where **its largest hole is at least `ATOLL_LAGOON_MIN_SHARE` of its filled
    outline** (a closed ring, the extent its outline filled), or where **it fills at most
    `ATOLL_RING_MAX_FILL` of its convex hull and encloses it** - a ray from the hull's centre meets it in
    at least `ATOLL_ENCLOSE_MIN_SHARE` of `ATOLL_RAYS` directions, the centre lying outside the reef (an
    open ring with a pass or two in it, such as Ujae's; the extent its convex hull). A reef band or a crescent
    is neither. Never by name."""
    from shapely.geometry import Polygon

    if not reefs:
        return []
    merged = _areal(make_valid(union_all(reefs)))
    out = []
    for ring in getattr(merged, "geoms", [merged]):
        if ring.is_empty or ring.geom_type != "Polygon" or ring.area <= 0:
            continue
        filled = Polygon(ring.exterior)
        lagoon = max((Polygon(h).area for h in ring.interiors), default=0.0)
        if filled.area > 0 and lagoon >= ATOLL_LAGOON_MIN_SHARE * filled.area:
            out.append((ring, filled))
            continue
        hull = ring.convex_hull
        if hull.area <= 0 or ring.area > ATOLL_RING_MAX_FILL * hull.area:
            continue
        centre = hull.centroid
        if not ring.contains(centre) and _encloses(ring, centre) >= ATOLL_ENCLOSE_MIN_SHARE:
            out.append((ring, hull))
    return out


def overture_panel(geometry: BaseGeometry, context_layers: list, crs: str, extent: tuple, panel_px: float,
                   reach: tuple, zoom: "PanelZoom", spec: RenderSpec) -> OverturePanel:
    """A deeper panel's land, outline and reefs from Overture.

    Overture's coast (``zoom.coast``) in the panel is divided among the units the card's datasets draw
    there - the card first, then each land row of ``context_layers`` - by `panel_partition`: the datasets
    give the borders between units, Overture every coast. Land outside every polygon is a unit's only
    within `OVERTURE_UNIT_REACH_M` of one; land farther from every polygon - an islet the datasets leave
    out - is nobody's, drawn as plain country land. A reef (``zoom.reefs``) is the card's where it touches
    the card's land and no other land, else neutral. **Raises** where Overture has no land in the card's
    share: asking for Overture on a card whose island Overture lacks is an error, and drawing the dataset's
    outline instead would mix the two coasts.
    """
    from shapely import clip_by_rect

    metres_per_px = (extent[2] - extent[0]) / max(panel_px, 1.0)
    pad = PANEL_WATER_CLIP_PAD_PX * metres_per_px
    view = (extent[0] - pad, extent[1] - pad, extent[2] + pad, extent[3] + pad)
    bbox = _lonlat_bounds(view, crs)

    def read(reader):
        """The reader's polygons in the view, projected and clipped, one per polygon read."""
        shapes = [g for g in reader(bbox) if g is not None and not g.is_empty]
        if not shapes:
            return []
        projected = gpd.GeoSeries(shapes, crs=WGS84).to_crs(crs).make_valid()
        clipped = [_areal(make_valid(clip_by_rect(g, *view))) for g in projected.values]
        return [g for g in clipped if not g.is_empty]

    coast_parts = read(zoom.coast)
    coast = _areal(make_valid(union_all(coast_parts))) if coast_parts else GeometryCollection()
    # Kept polygon by polygon: a reef is judged by whether it touches the card's land itself, not by
    # whether some reef it abuts does.
    reefs = read(zoom.reefs) if zoom.reefs is not None else []

    units = [project_healed(gpd.GeoSeries([geometry], crs=WGS84), crs, spec).iloc[0]]
    roles: list = [None]
    kept, rows = [], []
    for order, layer in enumerate(context_layers):
        if layer.role not in LAND_ROLES:
            kept.append(layer)
            continue
        selected = within_arc(layer.frame, *reach)
        if selected.empty:
            continue
        projected = project_healed(selected, crs, spec)
        projected = projected[~projected.geometry.isna() & ~projected.geometry.is_empty]
        projected = projected[projected.intersects(box(*view))]
        for geom in projected.geometry.values:
            rows.append((_PARTITION_ORDER.get(layer.role, 4), order, len(rows), layer.role, geom))
    for _rank, _order, _n, role, geom in sorted(rows, key=lambda r: r[:3]):
        units.append(make_valid(geom))
        roles.append(_OVERTURE_ROLE.get(role, role))
    # Land outside every polygon is a unit's only within `OVERTURE_UNIT_REACH_M` of one - the coasts'
    # mismatch - and then the nearest's; a piece of land farther from all is nobody's.
    covered = union_all([u for u in units if not u.is_empty]) if any(not u.is_empty for u in units) \
        else GeometryCollection()
    leftover = _areal(make_valid(coast.difference(covered))) if not coast.is_empty else GeometryCollection()
    near, far = [], []
    for piece in getattr(leftover, "geoms", [leftover]):
        if piece.is_empty:
            continue
        reached = not covered.is_empty and piece.distance(covered) <= OVERTURE_UNIT_REACH_M
        (near if reached else far).append(piece)
    zones = panel_partition(units, view, PANEL_PARTITION_STEP_PX * metres_per_px,
                            ground=union_all(near) if near else GeometryCollection())

    def share(shape, zone):
        if shape.is_empty or zone.is_empty:
            return GeometryCollection()
        return _areal(make_valid(shape.intersection(zone)))

    subject = share(coast, zones[0])
    if subject.is_empty:
        raise ValueError("Overture's coast has no land in the card's share of its panel: "
                         "this panel would draw nothing of the card")
    # Land that is nobody's but lies on the card's own atoll is the card's, such as the islets round Ujae's lagoon.
    lagoons = [extent for ring, extent in atolls(reefs) if ring.distance(subject) <= OVERTURE_REEF_TOUCH_M]
    if lagoons and far:
        atoll = union_all(lagoons)
        on_atoll = [piece for piece in far if piece.intersects(atoll)]
        if on_atoll:
            far = [piece for piece in far if not piece.intersects(atoll)]
            subject = _areal(make_valid(union_all([subject, *on_atoll])))
    by_role: dict = {}
    others = []
    for zone, role in zip(zones[1:], roles[1:]):
        piece = share(coast, zone)
        if not piece.is_empty:
            by_role.setdefault(role, []).append(piece)
            others.append(piece)
    # Every other unit's land - a sibling's, a peer's, the parent's, a foreign country's - within the reach;
    # land that is nobody's is not in it.
    others_land = _areal(make_valid(union_all(others))) if others else GeometryCollection()
    if far:
        # Nobody's: plain country land, the sibling fill, attributed to no unit.
        by_role.setdefault(SIBLINGS, []).append(_areal(make_valid(union_all(far))))
    layers = list(kept)
    for role in (WORLD, PEERS, SIBLINGS):
        if role in by_role:
            frame = gpd.GeoDataFrame(geometry=by_role[role], crs=crs).to_crs(WGS84)
            layers.append(ContextLayer(frame=frame, role=role))
    # A reef - each polygon Overture draws - is the card's where it touches the card's land and no other
    # land: no other unit's, and none that is nobody's; every other reef is neutral,
    # whole, less what an own reef already covers.
    nobodys = _areal(make_valid(union_all(far))) if far else GeometryCollection()
    own, other = [], []
    for piece in reefs:
        mine = (piece.distance(subject) <= OVERTURE_REEF_TOUCH_M
                and (others_land.is_empty or piece.distance(others_land) > OVERTURE_REEF_TOUCH_M)
                and (nobodys.is_empty or piece.distance(nobodys) > OVERTURE_REEF_TOUCH_M))
        (own if mine else other).append(piece)
    own_reefs = _areal(make_valid(union_all(own))) if own else GeometryCollection()
    other_reefs = _areal(make_valid(union_all(other))) if other else GeometryCollection()
    if not own_reefs.is_empty and not other_reefs.is_empty:
        other_reefs = _areal(make_valid(other_reefs.difference(own_reefs)))
    return OverturePanel(
        layers=layers, subject=subject,
        own_reefs=None if own_reefs.is_empty else own_reefs,
        other_reefs=None if other_reefs.is_empty else other_reefs,
    )


def _readable_outlines(enclosure: BaseGeometry, metres_per_px: float, spec: RenderSpec):
    """The filled outlines of ``enclosure``'s parts that render at least ``detail_contour_min_px``
    across, prepared for containment tests; None where it has none."""
    from shapely import prepare
    from shapely.geometry import Polygon

    filled = []
    for part in getattr(enclosure, "geoms", [enclosure]):
        if part.is_empty or part.geom_type != "Polygon":
            continue
        minx, miny, maxx, maxy = part.bounds
        if max(maxx - minx, maxy - miny) / metres_per_px >= spec.detail_contour_min_px:
            filled.append(Polygon(part.exterior))
    if not filled:
        return None
    merged = union_all(filled)
    prepare(merged)
    return merged


def ring_fits_in_water(ring: BaseGeometry, water: BaseGeometry | None, metres_per_px: float,
                       spec: RenderSpec) -> bool:
    """Whether an island's contour, drawn in the card's own lake, lies wholly in open water: its line,
    widened by the ring's line width at this panel's scale, within the panel's water polygon - so it crosses
    and touches no shore, the shore of another island included."""
    if water is None or water.is_empty or ring.is_empty:
        return False
    band = ring.boundary.buffer(_ring_line_m(metres_per_px, spec))
    return bool(water.contains(band))


def _ring_line_m(metres_per_px: float, spec: RenderSpec) -> float:
    """A ring's line width, in metres at this panel's scale."""
    return spec.highlight_ring_linewidth * spec.dpi / 72.0 * metres_per_px


def _merge_close_rings(contours: list, metres_per_px: float, spec: RenderSpec) -> list:
    """The ``merge`` rule: rings whose drawn lines would overlap - closer than twice the line
    width - joined into one by closing over the gap. A ring that meets no other is returned exactly."""
    merged = union_all(contours)
    rings = list(getattr(merged, "geoms", [merged]))
    if len(rings) < 2:
        return rings
    width = _ring_line_m(metres_per_px, spec)
    grown = union_all([r.buffer(width) for r in rings])
    out = []
    for group in getattr(grown, "geoms", [grown]):
        members = [r for r in rings if group.intersects(r)]
        if len(members) == 1:
            out.extend(members)
        else:
            out.append(_areal(make_valid(union_all([group.buffer(-width), *members]))))
    return out


def contour_shapes(
    projected: BaseGeometry, metres_per_px: float, spec: RenderSpec,
    enclosure: BaseGeometry | None = None, water: BaseGeometry | None = None,
    rules: tuple = PANEL_RING_RULES,
) -> list[BaseGeometry]:
    """Outlines traced at a fixed distance out from each island too small to read.

    Atolls such as Tuvalu's are sub-pixel at any framing that holds them all, and drawing
    them alone leaves an empty panel. Offsetting each island's own outline keeps its form - a
    long atoll traces long - where a fixed circle said only "here". Overlapping contours
    are merged, so neighbours share one enclosing outline rather than drawing crossing
    arcs through each other. True specks are skipped, or a country with a hundred islets
    becomes a hundred contours.

    ``enclosure`` is the region as its dataset draws it, before the panel punched its lakes,
    given where the caller applies the panel-ring rules to the card: it switches on the
    ``rules`` (all of `PANEL_RING_RULES` unless the caller asks for fewer) - ``lake``: a part
    inside the filled outline of one of its readable parts is an island in the card's own water,
    ringed only where its ring fits in ``water``, the panel's projected water (`ring_fits_in_water`);
    ``near``: a part within one ring-width of a readable part of ``projected`` is not ringed;
    ``merge``: rings whose lines would overlap are joined (`_merge_close_rings`). None contours every
    small part plainly.
    """
    parts = list(getattr(projected, "geoms", [projected]))
    total = sum(p.area for p in parts)
    if not parts or total <= 0:
        return []

    offset = spec.detail_contour_px * metres_per_px
    ruled = enclosure is not None
    inside = _readable_outlines(enclosure, metres_per_px, spec) if ruled and "lake" in rules else None
    readable = None
    if ruled and "near" in rules:
        shapes = [p for p in parts if _span_px(p, metres_per_px) >= spec.detail_contour_min_px]
        readable = union_all(shapes) if shapes else None
    contours = []
    for part in parts:
        if part.area < spec.detail_contour_part_min_share * total:
            continue
        if _span_px(part, metres_per_px) >= spec.detail_contour_min_px:
            continue
        ring = part.buffer(offset)
        if inside is not None and inside.contains(part.representative_point()):
            if not ring_fits_in_water(ring, water, metres_per_px, spec):
                continue
        if readable is not None and part.distance(readable) <= offset:
            continue
        contours.append(ring)
    if not contours:
        return []
    if ruled and "merge" in rules:
        return _merge_close_rings(contours, metres_per_px, spec)
    merged = union_all(contours)
    return list(getattr(merged, "geoms", [merged]))


def _span_px(part: BaseGeometry, metres_per_px: float) -> float:
    minx, miny, maxx, maxy = part.bounds
    return max(maxx - minx, maxy - miny) / metres_per_px


def _contour_small_parts(
    ax, projected: BaseGeometry, crs: str, extent, panel_px: float, spec: RenderSpec,
    enclosure: BaseGeometry | None = None, water: BaseGeometry | None = None,
) -> None:
    metres_per_px = (extent[2] - extent[0]) / max(panel_px, 1.0)
    shapes = contour_shapes(projected, metres_per_px, spec, enclosure, water)
    if not shapes:
        return
    gpd.GeoSeries(shapes, crs=crs).plot(
        ax=ax,
        facecolor="none",
        edgecolor=spec.highlight_ring_color,
        linewidth=spec.highlight_ring_linewidth,
        zorder=6,
    )


def _anonymise(layer: "ContextLayer") -> "ContextLayer":
    """A parent country reduced to one unlabelled shape, for a card that must not name it."""
    if layer.role == PARENT:
        return ContextLayer(frame=layer.frame, role=ANON_PARENT)
    if layer.role != SIBLINGS or layer.frame.empty:
        return layer
    dissolved = gpd.GeoDataFrame(
        geometry=[union_all(list(layer.frame.geometry.make_valid()))], crs=layer.frame.crs
    )
    return ContextLayer(frame=dissolved, role=WORLD)


def choose_frame(
    geometry: BaseGeometry,
    frame_geometry: BaseGeometry | None,
    spec: RenderSpec = DEFAULT_SPEC,
    ungrounded: BaseGeometry | None = None,
) -> tuple[BaseGeometry, bool]:
    """Decide what the canvas is framed on.

    Ordinarily the parent country's mainland (for a subdivision) or the region's own
    mainland (for a country). The exception that matters: an overseas subdivision is not
    *in* its parent's mainland - framing French Guiana on metropolitan France would put
    the highlighted region off-canvas entirely - so such a region is framed on itself.
    Overseas means more than `OVERSEAS_MIN_KM` from the parent's mainland (`is_overseas`);
    a region nearer than that which the parent's frame leaves out is framed on the frame and
    itself (`near_frame`).

    Returns the frame and whether it fell back that way. A card framed on itself cannot
    show its parent at all, which is worth knowing: the Canaries drawn off Africa give a
    learner no way to reach "Spain".

    A card framed on its own region frames every significant part within
    `FRAME_WHOLE_SPAN_KM`; a parent's frame does not, since every sibling shares it -
    Mauritius's districts would be framed across 1,100 km of ocean for Agalega's sake.

    ``ungrounded`` is ground drawn as land that the overseas distance does not count, such as
    Antarctica's ice shelves: framing counts grounded land. The distance is measured to the
    parent's grounded frame (`overseas_frame`); the canvas is still framed on ``candidate``.
    """
    base = frame_geometry if frame_geometry is not None else geometry
    if not spec.frame_primary_cluster:
        return base, False

    if frame_geometry is None:
        return primary_frame(geometry, spec, FRAME_WHOLE_SPAN_KM), False
    candidate = primary_frame(base, spec)
    if is_overseas(geometry, overseas_frame(base, spec, ungrounded, candidate)):
        return primary_frame(geometry, spec, FRAME_WHOLE_SPAN_KM), True
    return near_frame(geometry, candidate), False


def boxes_and_shapes_meet(a: BaseGeometry, b: BaseGeometry) -> bool:
    """Whether two lon/lat geometries meet, their boxes compared first: every frame but the few on
    Antarctica stops there."""
    ax0, ay0, ax1, ay1 = a.bounds
    bx0, by0, bx1, by1 = b.bounds
    if ax0 > bx1 or bx0 > ax1 or ay0 > by1 or by0 > ay1:
        return False
    return bool(a.intersects(b))


def grounded(geometry: BaseGeometry, ungrounded: BaseGeometry | None) -> BaseGeometry:
    """``geometry`` less ``ungrounded`` - ground drawn as land that a framing distance does not count,
    such as Antarctica's ice shelves: framing counts grounded land - as polygons; ``geometry`` itself
    where the two do not meet, or where nothing grounded would be left."""
    if (ungrounded is None or ungrounded.is_empty or geometry is None
            or not boxes_and_shapes_meet(geometry, ungrounded)):
        return geometry
    rest = make_valid(geometry.difference(ungrounded))
    polygons = [p for p in shapely_get_parts(rest) if p.geom_type == "Polygon" and not p.is_empty]
    if not polygons:
        return geometry
    return polygons[0] if len(polygons) == 1 else MultiPolygon(polygons)


def overseas_frame(base: BaseGeometry, spec: RenderSpec = DEFAULT_SPEC,
                   ungrounded: BaseGeometry | None = None,
                   candidate: BaseGeometry | None = None) -> BaseGeometry:
    """The mainland a region's overseas distance is measured to: the parent's primary frame
    (``candidate``, `primary_frame` of ``base``), and where ``ungrounded`` meets it, the primary frame
    of the parent's grounded land instead (`grounded`) - the cluster and size rules taken on what is
    grounded, so ice shelves drawn as land do not pull a frame out to a nearby island. Peter I Island,
    for example, is 387 km from the nearest shelf front (and from a grounded island a shelf would tie
    into the frame) but 416 km from this frame. Every frame no shelf meets is returned unchanged."""
    candidate = primary_frame(base, spec) if candidate is None else candidate
    if ungrounded is None or ungrounded.is_empty or not boxes_and_shapes_meet(candidate, ungrounded):
        return candidate
    land = grounded(base, ungrounded)
    return candidate if land is base else primary_frame(land, spec)


def mainland_distance_km(geometry: BaseGeometry, frame: BaseGeometry,
                         within_km: float | None = None) -> float:
    """How far a region lies from its parent's mainland, in kilometres.

    The mainland is the parent's primary frame (`primary_frame`) less the region's own parts - a
    part at least `OWN_PART_MIN_SHARE` inside the region, never the frame's largest - so an island
    unit is measured to the rest of its country, whether or not the cluster rule counted its
    island in. Zero where the region touches that mainland, which settles nearly every card
    without projecting anything. Otherwise measured in a projection centred on the region.

    With ``within_km`` only the mainland within that reach is measured, cut to a lon/lat window
    that holds every point that near (and a margin), and anything beyond it is ``inf``: the
    question `is_overseas` asks, answered without projecting Russia for Sakhalin's sake.
    Nothing here knows a name or the parent's size."""
    parts = _parts(frame)
    if not parts:
        return 0.0
    region = make_valid(geometry)
    areas = [p.area for p in parts]       # lon/lat areas: only ranks and same-part ratios are taken
    largest = max(range(len(parts)), key=lambda i: areas[i])
    if parts[largest].intersects(region):
        return 0.0                        # on the mainland itself: every mainland card stops here
    rest = []
    for i, part in enumerate(parts):
        if i != largest and areas[i] > 0 and part.intersects(region):
            if make_valid(part).intersection(region).area >= OWN_PART_MIN_SHARE * areas[i]:
                continue                  # the region's own island, not mainland
        rest.append(part)
    if any(part.intersects(region) for part in rest):
        return 0.0
    if within_km is not None:
        windows = _reach_windows(region.bounds, within_km)
        rest = [piece for part in rest for window in windows
                if part.intersects(window) for piece in [make_valid(part.intersection(window))]
                if not piece.is_empty]
        if not rest:
            return math.inf
    crs = projection_for(region)
    try:
        projected = gpd.GeoSeries([region, *rest], crs=WGS84).to_crs(crs).make_valid()
        distance = float(projected.iloc[0].distance(union_all(list(projected.iloc[1:])))) / 1000.0
    except Exception:  # noqa: BLE001 - a projection that fails is a region on the far side
        return math.inf
    if not math.isfinite(distance) or (within_km is not None and distance > within_km):
        return math.inf
    return distance


def _reach_windows(bounds: tuple[float, float, float, float], km: float) -> list:
    """Lon/lat boxes that together hold every point within ``km`` of a box, with a tenth's margin:
    a degree of latitude is never under 110 km, a degree of longitude never under that times the
    cosine of the window's highest latitude. Split at the antimeridian, so a region by it reaches
    the parts on its far side."""
    minx, miny, maxx, maxy = bounds
    dlat = 1.1 * km / 110.0
    south, north = max(-90.0, miny - dlat), min(90.0, maxy + dlat)
    pole = max(abs(south), abs(north))
    cos = math.cos(math.radians(pole)) if pole < 89.0 else 0.0
    dlon = 360.0 if cos <= 0.0 else min(360.0, 1.1 * km / (110.0 * cos))
    if dlon >= 180.0:
        return [box(-180.0, south, 180.0, north)]
    west, east = minx - dlon, maxx + dlon
    windows = [box(max(west, -180.0), south, min(east, 180.0), north)]
    if west < -180.0:
        windows.append(box(west + 360.0, south, 180.0, north))
    if east > 180.0:
        windows.append(box(-180.0, south, east - 360.0, north))
    return windows


def is_overseas(geometry: BaseGeometry, frame: BaseGeometry) -> bool:
    """Whether a region is framed on itself rather than its parent's frame: more than
    `OVERSEAS_MIN_KM` from the parent's mainland (`mainland_distance_km`)."""
    return mainland_distance_km(geometry, frame, within_km=OVERSEAS_MIN_KM) > OVERSEAS_MIN_KM


def near_frame(geometry: BaseGeometry, frame: BaseGeometry) -> BaseGeometry:
    """The frame a region that is not overseas is drawn in: its parent's frame, and where that frame
    neither touches the region nor holds it within its box, the frame with the region. Prince Edward
    Island, for example, lies inside Canada's box, so its card shares its siblings' canvas."""
    if frame.intersects(geometry):
        return frame
    fb, gb = frame.bounds, geometry.bounds
    if fb[0] <= gb[0] and fb[1] <= gb[1] and gb[2] <= fb[2] and gb[3] <= fb[3]:
        return frame
    return make_valid(union_all([frame, geometry]))


def wants_water_padding(land_bounds, extent, spec: RenderSpec = DEFAULT_SPEC) -> bool:
    """Whether tinted waters should be given room of their own.

    They should when the region leaves room to crowd - padding computed from the land
    alone is then filled by the tint, and the card reads as cramped. They should not when
    the region already spans its canvas: making space for generic 200 nm arcs would draw
    its land a quarter smaller (Mexico, for example), a poor trade when the land is what
    the card asks about.
    """
    span = max(
        (land_bounds[2] - land_bounds[0]) / max(extent[2] - extent[0], 1e-9),
        (land_bounds[3] - land_bounds[1]) / max(extent[3] - extent[1], 1e-9),
    )
    return span < spec.eez_pad_max_land_span


def borders_in_water(shapes, water):
    """The parts of a land boundary that fall inside a lake.

    Punching a lake out of every land layer also erases the borders that genuinely run
    through it - Lake Victoria's three-way split, the Great Lakes' - because each
    country's slice goes with the lake. Drawing those segments back keeps a lake looking
    like the ocean does: unfilled, but carrying the lines that cross it.
    """
    if water is None:
        return None
    lines = shapes.boundary.intersection(water)
    lines = lines[~lines.is_empty & ~lines.isna()]
    return lines if len(lines) else None


def hairline(shapes, metres_per_px: float, spec: RenderSpec = DEFAULT_SPEC):
    """Only the parts of a shape that are seam-thin at this scale.

    Half-width is area over half the perimeter, which is exact for a long thin wedge and
    close enough for anything else. A seam stays a seam at every zoom; a coarse coastline
    does not, which is the whole distinction being drawn here.
    """
    limit = spec.backfill_max_px * metres_per_px
    kept = []
    for shape in shapes:
        for part in getattr(shape, "geoms", [shape]):
            if part.is_empty or not part.length:
                continue
            if 2 * part.area / part.length <= limit:
                kept.append(part)
    return kept


def backfill(shapes, metres_per_px: float, sea=None, spec: RenderSpec = DEFAULT_SPEC):
    """The parts of the parent country's gap worth drawing as land.

    The width test in :func:`hairline` exists for one case: a coarser coastline in the
    country's outline sticking out beside the region as a grey crescent (Tuvalu's, say), a
    coastal gap that is really sea. Applied to every piece, it would also drop a piece along a
    *land* border once a detail panel zooms in far enough to make it wide, leaving a white
    sliver of "water" on the border (Bungoma's with Uganda, for example).

    So the test is kept only where its reason holds: **a piece touching the sea is held to
    it, and any other piece is land and is drawn whatever its width.** With no sea to test
    against - no EEZ given - every piece is held to it. Lakes are not this function's
    concern: the caller punches them afterwards.
    """
    if sea is None:
        return hairline(shapes, metres_per_px, spec)
    inland = sea.is_empty                    # an EEZ is configured and none of it is here
    limit = spec.backfill_max_px * metres_per_px
    kept = []
    for shape in shapes:
        for part in getattr(shape, "geoms", [shape]):
            if part.is_empty or not part.length:
                continue
            thin = 2 * part.area / part.length <= limit
            if inland or thin or part.distance(sea) > metres_per_px:
                kept.append(part)
    return kept


def sea_on(context_layers, own_zone, crs: str, extent, reach=None):
    """The sea on one canvas, projected and clipped: every maritime zone the context holds,
    plus the card's own zone. **None only when no EEZ is given**; a canvas with no sea on it
    is an EMPTY geometry, not None. Collapsing the two would send every inland panel - the
    very panels this exists for - back to the plain width test of :func:`backfill`.

    **The own zone must be added.** An island nation's subdivisions are drawn with the nation's
    whole zone as their tint, and a zone drawn as the tint is not among the context's EEZ
    layers. Without it an island nation's own sea would be missing here - and its coastal
    crescent is the one case the width test exists for.

    **A collection of the clipped zones, not their union, and asked for only where it is
    read.** :func:`backfill` is its one reader, and asks only ``is_empty`` and ``distance``,
    which are the same for the pieces as for their union (the distance to a union is the
    least distance to its members). A union would be the cost: on a wide locator it joins
    every zone in view, for canvases that mostly draw no parent gap and never look. So the
    panels pass this as a function, called at the first backfill layer.
    """
    if own_zone is None and not any(layer.role == EEZ_BORDERS for layer in context_layers):
        return None
    parts = []
    for layer in context_layers:
        if layer.role != EEZ_BORDERS or layer.frame.empty:
            continue
        frame = within_arc(layer.frame, *reach) if reach else layer.frame
        if frame.empty:
            continue
        projected = frame.to_crs(crs)
        projected = projected[~projected.geometry.isna() & ~projected.geometry.is_empty]
        projected = projected[projected.intersects(box(*extent))]
        parts.extend(projected.geometry.make_valid().values)
    if own_zone is not None:
        own = gpd.GeoSeries([own_zone], crs=WGS84).to_crs(crs).make_valid()
        parts.extend(own[~own.is_empty].values)
    clip = box(*extent)
    pieces = (part.intersection(clip) for part in parts)
    return GeometryCollection([piece for piece in pieces if not piece.is_empty])


def water_mask(
    lakes, extent: tuple[float, float, float, float], crs: str, metres_per_px: float,
    spec: RenderSpec = DEFAULT_SPEC,
):
    """The inland water worth drawing on this canvas, projected and unioned.

    Sized in pixels rather than in km, so the same rule holds from a 200 km province to
    an 8000 km country: a lake is drawn when it is at least ``lake_min_px`` across.
    """
    if lakes is None or len(lakes) == 0 or spec.lake_min_px <= 0:
        return None
    projected = lakes.to_crs(crs)
    projected = projected.set_geometry(projected.geometry.make_valid())
    projected = projected[~projected.geometry.isna() & ~projected.geometry.is_empty]
    projected = projected[projected.intersects(box(*extent))]
    if projected.empty:
        return None
    # Measured in the card's own equal-area projection, so the threshold means the same
    # thing at every latitude - no second area column to keep in step with the geometry.
    floor = (spec.lake_min_px * metres_per_px) ** 2
    projected = projected[projected.geometry.area >= floor]
    if projected.empty:
        return None
    if ADDED_WATER_COLUMN in projected.columns:
        # Rows the caller marks as added lakes come from a finer source, with a shoreline a hundred to
        # a thousand times a generalised one (a large reservoir can be a million vertices or thousands
        # of islands), and everything the card does with the mask afterwards - its own share, the
        # borders across it, the punch - pays for every one. So, once each has passed the lake rule
        # on its whole area, it is drawn to this canvas's pixel: islands under a pixel go and the
        # shore is simplified to a fraction of one. Without the column the mask is left as it is.
        added = projected[ADDED_WATER_COLUMN].fillna(False).astype(bool)
        if added.any():
            projected = projected.copy()
            projected.loc[added, "geometry"] = [
                to_pixel(g, metres_per_px) for g in projected.geometry[added].values]
    merged = union_all(projected.geometry.values)
    return None if merged.is_empty else merged


# Added lakes, drawn to the canvas's pixel (`water_mask`). Module constants rather than RenderSpec
# fields, for the reason the panel's water constants are: they matter only to the cards the caller
# gives added lakes, so they belong in those cards' cache keys, not in every map's.
ADDED_WATER_COLUMN = "overture_added"   # the lakes frame's marker on the rows the caller adds
ADDED_WATER_SIMPLIFY_PX = 0.25          # the shore is simplified to this fraction of a pixel
ADDED_WATER_MIN_HOLE_PX = 1.0           # an island smaller than this many pixels square is water


def lake_opened(geom, metres_per_px: float):
    """An added lake as `LAKE_OPEN_ALGORITHM_VERSION` draws it on a listed card: its opening at `LAKE_OPEN_PX` where the
    arms that drops hold at least `LAKE_OPEN_MIN_SHARE` of it (None where nothing is left), else the lake as given."""
    if geom is None or geom.is_empty or geom.area <= 0:
        return geom
    r = LAKE_OPEN_PX * metres_per_px
    opened = make_valid(make_valid(geom.buffer(-r).buffer(r)).intersection(geom))
    if (geom.area - opened.area) < LAKE_OPEN_MIN_SHARE * geom.area:
        return geom
    polys = [p for p in getattr(opened, "geoms", [opened]) if p.geom_type == "Polygon" and not p.is_empty]
    if not polys:
        return None
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)


def part_rings(parts: list, metres_per_px: float, width_px: float, height_px: float, marks: list,
               spec: "RenderSpec") -> list:
    """`PART_RINGS_ALGORITHM_VERSION`'s rings: ``[(centre, radius px)]`` for the groups of ``parts`` (the region's
    land on the canvas, projected) too small to read whose centre no mark in ``marks`` (the drawn frame's or ring's
    polygon) covers, parts within `PART_RING_LINK_PX` of each other grouped."""
    parts = [p for p in parts if p is not None and not p.is_empty and p.area > 0]
    if not parts:
        return []
    link = PART_RING_LINK_PX * metres_per_px
    halo = union_all([p.buffer(link / 2.0) for p in parts])
    out = []
    for blob in getattr(halo, "geoms", [halo]):
        members = [p for p in parts if blob.intersects(p)]
        if not members:
            continue
        group = union_all(members)
        minx, miny, maxx, maxy = group.bounds
        centre = ((minx + maxx) / 2.0, (miny + maxy) / 2.0)
        size = VisibleSize(max(maxx - minx, maxy - miny) / metres_per_px, group.area / metres_per_px ** 2, centre)
        if not renders_too_small(size, spec):
            continue
        if any(m is not None and m.covers(Point(centre)) for m in marks):
            continue
        radius = max(spec.highlight_ring_px, size.span_px * spec.highlight_ring_span_factor)
        if radius > spec.highlight_ring_max_fraction * min(width_px, height_px):
            continue
        out.append((centre, radius))
    return sorted(out)


def to_pixel(geom, metres_per_px: float):
    """A projected polygon drawn to a canvas's pixel: interior rings (islands) under
    :data:`ADDED_WATER_MIN_HOLE_PX` pixels square dropped, the rest simplified to
    :data:`ADDED_WATER_SIMPLIFY_PX` of a pixel, the topology kept."""
    from shapely.geometry import MultiPolygon, Polygon

    hole_floor = (ADDED_WATER_MIN_HOLE_PX * metres_per_px) ** 2

    def keep(poly):
        holes = [r for r in poly.interiors if Polygon(r).area >= hole_floor]
        return Polygon(poly.exterior, holes)

    parts = [p for p in getattr(geom, "geoms", [geom]) if p.geom_type == "Polygon"]
    if not parts:
        return geom
    cleaned = MultiPolygon([keep(p) for p in parts]) if len(parts) > 1 else keep(parts[0])
    out = cleaned.simplify(ADDED_WATER_SIMPLIFY_PX * metres_per_px, preserve_topology=True)
    return out if out.is_valid else out.buffer(0)


# Fine-grained water in the detail panel of the cards the caller passes it for. Module constants
# rather than RenderSpec fields, and deliberately: the spec is hashed into *every* map's cache key,
# so a field here would re-render every map for a change that reaches a handful of panels. They
# belong in the cache keys of those cards alone.
PANEL_WATER_ALGORITHM_VERSION = 2   # bump when `panel_water_mask` changes what it draws; a caller's cache key holds it
# How far past the panel a polygon is kept when it is clipped, in panel pixels, so the cut
# along the panel's edge never falls inside the view.
PANEL_WATER_CLIP_PAD_PX = 4.0


def panel_water_mask(
    water, extent: tuple[float, float, float, float], crs: str, metres_per_px: float,
    tolerance: float, spec: RenderSpec = DEFAULT_SPEC,
):
    """Fine-grained inland water for one detail panel, projected, clipped and unioned.

    The same rule as :func:`water_mask`, applied to finer polygons: a polygon is drawn when
    its **whole** area, in the panel's own projection, is at least ``lake_min_px`` squared -
    measured before it is clipped, exactly as the generalised lakes are measured whole. What
    changes is the cost. Such lakes carry 100-400 times a generalised lake's vertices (Lake
    Victoria is 417k), so each polygon is clipped to the panel **before** any overlay, and the
    union is simplified to the panel's pixel tolerance before anything is punched with it: the
    punches and the lake crossings then see a few hundred vertices, not a lake's shoreline.
    """
    if water is None or len(water) == 0 or spec.lake_min_px <= 0:
        return None
    from shapely import clip_by_rect

    projected = water.to_crs(crs)
    projected = projected[~projected.geometry.isna() & ~projected.geometry.is_empty]
    if projected.empty:
        return None
    floor = (spec.lake_min_px * metres_per_px) ** 2
    pad = PANEL_WATER_CLIP_PAD_PX * metres_per_px
    view = (extent[0] - pad, extent[1] - pad, extent[2] + pad, extent[3] + pad)
    # Clipped before anything else touches it: Lake Victoria is 417k vertices, and what falls
    # inside one panel is a small fraction of them.
    kept = []
    for geom in projected.geometry.values:
        if geom.area < floor:
            continue
        clipped = _areal(make_valid(clip_by_rect(geom, *view)))
        if not clipped.is_empty:
            kept.append(clipped)
    if not kept:
        return None
    # Unioned *before* simplifying: a source may split a lake along a border (Skadar,
    # Dojran), and pieces simplified apart leave slivers along the shared edge, which the
    # border drawn back through the water then shows as a row of dots.
    merged = _areal(make_valid(union_all(kept).simplify(tolerance)))
    return None if merged.is_empty else merged


def _lonlat_bounds(extent: tuple[float, float, float, float], crs: str) -> tuple:
    """The lon/lat box around a projected extent, its edges densified so a curved parallel
    cannot bow out of it."""
    outline = box(*extent).segmentize((extent[2] - extent[0]) / 64)
    return tuple(float(v) for v in gpd.GeoSeries([outline], crs=crs).to_crs(WGS84).total_bounds)


def punch(shapes, mask):
    """Land minus water. A shape that is *entirely* water is left alone - some datasets
    model a lake as a region in its own right, and a region we were asked to draw has to
    stay drawable."""
    if mask is None:
        return shapes
    cut = shapes.difference(mask)
    return cut.where(~cut.is_empty, shapes)


# --- disputed areas and border lines ---------------------------------------------------------------


def _parts_near(geometry: BaseGeometry, lon: float, lat: float, reach_km: float) -> list:
    """A lon/lat geometry's parts that come within ``reach_km`` of a point (as `within_arc`, for
    lines as well as polygons): an azimuthal projection smears the far side of the planet across
    the canvas, so nothing beyond the canvas's reach is projected at all."""
    parts = [p for p in shapely_get_parts(geometry) if not p.is_empty]
    if not parts:
        return []
    bounds = pd.DataFrame([p.bounds for p in parts], columns=["minx", "miny", "maxx", "maxy"])
    distance = _bbox_distance_km(bounds, lon, lat)
    return [p for p, d in zip(parts, distance) if d <= reach_km]


def _draw_ice_shelves(ax, shelves, crs: str, extent, tolerance: float, spec: RenderSpec, zorder: float,
                      water=None) -> None:
    """Antarctica's ice shelves washed with `SHELF_TINT` over whatever land was drawn under them -
    the land the caller passes already holds them - on one canvas. ``shelves`` is the shelf part
    alone, in lon/lat; nothing is drawn where it is None or reaches no part of the canvas, so a
    canvas far from Antarctica is drawn exactly as without it."""
    if shelves is None or shelves.is_empty:
        return
    lon, lat, reach = canvas_reach(extent, crs)
    near = _parts_near(shelves, lon, lat, reach)
    if not near:
        return
    shape = project_healed(gpd.GeoSeries([union_all(near)], crs=WGS84), crs, spec)
    shape = shape.intersection(box(*extent))
    shape = shape[~shape.is_empty & ~shape.isna()]
    if not len(shape):
        return
    shape = punch(shape, water).simplify(tolerance)
    colour, alpha = SHELF_TINT
    shape.plot(ax=ax, facecolor=colour, alpha=alpha, edgecolor="none", linewidth=0, zorder=zorder)


def overlays_on_canvas(overlays, crs: str, extent, metres_per_px: float,
                       spec: RenderSpec = DEFAULT_SPEC, paint_out: bool = True) -> list:
    """``[(key, style, projected polygon)]``: the overlays one canvas draws, each clipped to the canvas
    and simplified to its pixel. **An area too small to show meaningfully is left out**: under
    `OVERLAY_MIN_AREA_PX` square pixels, or under `OVERLAY_MIN_WIDTH_PX` wide on average (2 x area / perimeter)
    after a closing by `OVERLAY_WIDTH_CLOSING_PX` - **but its paint-out is not**, since ground that is not the
    card's must never wear the card's fill: a claimed or neutral area the floor leaves out is kept as
    ``style + PAINT_ONLY``, one passing the area floor alone as ``style + BARE_ONLY`` where it is claimed
    (`_draw_overlays`). ``paint_out=False`` gives the floor's list alone: a claim widening a panel
    (`_widen_on_claims`) is one the panel hatches."""
    if not overlays:
        return []
    lon, lat, reach = canvas_reach(extent, crs)
    canvas = box(*extent)
    out = []
    for key, style, geometry in overlays:
        near = _parts_near(geometry, lon, lat, reach)
        if not near:
            continue
        projected = project_healed(gpd.GeoSeries([union_all(near)], crs=WGS84), crs, spec).iloc[0]
        projected = _areal(make_valid(projected.intersection(canvas)))
        if projected.is_empty:
            continue
        projected = _areal(make_valid(projected.simplify(spec.simplify_px * metres_per_px)))
        if projected.is_empty or not projected.length:
            continue
        area_px = projected.area / metres_per_px ** 2
        closing = OVERLAY_WIDTH_CLOSING_PX * metres_per_px
        measured = projected.buffer(closing).buffer(-closing)
        width_px = (2 * measured.area / measured.length / metres_per_px) if measured.length else 0.0
        if style not in OWN_STYLES and (area_px < OVERLAY_MIN_AREA_PX or width_px < OVERLAY_MIN_WIDTH_PX):
            if paint_out and style in ("claimed", "neutral"):
                bare = style == "claimed" and area_px >= OVERLAY_MIN_AREA_PX
                out.append((key, style + (BARE_ONLY if bare else PAINT_ONLY), projected))
            continue
        out.append((key, style, projected))
    return out


def lines_on_canvas(lines, crs: str, extent, metres_per_px: float,
                    spec: RenderSpec = DEFAULT_SPEC) -> list:
    """``[(class, length in pixels, projected lines)]``: the line changes one canvas draws, clipped to
    it, each piece at least `BORDER_LINE_MIN_PX` long. ``lines`` is ``{class: lon/lat lines}``."""
    if not lines:
        return []
    from shapely.geometry import MultiLineString

    lon, lat, reach = canvas_reach(extent, crs)
    canvas = box(*extent)
    out = []
    for name, geometry in lines.items():
        if geometry is None or geometry.is_empty:
            continue
        near = _parts_near(geometry, lon, lat, reach)
        if not near:
            continue
        projected = gpd.GeoSeries(near, crs=WGS84).to_crs(crs).intersection(canvas)
        pieces = [p for g in projected.values if g is not None and not g.is_empty
                  for p in shapely_get_parts(g)
                  if p.geom_type == "LineString" and p.length / metres_per_px >= BORDER_LINE_MIN_PX]
        if not pieces:
            continue
        length = sum(p.length for p in pieces) / metres_per_px
        out.append((name, float(length), MultiLineString([list(p.coords) for p in pieces])))
    return out


def panel_claims(overlays) -> list | None:
    """The overlays that may widen a detail panel's frame: what the card claims and does not hold,
    and the neutral ground (a held area is inside the card already)."""
    claims = [(key, geometry) for key, style, geometry in (overlays or ())
              if style != "held" and style not in OWN_STYLES]
    return claims or None


def _widen_on_claims(subject: BaseGeometry, claims: list, panel_px: float, spec: RenderSpec):
    """The panel's subject with the claims it may take in, or None where it takes in none.

    **A claim widens the detail panel's frame only within `FRAME_WHOLE_SPAN_KM`**: Cyprus, for
    example, takes in the north, while Mauritius does not take in the distant Chagos.
    And only a claim the widened panel then draws - one the floor would leave out is no reason to
    shrink the card's own shape - so a claim failing it is dropped and the frame measured again."""
    crs = projection_for(subject)
    own = gpd.GeoSeries([subject], crs=WGS84).to_crs(crs).make_valid()
    own_bounds = tuple(own.total_bounds)
    kept = []
    for key, geometry in claims:
        projected = gpd.GeoSeries([geometry], crs=WGS84).to_crs(crs).make_valid()
        b = _union_bounds(own_bounds, tuple(projected.total_bounds))
        if max(b[2] - b[0], b[3] - b[1]) <= FRAME_WHOLE_SPAN_KM * 1000.0:
            kept.append((key, geometry))
    while kept:
        widened = union_all([subject, *(g for _, g in kept)])
        wcrs = projection_for(widened)
        extent = _detail_extent(widened, wcrs, spec)
        mpp = (extent[2] - extent[0]) / max(panel_px, 1.0)
        shown = {key for key, _s, _g in overlays_on_canvas(
            [(key, "claimed", g) for key, g in kept], wcrs, extent, mpp, spec, paint_out=False)}
        if len(shown) == len(kept):
            return widened, wcrs, extent
        kept = [(key, g) for key, g in kept if key in shown]
    return None



def add_collection(ax, collection) -> None:
    """`ax.add_collection`, never by matplotlib's single-path shortcut: a collection of one path, one face and one
    edge colour that fits the figure is drawn as a marker (`Collection.draw`), and Agg puts a marker on a pixel
    centre, so the shape lands up to half a pixel off the rest of the map - and off an SVG drawn from the same
    vertices. Two urls fail the shortcut's test and change nothing drawn."""
    collection.set_urls([None, None])
    ax.add_collection(collection, autolim=False)


def _poly_path(geometry: BaseGeometry):
    """A matplotlib path for a (multi)polygon, holes included."""
    from matplotlib.path import Path as MPath

    verts, kinds = [], []
    for p in shapely_get_parts(geometry):
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        for ring in [p.exterior, *p.interiors]:
            c = np.asarray(ring.coords)
            if len(c) < 3:
                continue
            verts.append(c)
            kinds.append(np.r_[MPath.MOVETO, np.full(len(c) - 2, MPath.LINETO), MPath.CLOSEPOLY])
    if not verts:
        return None
    return MPath(np.concatenate(verts), np.concatenate(kinds))


def _hatch_segments(polygon: BaseGeometry, angle_deg: float, spacing_m: float, origin) -> list:
    """Parallel lines at ``angle_deg``, ``spacing_m`` apart, phased on the canvas origin so that
    neighbouring areas' hatches line up, clipped to the polygon."""
    from shapely.geometry import LineString, MultiLineString

    a = math.radians(angle_deg)
    d = np.array([math.cos(a), math.sin(a)])
    n = np.array([-math.sin(a), math.cos(a)])
    minx, miny, maxx, maxy = polygon.bounds
    corners = np.array([[minx, miny], [minx, maxy], [maxx, miny], [maxx, maxy]]) - origin
    offsets = corners @ n
    k0, k1 = math.floor(offsets.min() / spacing_m), math.ceil(offsets.max() / spacing_m)
    along = corners @ d
    lo, hi = along.min() - spacing_m, along.max() + spacing_m
    lines = [LineString([tuple(origin + n * (k * spacing_m) + d * lo), tuple(origin + n * (k * spacing_m) + d * hi)])
             for k in range(k0, k1 + 1)]
    clipped = MultiLineString(lines).intersection(polygon)
    return [np.asarray(s.coords) for s in shapely_get_parts(clipped) if s.geom_type == "LineString" and not s.is_empty]


def _on_land(geometry: BaseGeometry, land: list) -> BaseGeometry:
    """An overlay as far as it lies on the land the canvas draws: so painting a card's fill out from
    under a claim never paints a lake, or a coarser coast's sliver of sea, grey."""
    touching = [s for s in land if s is not None and not s.is_empty and s.intersects(geometry)]
    if not touching:
        return GeometryCollection()
    try:
        under = union_all(touching)
    except GEOSException:
        # A simplified land piece that is not valid: made valid first, only where the plain union fails, so every
        # union that succeeds is left exactly as it is.
        under = union_all([make_valid(s) for s in touching])
    return _areal(make_valid(geometry.intersection(under)))


def _draw_overlays(ax, shown: list, extent, metres_per_px: float, zorder: float, spec: RenderSpec,
                   land: list | None = None, clip=None, own: list | None = None) -> None:
    """Style E. Held: the card's fill stays, a hatch over it. Claimed: the fill painted out to grey,
    a hatch and a solid outline. Neutral: painted out, a pale tint, a counter-hatch and a dashed
    outline. An area the floor leaves out (`PAINT_ONLY`, `BARE_ONLY`) is painted out of ``own``, the card's own land
    as the canvas draws it (nothing where none is given), and nothing more - or, `BARE_ONLY`, its bare outline too.

    ``clip`` (a canvas polygon) draws only what falls inside it, every shape decided on the whole overlay first and
    each line's dashes running on as on the whole: a stacked card's overlay above its highlight (`ABOVE_HIGHLIGHT`)."""
    from matplotlib.patches import PathPatch

    origin = np.array([extent[0], extent[1]])
    styles = {
        "held": (None, HELD_HATCH, None),
        "claimed": (None, CLAIMED_HATCH, CLAIMED_OUTLINE),
        "neutral": (NEUTRAL_TINT, NEUTRAL_HATCH, NEUTRAL_OUTLINE),
    }
    for _key, style, geometry in shown:
        style, slash, mode = style.partition("/")
        if slash:
            # Under the floor: the card's fill painted out of the ground, and at most its outline.
            area = _on_land(geometry, own) if own is not None else GeometryCollection()
            if area.is_empty:
                continue
            if clip is not None:
                area = _areal(make_valid(area.intersection(clip)))
            path = _poly_path(area) if not area.is_empty else None
            if path is not None:
                ax.add_patch(PathPatch(path, facecolor=spec.context_fill, edgecolor="none", linewidth=0,
                                       zorder=zorder - 0.1))
            if "/" + mode == BARE_ONLY:
                _angle, width, colour = styles[style][1]
                bare = _on_land(geometry, land) if land is not None else geometry
                if not bare.is_empty:
                    _outline(ax, bare, colour, max(width, OVERLAY_BARE_OUTLINE_PX), None, zorder + 0.2, spec, clip,
                             metres_per_px)
            continue
        style = OWN_STYLES.get(style, style)
        area = _on_land(geometry, land) if land is not None else geometry
        if area.is_empty:
            continue
        path = _poly_path(area)
        if path is None:
            continue
        if clip is not None:
            path = _poly_path(_areal(make_valid(area.intersection(clip))))
        tint, hatch, outline = styles[style]
        if path is not None and style != "held":
            # The ground is not the card's: whatever fill a dataset gave it is painted out first.
            ax.add_patch(PathPatch(path, facecolor=spec.context_fill, edgecolor="none", linewidth=0,
                                   zorder=zorder - 0.1))
        if path is not None and tint is not None:
            ax.add_patch(PathPatch(path, facecolor=tint[0], alpha=tint[1], edgecolor="none", linewidth=0,
                                   zorder=zorder))
        angle, width, colour = hatch
        spacing = HATCH_SPACING_PX * metres_per_px
        hatched, bare = _hatchable_parts(area, spacing, angle, origin)
        segments = _hatch_segments(hatched, angle, spacing, origin) if hatched is not None else []
        if segments:
            _add_lines(ax, segments, colour, width, None, zorder + 0.1, spec, clip, metres_per_px)
        if style == "held" and bare is not None:
            # Too narrow for the hatch: hatched finer (`HELD_FINE_HATCH`) where that reads, the rest bare.
            share, width_share = HELD_FINE_HATCH
            fine, bare = _hatchable_parts(bare, spacing * share, angle, origin)
            fine_segments = _hatch_segments(fine, angle, spacing * share, origin) if fine is not None else []
            if fine_segments:
                _add_lines(ax, fine_segments, colour, width * width_share, None, zorder + 0.1, spec, clip,
                           metres_per_px)
        if bare is not None:
            # Too small for its pattern to read: the outline alone, in the hatch colour.
            _outline(ax, bare, colour, max(width, OVERLAY_BARE_OUTLINE_PX), None, zorder + 0.2, spec, clip,
                     metres_per_px)
        if outline is not None and hatched is not None:
            colour, width, dash = outline
            _outline(ax, hatched, colour, width, dash, zorder + 0.2, spec, clip, metres_per_px)


def _dash_style(width_px: float, dash_px: tuple | None, offset_px: float = 0.0):
    """A matplotlib line style for a line ``width_px`` wide: solid, or ``dash_px`` (on, off) started ``offset_px``
    into the pattern - in units of the line width, as matplotlib scales them."""
    if dash_px is None:
        return "solid"
    return (offset_px / width_px, (dash_px[0] / width_px, dash_px[1] / width_px))


def _clip_segments(segments: list, clip, metres_per_px: float) -> list:
    """``[(coords, offset in px)]``: each line cut to ``clip``, each piece with how far along its line it starts, so a
    dash pattern started at the line's start runs on through the cut."""
    from shapely.geometry import LineString

    shapely.prepare(clip)
    out = []
    for coords in segments:
        coords = np.asarray(coords)
        if len(coords) < 2:
            continue
        line = LineString(coords)
        if clip.contains(line):
            out.append((coords, 0.0))
            continue
        if not clip.intersects(line):
            continue
        for piece in shapely_get_parts(line.intersection(clip)):
            if piece.geom_type != "LineString" or piece.is_empty:
                continue
            c = np.asarray(piece.coords)
            out.append((c, line.project(Point(c[0])) / metres_per_px))
    return out


def _add_lines(ax, segments: list, colour: str, width_px: float, dash_px, zorder: float, spec: RenderSpec,
               clip=None, metres_per_px: float | None = None, joinstyle: str | None = None) -> None:
    """Lines ``width_px`` wide in one collection, solid or dashed (``dash_px``), butt-capped; with ``clip`` only their
    pieces inside it, each dashed on from where it starts on its line (`_clip_segments`), never snapped to the pixel
    grid (a cut piece can be straight where its line was not)."""
    from matplotlib.collections import LineCollection

    pt = 72.0 / spec.dpi
    extra = {} if joinstyle is None else {"joinstyle": joinstyle}
    if clip is None:
        add_collection(ax, LineCollection(segments, colors=colour, linewidths=width_px * pt, capstyle="butt",
                                          linestyles="solid" if dash_px is None else [_dash_style(width_px, dash_px)],
                                          zorder=zorder, **extra))
        return
    pieces = _clip_segments(segments, clip, metres_per_px)
    if not pieces:
        return
    styles = "solid" if dash_px is None else [_dash_style(width_px, dash_px, off) for _c, off in pieces]
    collection = LineCollection([c for c, _off in pieces], colors=colour, linewidths=width_px * pt,
                                capstyle="butt", linestyles=styles, zorder=zorder, **extra)
    collection.set_snap(False)
    add_collection(ax, collection)


def _outline(ax, geometry, colour: str, width_px: float, dash_px, zorder: float, spec: RenderSpec, clip=None,
             metres_per_px: float | None = None) -> None:
    """A polygon's outline as a round-joined patch edge; with ``clip``, a ring wholly inside it drawn the same, a ring
    crossing it as its pieces inside (`_add_lines`), each ring's dashes started at its first vertex as on the patch."""
    from matplotlib.patches import PathPatch

    pt = 72.0 / spec.dpi
    linestyle = _dash_style(width_px, dash_px)
    if clip is None:
        path = _poly_path(geometry)
        if path is not None:
            ax.add_patch(PathPatch(path, facecolor="none", edgecolor=colour, linewidth=width_px * pt,
                                   linestyle=linestyle, zorder=zorder, joinstyle="round"))
        return
    from shapely.geometry import LineString, Polygon

    shapely.prepare(clip)
    whole, cut = [], []
    for part in shapely_get_parts(geometry):
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        for ring in [part.exterior, *part.interiors]:
            coords = np.asarray(ring.coords)
            if len(coords) < 3:
                continue
            line = LineString(coords)
            if clip.contains(line):
                whole.append(Polygon(coords))
            elif clip.intersects(line):
                cut.append(coords)
    if whole:
        path = _poly_path(MultiPolygon(whole) if len(whole) > 1 else whole[0])
        if path is not None:
            ax.add_patch(PathPatch(path, facecolor="none", edgecolor=colour, linewidth=width_px * pt,
                                   linestyle=linestyle, zorder=zorder, joinstyle="round"))
    if cut:
        _add_lines(ax, cut, colour, width_px, dash_px, zorder, spec, clip, metres_per_px, joinstyle="round")


def _hatchable_parts(area: BaseGeometry, spacing: float, angle_deg: float = 45.0, origin=(0.0, 0.0)):
    """``(hatched, bare)``: the parts of an overlay wide enough for its hatch to read, and the rest, each a
    geometry or None. A part is bare where fewer than `OVERLAY_HATCH_MIN_LINES` of its hatch lines cross it
    at least one hatch spacing long, or where it is narrower on average than `OVERLAY_HATCH_MIN_WIDTH`
    spacings: there a hatch is a garbled scrap (Junagadh on Pakistan's card), while a
    long strip a few lines wide still reads (Morocco's regions east of the wall)."""
    hatched, bare = [], []
    origin = np.asarray(origin, dtype=float)
    for part in shapely_get_parts(area):
        if part.geom_type != "Polygon" or part.is_empty or not part.length:
            continue
        lines = [s for s in _hatch_segments(part, angle_deg, spacing, origin)
                 if np.hypot(*(s[-1] - s[0])) >= spacing]
        wide = 2.0 * part.area / part.length >= OVERLAY_HATCH_MIN_WIDTH * spacing
        (hatched if wide and len(lines) >= OVERLAY_HATCH_MIN_LINES else bare).append(part)
    return (union_all(hatched) if hatched else None), (union_all(bare) if bare else None)


def _line_segments(lines: BaseGeometry) -> list:
    return [np.asarray(p.coords) for p in shapely_get_parts(lines) if p.geom_type == "LineString"]


def own_ground(land: list, shown_overlays: list):
    """The card's own country on a canvas, for weighting its border lines: the projected land of the card's region
    and of `BORDER_OWN_ROLES`, and every overlay the card draws (each is the card's: held, claimed or neutral
    ground it claims)."""
    parts = [g for g in land if g is not None and not g.is_empty]
    parts += [g for _key, style, g in shown_overlays if g is not None and not g.is_empty and "/" not in style]
    return union_all([make_valid(g) for g in parts]) if parts else None


def split_by_ground(shown: list, own, metres_per_px: float) -> tuple[list, list]:
    """``shown`` (`lines_on_canvas`) as ``(strong, light)``: the pieces within `BORDER_OWN_NEAR_PX` of ``own``, at
    least `BORDER_LINE_MIN_PX` long, and the rest. With no ``own`` every piece is strong."""
    if own is None:
        return list(shown), []
    near = own.buffer(BORDER_OWN_NEAR_PX * metres_per_px)
    strong, light = [], []
    for name, length, geometry in shown:
        inside = [p for p in shapely_get_parts(geometry.intersection(near))
                  if p.geom_type == "LineString" and not p.is_empty]
        keep = [p for p in inside if p.length / metres_per_px >= BORDER_LINE_MIN_PX]
        rest = geometry.difference(union_all(keep).buffer(metres_per_px * 1e-3)) if keep else geometry
        if keep:
            strong.append((name, length, union_all(keep)))
        rest = [p for p in shapely_get_parts(rest) if p.geom_type == "LineString" and not p.is_empty]
        if rest:
            light.append((name, length, union_all(rest)))
    return strong, light


def _draw_border_lines(ax, shown: list, zorder: float, spec: RenderSpec, own=None,
                       metres_per_px: float | None = None, clip=None) -> None:
    """The border lines on top: recognised ones solid, the rest dashed; strong near the card's ``own`` ground
    (`own_ground`), light elsewhere (`split_by_ground`). ``clip`` (a canvas polygon) draws only their pieces inside
    it, dashed on as on the whole line: a stacked card's overlay above its highlight (`ABOVE_HIGHLIGHT`)."""
    strong, light = split_by_ground(shown, own, metres_per_px) if own is not None else (shown, [])
    for pieces, width, colour, dash in ((light, BORDER_LIGHT_WIDTH_PX, BORDER_LIGHT_COLOUR, BORDER_LIGHT_DASH_PX),
                                        (strong, BORDER_LINE_WIDTH_PX, BORDER_LINE_COLOUR, BORDER_DASH_PX)):
        for name, _length, geometry in pieces:
            segments = _line_segments(geometry)
            if not segments:
                continue
            _add_lines(ax, segments, colour, width, None if name == "solid" else dash, zorder, spec, clip,
                       metres_per_px)


def _erase_strip(shown_lines: list, metres_per_px: float):
    """Where a restyled fill edge's solid stroke is painted out, or None."""
    restyle = [g for name, _l, g in shown_lines if name == "restyle"]
    if not restyle:
        return None
    return union_all(restyle).buffer(BORDER_ERASE_PX * metres_per_px, cap_style="flat")


def _paint_strip(ax, shapes: list, strip, facecolor: str, alpha: float, zorder: float) -> None:
    """A land layer's own fill over the strip, without its edge: the stroke under it is gone."""
    pieces = [s.intersection(strip) for s in shapes if s is not None and not s.is_empty and s.intersects(strip)]
    pieces = [p for p in (_areal(make_valid(p)) for p in pieces) if not p.is_empty]
    if not pieces:
        return
    gpd.GeoSeries(pieces).plot(ax=ax, facecolor=facecolor, edgecolor="none", linewidth=0,
                               alpha=alpha, zorder=zorder)


