"""A card's map from the prepared store (`wif_map.store`): decide the canvases, then draw them.

    eng = MyEngine(spec, entries, lists)          # a host's subclass: its lists and its hooks
    stats = eng.render("AT-3", "AUT", Path("AT-3-m.svg"))

**decide** (`Card.decide`) is the framing, the canvas, its growth, the off-canvas fallback, the outlying rules, the
ring, the detail offer and the locator, calling `render`'s decide functions unchanged where they are pure and cheap,
and on prepared geometry where they are slow: the land share (`Card.land_share`, on the store's levels with the
lakes it punched added back), the locator's width (the region's stored geodesic area), the region's visible size and
`FrameInfo` (on the card's own full-detail region projected once, never on a context row).

**draw** (`Card.draw`) draws the main map and its two panels on the store's layers at the canvas's level: no row is
projected at full detail, healed or made valid per card; the backfill is decided from the store's table; the lakes
a level did not punch (the band and the added lakes) are punched per canvas, their crossings drawn back from the
store's per-(row, lake) lines. Each layer is one matplotlib collection, one path per polygon in the layer's order, so
fills and strokes stack as a per-polygon plot would. The disputed chain is `render`'s `overlays_on_canvas`,
`lines_on_canvas`, `_draw_overlays`, `_draw_border_lines`, `_erase_strip` and `_paint_strip` on the shapes this
engine draws; the paint-out and the erase strips stay vector.

**A wrapped detail panel** - a deeper panel on Overture's coast, or a panel drawing Overture's water - is
`render._draw_detail_panel` on the engine's canvas, fed from the card's panel entry (`Card.draw_detail_stored`).

**The host.** What switches a rule on for a card is the host's (`Engine.lists`): an object with ``flags(code)`` (the
card's switches: ``added_lakes``, ``panel_water``, ``panel_zoom``, ``panel_rings``, ``outlying``, ``disputed``,
``frame_clip``, ``frame_ring``, ``overlay_above``, ``weak_panel``), ``panel_water`` and ``panel_zoom`` (by card code),
``gap_lake_countries``, ``panel_own_water_cards`` and ``panel_lake_edge_cards``. What the store does not hold the
host answers through `Engine`'s hooks, which a subclass implements: the live data a measuring run or a lagging entry
needs (`outlying_zones`, `reefs_for`, `disputed_overlays`, `disputed_lines`, `added_lake`, `today_inputs`), a panel's
framing point (`frame_point`), a locator's floor (`locator_floor_main_m`), and the claimed ground painted grey in a
sibling layer (`claimed_ground`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import box

from . import render
from . import store as P

ENGINE_ALGORITHM_VERSION = 5    # 1: the prepared-store engine (2026-11-02); every map re-renders under it
                                # 2: the sea layers drawn less the coast the land covers (`seaside_cover`, 2026-11-05)
                                # 3: every fill's rings oriented before drawing (`polygon_paths`, 2026-11-05)
                                # 4: no collection drawn by matplotlib's single-path shortcut (`render.add_collection`,
                                #    2026-11-06): Agg had put a one-path layer half a pixel off the rest
                                # 5: a card framed on its country takes the frame's locator (`Card.frame_locator`,
                                #    `render.LOCATOR_SHARE_SHIFT`, 2026-11-11), so the country's cards share one

SLIVER_M2 = 1.0      # a projected part smaller than this is a heal's sliver, not land
# A parent-gap row the canvas's drawn lakes cover at least this share of is not drawn (`Card.gap_polys`): only on a
# country the host lists (``gap_lake_countries``), whose subdivision cards' keys alone carry
# `GAP_LAKE_ALGORITHM_VERSION`.
GAP_LAKE_COVER = 0.999
GAP_LAKE_ALGORITHM_VERSION = 1
LAKE_WHOLE_SLACK = 1e-3   # a world, cut or gap row holds a replaced lake whole within this share (`Card.fill_back`)

# Called with (extent, crs) for each land share a canvas's growth measures - the hook a measuring run follows
# the growth steps through. None in a render.
LAND_SHARE_OBSERVER = None


# The key under which `Engine.render`'s stats carry the card's canvases (`Card.decide`'s ``canvases``).
CANVASES_KEY = "canvases"


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def signatures(plan: dict, is_country: bool) -> dict:
    """What a card's stats carry for grouping: ``frame``, a digest of its main canvas (projection, extent, layout)
    where it is framed on its country, else None; ``locator``, a digest of its locator where centred on that frame,
    else None. Two cards with the same ``frame`` share a main canvas; with the same ``locator`` too, a locator."""
    if is_country or not plan.get("on_frame"):
        return {"frame": None, "locator": None}
    main, layout = plan["main"], plan["layout"]
    frame = _digest([main.crs, [round(float(v), 3) for v in main.extent], layout["width"],
                     [round(float(v), 6) for v in layout["main"]], plan["height_px"]])
    locator = None
    if plan.get("with_inset") and plan.get("locator_centred"):
        crs, extent = plan["locator"][0], plan["locator"][1]
        locator = _digest([crs, [round(float(v), 3) for v in extent]])
    return {"frame": frame, "locator": locator}


# --- the engine ---------------------------------------------------------------------------------------------

class Engine:
    """One per worker process: the spec, the store's entries (`store.Entries`: the world's kept, a country's while its
    cards are drawn), and the host's lists (see the module's docstring). A host subclasses it for the hooks below;
    the defaults are what a card needs when the host has nothing to add."""

    def __init__(self, spec, entries, lists):
        self.spec = spec
        self.entries = entries
        self.lists = lists
        self._shelves_geom = None

    def wrapped(self, code: str) -> bool:
        """Whether this card's detail panel is `render._draw_detail_panel` fed from its panel entry: a card whose
        panel draws Overture's water, or whose panel's zoom row draws Overture's coast."""
        zoom = self.lists.panel_zoom.get(code)
        return code in self.lists.panel_water or (zoom is not None and zoom.get("context") == "overture")

    def entry_of(self, code: str, country: str) -> str:
        """The entries a card is drawn from: its country's by default."""
        return country

    def shelves_geometry(self):
        """Antarctica's shelf part in lon/lat at full detail (the store's level 0), unhealed: `choose_frame` takes
        its difference with Antarctica's unhealed outline (`store.unheal`)."""
        if self._shelves_geom is None:
            layer = self.entries.world.shelves
            self._shelves_geom = shapely.Polygon() if layer is None else P.unheal(P.full_geometry(layer.levels[0]))
        return self._shelves_geom

    # --- the host's hooks -----------------------------------------------------------------------------------

    def frame_point(self, zoom_row: dict):
        """The ``(lon, lat)`` a card's panel zoom row frames the detail panel on, or None (the largest landmass)."""
        return None

    def locator_floor_main_m(self, code: str, extent) -> float | None:
        """The main canvas's width a card's locator is floored on (`store.locator_extent_m`), or None for none."""
        return None

    def claimed_ground(self, card: "Card") -> dict:
        """``sibling row -> [lon/lat geometry]``: the ground each claiming unit of the card's country paints grey out of
        its own fill (`Card.paint_claimed_ground`). None painted by default."""
        return {}

    def _live(self, what: str):
        raise NotImplementedError(f"{type(self).__name__}: {what} is not in the store, and this engine has no live "
                                  f"data to read it from")

    def outlying_zones(self, code: str):
        """An unlisted card's outlying zones, ``[(zone, island)]``, while the outlying rules run on every card."""
        self._live("outlying_zones")

    def reefs_for(self, code: str):
        """An unlisted card's reefs (lon/lat, or None), while the outlying rules run on every card."""
        self._live("reefs_for")

    def disputed_overlays(self, code: str):
        """A card's disputed overlays where its disputed entry lags its list."""
        self._live("disputed_overlays")

    def disputed_lines(self):
        """The border lines (an object with ``by_class()``) where a card's disputed entry lags its list."""
        self._live("disputed_lines")

    def added_lake(self, name: str):
        """An added lake's polygons (a frame with ``geometry``) where the store's entry lags the lake list."""
        self._live("added_lake")

    def today_inputs(self, code: str) -> dict:
        """What `render.panel_ring_change` is measured on for a panel drawn from the store's levels: the inputs
        `render._draw_detail_panel` would take (``geometry``, ``layers``, ``panel_water``, ``panel_zoom``, ``lakes``).
        Only for `render.PANEL_RING_OBSERVER`'s measurement, never in a render."""
        self._live("today_inputs")

    # --- a map ----------------------------------------------------------------------------------------------

    def render(self, code: str, country: str, out: Path, svg: Path | None = None, overlay: Path | None = None) -> dict:
        """One card's map: `render_card` on a `Card` of ``code`` in ``country``."""
        return self.render_card(Card(self, code, country), out, svg, overlay)

    def render_card(self, card: "Card", out: Path, svg: Path | None = None, overlay: Path | None = None) -> dict:
        """One card's map written to ``out``, and to ``svg`` too where given (the same figure through the lean
        writer); its stats (``width``, ``height``, `FrameInfo`'s fields, the canvases under `CANVASES_KEY`, and
        `signatures`). With ``overlay``, a card framed on its country also writes its overlay there, from the same
        plan (`Card.draw`'s ``part``); a card that is not removes an older one."""
        with _centroid_memo():
            plan = card.decide()
            stats = card.draw(plan, Path(out), svg)
            if overlay is not None:
                if stats.get("frame") is not None:
                    card.draw(plan, Path(overlay), part="overlay")
                else:
                    Path(overlay).unlink(missing_ok=True)
            return stats


class _centroid_memo:
    """`render.spherical_centroid` answered once per geometry object for one card: `projection_for`,
    `locator_canvas` and `detail_reach` ask it of the same region up to seven times (8.8 s of CL-MA's 28 s).
    A pure function memoised by identity, the objects held alive for the card; restored on exit."""

    def __enter__(self):
        real = self.real = render.spherical_centroid
        memo: dict = {}

        def centroid(geometry):
            key = id(geometry)
            if key not in memo:
                memo[key] = (geometry, real(geometry))
            return memo[key][1]
        render.spherical_centroid = centroid
        return self

    def __exit__(self, *exc):
        render.spherical_centroid = self.real
        return False


# --- one card -----------------------------------------------------------------------------------------------

class Card:
    def __init__(self, eng: Engine, code: str, country: str):
        self.eng = eng
        self.code = code
        self.spec = eng.spec
        self.iso3 = country
        self.entry = eng.entry_of(code, country)
        self.pc, self.sc, self.disputed_entry = eng.entries.country(self.entry)
        if self.code not in self.sc.cards:
            raise LookupError(f"{self.code}: not in the prepared store's {self.entry} entry "
                              f"(build its {self.iso3} entry first)")
        stored = self.sc.cards[self.code]
        self.card = {**stored, **eng.lists.flags(self.code)}
        if self.card["outlying"] and "outlying_zones" not in stored:
            # Unlisted, with the rules on everywhere (a measuring run): what the store keeps for a listed card,
            # asked of the host.
            self.card["outlying_zones"] = eng.outlying_zones(code)
            self.card["reefs"] = eng.reefs_for(code)
        self.is_country = self.card["is_country"]
        # The disputed chain's inputs, for a card the host lists as drawing disputed areas only: None for every
        # other, which is then drawn exactly as before (`decide`'s ``overlays`` / ``border_lines``).
        self.overlays = self.border_lines = None
        if self.card["disputed"]:
            d = self.disputed_entry or {"lines": None, "overlays": {}}
            if self.code in d["overlays"] and d["lines"] is not None:
                self.overlays, self.border_lines = list(d["overlays"][self.code]), d["lines"]
            else:
                self.overlays = list(eng.disputed_overlays(code))
                self.border_lines = eng.disputed_lines().by_class()
        zoom = self.card.get("panel_zoom")
        self.overture_panel = zoom is not None and zoom.get("context") == "overture"
        # The detail panel drawn by `render._draw_detail_panel` from the card's panel entry: the deeper panels on
        # Overture's coast, the panels drawing Overture's water.
        self.wrap_panel = self.overture_panel or bool(self.card.get("panel_water"))
        self._panel_entry = None
        self._target_full: dict = {}
        self._water: dict = {}
        self._replaced = None
        self._pieces: dict = {}
        self._view_pieces: dict = {}
        # Drawing the frame's base (`draw(part="base")`): the card's own region stays in the sibling layer.
        self._as_sibling = False
        # On a base: tag each sibling region with its card code, for a question map drawn on it.
        self.tag_regions = False
        # The last tile preview's box as drawn before its floor (`draw_overview`), in panel px; None where none.
        self.overview_frame_px: float | None = None
        # A country card drawing a region's question map: every country alike in the
        # world's style, each tagged with its card code, this card's own among them; every zone a line, none tinted.
        self.region_question = False
        # On a region map: ``code -> (Natural Earth's copy, the card's own land)``, lon/lat, for the cards whose land is
        # not Natural Earth's (the host's): the copy cut from the world, the land drawn and tagged.
        self.region_land: dict = {}
        # The remnants that cut leaves of a hit row (`cut_region_land`): a part wholly within ``cut_remnant_px`` canvas
        # px of the cut is the copy's edge drawn at another simplification, not land (2026-11-19: 22 slivers of France
        # round Guadeloupe and Martinique, each tagged France). Dropped where ``drop_cut_remnants``, counted always in
        # ``cut_remnants`` (the host lists the maps that drop them, so only their keys move).
        self.cut_remnant_px: float | None = None
        self.drop_cut_remnants = False
        self.cut_remnants = 0

    def _layer_of_target(self):
        which, row = self.card["own_row"]
        return (self.pc.siblings if which == "siblings" else self.pc.own), row, which

    # --- the card's own region at full detail -------------------------------------------------------------

    def target_full(self, crs: str):
        """The card's own region, healed in lon/lat, projected and made valid: what `render.project_healed`
        gives as the card's target, the old renderer's ``target``. One region, never a context row."""
        if crs not in self._target_full:
            g = P.areal(shapely.make_valid(P.project_geoms([self.card["healed"]], crs)[0]))
            parts = shapely.get_parts(g)
            if (shapely.area(parts) < SLIVER_M2).any():
                # A zero-area sliver the lon/lat heal leaves where a ring meets the meridian (ATA: one part of
                # 0.0 km2 that a projected heal never makes), dropped so FrameInfo counts the region's real parts.
                g = shapely.multipolygons(parts[shapely.area(parts) >= SLIVER_M2])
            self._target_full[crs] = g
        return self._target_full[crs]

    # --- decide -------------------------------------------------------------------------------------------

    def _bounds(self, geom, crs):
        g = P.project_geoms([geom], crs)[0]
        return tuple(float(v) for v in shapely.bounds(g))

    def land_share(self, extent, crs, mpp: float, with_own: bool = False) -> float:
        """The context land's area on the canvas over the canvas's, on the store's levels, measured as on unpunched
        rows: each punched lake's area inside its row is added back (clipped to the canvas by the lake's own share
        inside it). ``with_own`` (`render.FRAME_GROWTH_ALGORITHM_VERSION`, a listed subdivision card on its country's
        frame) measures the card's own region with its siblings."""
        if LAND_SHARE_OBSERVER is not None:
            LAND_SHARE_OBSERVER(extent, crs)
        view = P.View("main", crs, tuple(extent), mpp)
        lv = view.level
        world = self.eng.entries.world
        layers = [("world", self._world_measure(view), world.countries)]
        if not self.is_country:
            layers.append(("gap", self._measure(self.pc.gap, view), self.pc.gap))
            layers.append(("siblings", self._sibling_measure(view, True) if with_own else self._sibling_measure(view),
                           self.pc.siblings))
            if with_own and self.card["own_row"][0] != "siblings":
                layers.append(("own", (self.target_polys(view), np.zeros(0, dtype=np.int64)), None))
        lake_frac = P.lake_fractions(world, view)
        floor = P.punch_floor(lv)
        cut = self.pc.world_cut
        total = 0.0
        for name, (polys, rows), layer in layers:
            if len(polys) == 0:
                continue
            total += float(shapely.area(polys).sum())
            if layer is None or layer.lakes is None:
                continue
            for r in np.unique(rows):
                if name == "world" and cut is not None and layer.labels[r] in cut.labels:
                    lakes = cut.lakes[cut.labels.index(layer.labels[r])]
                else:
                    lakes = layer.lakes[r]
                for li, a, ai in lakes:
                    if a >= floor:
                        total += ai * lake_frac.get(li, 0.0)
        x0, y0, x1, y1 = extent
        return total / ((x1 - x0) * (y1 - y0))

    def _measure(self, layer, view, drop_rows=None):
        """A layer's parts on a canvas, cut exactly to it (no drawer's pad): (polygons, rows)."""
        return self._layer_polys(layer, view, drop_rows, pad_px=0.0)

    def _world_measure(self, view):
        polys, rows, _ = self.world_polys(view, pad_px=0.0)
        return polys, rows

    def _sibling_measure(self, view, with_own: bool = False):
        if with_own and self.pc.siblings is not None and not self.is_country \
                and self.card["own_row"][0] == "siblings":
            return self._layer_polys(self.pc.siblings, view, None, pad_px=0.0)
        return self.sibling_polys(view, pad_px=0.0)

    def _grow(self, extent, crs, width_px, with_own: bool = False):
        """The canvas grown by `context_growth_factor` until `land_share` reaches `context_target_land_share`, at most
        `context_max_growth_steps` times and to `context_max_extent_km`. ``with_own``: `land_share`'s."""
        spec = self.spec
        # ``with_own`` passed only where set: every other card measures exactly as before.
        own = (True,) if with_own else ()
        if spec.context_target_land_share <= 0:
            return extent, self.land_share(extent, crs, (extent[2] - extent[0]) / width_px, *own)
        cap_m = max(spec.context_max_extent_km * 1000.0, extent[2] - extent[0])
        current, share = extent, 0.0
        for _ in range(spec.context_max_growth_steps):
            share = self.land_share(current, crs, (current[2] - current[0]) / width_px, *own)
            if share >= spec.context_target_land_share:
                break
            if current[2] - current[0] >= cap_m:
                break
            current = render._scale_extent(current, spec.context_growth_factor)
        width = current[2] - current[0]
        if width > cap_m:
            current = render._scale_extent(current, cap_m / width)
            share = self.land_share(current, crs, (current[2] - current[0]) / width_px, *own)
        return current, share

    def own_zone(self):
        return self.sc.own_waters_raw if self.card["eez"] else None

    def decide(self, detach: bool = False, main_view: tuple | None = None) -> dict:
        spec = self.spec
        c = self.card
        geometry = c["geometry"]
        # The land the card is framed on and its panel decided by: its own less what another state holds.
        own_ground = render.held_ground(geometry, c.get("held_elsewhere"))
        eez_geometry = self.own_zone()
        frame_geometry = c["frame"]
        drawn = eez_geometry if (eez_geometry is not None and c["frame_on_eez"]) else own_ground
        if main_view is not None:
            # A main map decided elsewhere - (crs, extent, width px, height px): a click card's zoomed tile as the
            # card's main map - the panel and locator decided on it.
            crs, extent, width_px, height_px = main_view
            share, detached, own_region = None, False, True
            moves = {"grown": False, "shifted": False, "uncleared": 0}
            outlying = bool(c.get("outlying"))
        else:
            if detach:
                # The country's frame left this region off the canvas: framed on its own land (`engine.Card.decide`'s
                # ``_detach``).
                frame, detached = render.primary_frame(own_ground, spec, render.FRAME_WHOLE_SPAN_KM), True
            else:
                frame, detached = render.choose_frame(drawn, frame_geometry, spec, self.eng.shelves_geometry())
            min_canvas_km = c["min_canvas_km"]
            if min_canvas_km is None and detached:
                min_canvas_km = spec.detached_min_canvas_km

            def place(frame):
                crs = render.projection_for(frame)
                fb = self._bounds(frame, crs)
                extent, width_px, height_px = render._canvas(fb, spec)
                # An archipelago's tint alone (``tint_only``) claims no canvas: framed as untinted.
                if eez_geometry is not None and not c["frame_on_eez"] and not c.get("tint_only") \
                        and render.wants_water_padding(fb, extent, spec):
                    eb = self._bounds(eez_geometry, crs)
                    padded, _, _ = render._canvas(render._union_bounds(fb, eb), spec)
                    factor = (padded[2] - padded[0]) / (extent[2] - extent[0])
                    extent = render._scale_extent(extent, min(max(factor, 1.0), 1.0 + spec.eez_frame_slack))
                extent = render.widen_to_minimum(extent, min_canvas_km)
                # A listed card on its country's frame grows on its own region too (`FRAME_GROWTH_ALGORITHM_VERSION`).
                grow_own = bool(c.get("frame_growth")) and frame_geometry is not None and not detached
                extent, share = self._grow(extent, crs, width_px, grow_own)
                return crs, fb, extent, width_px, height_px, share

            crs, fb, extent, width_px, height_px, share = place(frame)
            if (c["may_detach"] and frame_geometry is not None and not detached
                    and not self.target_full(crs).intersects(box(*extent))):
                return self.decide(detach=True)
            moves = {"grown": False, "shifted": False, "uncleared": 0}
            settled = False
            own_region = frame_geometry is None or detached
            outlying = bool(c.get("outlying"))
            if outlying and spec.frame_primary_cluster and own_region:
                def settle(crs, extent):
                    return render.recentre(extent, crs) if spec.recentre_on_canvas else (crs, extent)

                own_parts = [p for p in render._parts(own_ground) if not p.is_empty]
                crs, extent = settle(crs, extent)
                settled = True
                for _ in range(render.OUTLYING_MAX_STEPS):
                    cut = render.cut_parts(own_parts, crs, extent, spec)
                    if not cut:
                        break
                    pieces = [own_parts[i] for i in cut]
                    projected = [shapely.make_valid(g) for g in P.project_geoms([frame, *pieces], crs)]
                    if not moves["shifted"] and render._span_m(projected) <= render.FRAME_WHOLE_SPAN_KM * 1000.0:
                        frame = render._areal(shapely.make_valid(shapely.union_all([frame, *pieces])))
                        crs, fb, extent, width_px, height_px, share = place(frame)
                        crs, extent = settle(crs, extent)
                        moves["grown"] = True
                        continue
                    moved = render.clear_of_cut_parts(extent, [g.bounds for g in projected[1:]],
                                                      tuple(projected[0].bounds),
                                                      render.OUTLYING_CLEAR_PX * (extent[2] - extent[0]) / width_px)
                    if moved is None:
                        moves["uncleared"] = len(cut)
                        break
                    crs, extent = settle(crs, moved)
                    moves["shifted"] = True
                else:
                    moves["uncleared"] = len(render.cut_parts(own_parts, crs, extent, spec))
            if not settled and spec.recentre_on_canvas:
                crs, extent = render.recentre(extent, crs)
        with_inset = spec.inset_enabled
        target = self.target_full(crs)
        import geopandas as gpd
        parts_framed, parts_total = render.framed_count(gpd.GeoSeries([target], crs=crs), extent) \
            if outlying else (0, 0)
        mpp = (extent[2] - extent[0]) / width_px
        main = P.View("main", crs, extent, mpp)

        eez_view = None
        if eez_geometry is not None:
            eez_view = self.own_waters_polys(main)
        # Measured on the land the card holds (`held_ground`), which is the target itself on every other card.
        land_visible = visible_size(target if own_ground is geometry else P.areal(shapely.make_valid(
            P.project_geoms([P.heal(own_ground)[0]], crs)[0])), extent, mpp)
        visible = visible_size(P.union(eez_view) if (eez_view is not None and c["eez_owned"]) else target,
                               extent, mpp) if (eez_view is not None and c["eez_owned"]) else land_visible
        marker_radius = render.ring_radius_px(visible, land_visible, width_px, height_px, spec)
        inset_margin_px, panel_px = render.panel_size_px(height_px, spec)
        detail_subject = None
        unreadable = render.renders_too_small(land_visible, spec, spec.detail_min_px, spec.detail_min_area_px)
        zoom = c.get("panel_zoom")
        if spec.detail_enabled and (unreadable or render.renders_too_small(
                land_visible, spec, spec.detail_min_px, spec.detail_offer_area_px)):
            frame_point = None
            if zoom is not None:
                frame_point = self.eng.frame_point(zoom)
            detail_subject = render.choose_detail_subject(
                own_ground, panel_px, spec, extent[2] - extent[0],
                **({"claims": render.panel_claims(self.overlays)} if self.overlays else {}),
                **({} if unreadable else {"map_mpp": mpp}),
                **({"floor_m": float(zoom["floor_km"]) * 1000.0} if zoom is not None else {}),
                **({"frame_point": frame_point} if frame_point is not None else {}),
            )
        if detail_subject is not None and c.get("weak_panel"):
            # A weak panel - under `render.PANEL_USEFUL_ZOOM` and ringing nothing - is declined, on a card the host
            # lists (``weak_panel``).
            detail_subject = None
        with_detail = detail_subject is not None
        tinted_zones = []
        if outlying and c.get("outlying_zones"):
            for zone, island in c["outlying_zones"]:
                shown = shapely.make_valid(P.project_geoms([P.heal(island)[0]], crs)[0]).intersects(box(*extent))
                if not shown and detail_subject is not None:
                    shown = shapely.make_valid(P.project_geoms([P.heal(island)[0]], detail_subject[1])[0]) \
                        .intersects(box(*detail_subject[2]))
                if shown:
                    tinted_zones.append(zone)
        dots = render.locator_dots(geometry, spec) if (outlying and with_inset) else None
        # A card the host floors: its locator at least `store.LOCATOR_MAIN_FLOOR` times the main map.
        locator = self.locator_canvas(self.eng.locator_floor_main_m(self.code, extent))
        if dots is not None:
            at = P.project_geoms([shapely.Point(x, y) for x, y in dots], locator[0])
            lmpp = (locator[1][2] - locator[1][0]) / max(panel_px, 1.0)
            shift = max(math.hypot(p.x - locator[2][0], p.y - locator[2][1]) for p in at) / lmpp
            if shift < render.LOCATOR_DOT_SAME_PX:
                dots = None
        rule_dots = dots      # the outlying rules' own dots, before a shared locator's dot is added: what they report
        # A card framed on its country takes the frame's locator where its region lies near enough its centre
        # (`render.LOCATOR_SHARE_SHIFT`, 2026-11-11), so its siblings share one; the dot then marks the region.
        locator_centred = False
        if with_inset and not own_region:
            centred = self.frame_locator(crs, locator)
            if centred is not None:
                dots = dots or [locator[3][:2]]
                locator, locator_centred = centred, True
        reefs_drawn = None
        if outlying and c.get("reefs") is not None and not c["reefs"].is_empty and detail_subject is not None:
            if shapely.make_valid(P.project_geoms([P.heal(c["reefs"])[0]], detail_subject[1])[0]).intersects(
                    box(*detail_subject[2])):
                reefs_drawn = c["reefs"]
        if render.OUTLYING_OBSERVER is not None and outlying:
            render.OUTLYING_OBSERVER({
                **moves, "parts": [int(parts_framed), int(parts_total)],
                "zones": len(tinted_zones), "zones_offered": len(c.get("outlying_zones") or ()),
                "dots": None if rule_dots is None else [[round(x, 4), round(y, 4)] for x, y in rule_dots],
                "reefs": reefs_drawn is not None,
            })
        if render.PANEL_RING_OBSERVER is not None and detail_subject is not None:
            # The panel-ring rules' measurement (``PANEL_RING_OBSERVER``): `panel_ring_change` on this canvas, with the
            # inputs a wrapped panel is drawn from (its panel entry), else the measuring tool's store's.
            if self.wrap_panel:
                t = self.panel_inputs(detached)
                layers = t["layers"]
            else:
                t = self.eng.today_inputs(self.code)
                layers = [render._anonymise(x) for x in t["layers"]] if detached else t["layers"]
            drawn_overture = None
            if t["panel_zoom"] is not None and t["panel_zoom"].overture:
                drawn_overture = render.overture_panel(
                    t["geometry"], layers, detail_subject[1], detail_subject[2], panel_px,
                    render.detail_reach(detail_subject[0], detail_subject[2]), t["panel_zoom"], spec).subject
            render.PANEL_RING_OBSERVER(render.panel_ring_change(t["geometry"], detail_subject, panel_px, t["lakes"],
                                                                t["panel_water"], spec, drawn_overture))
        layout = render.card_layout(width_px, height_px, with_detail, with_inset, spec)
        canvases = {
            "main": {"crs": crs, "extent": [float(v) for v in extent], "mpp": float(mpp)},
            "detail": None if detail_subject is None else {
                "crs": detail_subject[1], "extent": [float(v) for v in detail_subject[2]],
                "mpp": float((detail_subject[2][2] - detail_subject[2][0]) / max(panel_px, 1.0)),
                "reach": [float(v) for v in render.detail_reach(detail_subject[0], detail_subject[2])]},
            "locator": None if not with_inset else {
                "crs": locator[0], "extent": [float(v) for v in locator[1]], "reach": [float(v) for v in locator[3]]},
            "layout": layout,
        }
        if render.CANVAS_OBSERVER is not None:
            render.CANVAS_OBSERVER(canvases)
        return {"main": main, "width_px": width_px, "height_px": height_px, "panel_px": panel_px,
                "visible": visible, "marker_radius": marker_radius, "with_inset": with_inset,
                "with_detail": with_detail, "detail_subject": detail_subject, "locator": locator,
                "tinted_zones": tinted_zones, "dots": dots, "reefs": reefs_drawn, "layout": layout,
                "canvases": canvases, "eez": eez_geometry is not None, "land_share": share,
                "detached": detached, "locator_centred": locator_centred, "on_frame": not own_region}

    def locator_canvas(self, main_width_m: float | None = None):
        """`render.locator_canvas` with the width from the region's stored geodesic area (`locator_extent_m`
        measures it in the locator's equal-area projection), floored on ``main_width_m`` where given."""
        spec = self.spec
        geometry = self.card["geometry"]
        lon, lat = render.spherical_centroid(geometry)
        crs = render.centred_on(lon, lat)
        cx = cy = 0.0
        if render.is_polar(crs):
            at = P.project_geoms([shapely.Point(lon, lat)], crs)[0]
            cx, cy = float(at.x), float(at.y)
        layer, row, _ = self._layer_of_target()
        width_m = P.locator_extent_m(float(layer.area_m2[row]), spec, main_width_m)
        half = width_m / 2
        extent = (cx - half, cy - half, cx + half, cy + half)
        reach_km = width_m / 1000.0 / 2 * math.sqrt(2) * 1.05
        return crs, extent, (cx, cy), (lon, lat, reach_km)

    @staticmethod
    def frame_locator(main_crs: str, own):
        """The locator centred on the main canvas's centre (the origin of its `render.laea` projection), the width
        the card's own (``own``, `locator_canvas`), or None where the region's centre lies farther than
        `render.LOCATOR_SHARE_SHIFT` of the half-width from it. The same for every card of a frame: its crs is
        theirs."""
        lat = float(re.search(r"\+lat_0=([-\d.]+)", main_crs).group(1))
        lon = float(re.search(r"\+lon_0=([-\d.]+)", main_crs).group(1))
        crs = render.centred_on(lon, lat)
        cx = cy = 0.0
        if render.is_polar(crs):
            at = P.project_geoms([shapely.Point(lon, lat)], crs)[0]
            cx, cy = float(at.x), float(at.y)
        half = (own[1][2] - own[1][0]) / 2
        region = P.project_geoms([shapely.Point(*own[3][:2])], crs)[0]
        if math.hypot(region.x - cx, region.y - cy) > render.LOCATOR_SHARE_SHIFT * half:
            return None
        return crs, (cx - half, cy - half, cx + half, cy + half), (cx, cy), (lon, lat, own[3][2])

    # --- layers on a view -----------------------------------------------------------------------------------

    def _layer_polys(self, layer, view: P.View, drop_rows=None, plain=False, clip=True, pad_px=P.PAD_PX):
        if layer is None:
            return np.zeros(0, dtype=object), np.zeros(0, dtype=np.int64)
        levels = layer.plain if plain else layer.levels
        parts = levels[view.level]
        idx = P.cull(parts, *view.reach)
        if drop_rows is not None and len(drop_rows):
            idx = idx[~np.isin(parts.part_row[idx], drop_rows)]
        polys, kept, _ = P.project_parts(parts, idx, view, clip=clip, pad_px=pad_px)
        return polys, parts.part_row[kept]

    def world_polys(self, view: P.View, pad_px=P.PAD_PX):
        """The world layer as the card's context gives it - the rows its cards leave out dropped, the rows they
        cut replaced: (polys, world row, crossings key)."""
        layer = self.eng.entries.world.countries
        labels = {k: i for i, k in enumerate(layer.labels)}
        drop = [labels[k] for k in list(self.pc.world_drop) if k in labels]
        cut = self.pc.world_cut
        if cut is not None:
            drop += [labels[k] for k in cut.labels if k in labels]
        polys, rows = self._layer_polys(layer, view, np.asarray(drop, dtype=np.int64), pad_px=pad_px)
        keys = [("world", int(r)) for r in rows]
        if cut is not None:
            cp, cr = self._layer_polys(cut, view, pad_px=pad_px)
            polys = np.concatenate([polys, cp])
            rows = np.concatenate([rows, np.asarray([labels[cut.labels[r]] for r in cr], dtype=np.int64)])
            keys += [("cut", int(r)) for r in cr]
        # in the world's row order, parts in order within a row (as geopandas drew the layer row by row)
        order = np.argsort(rows, kind="stable")
        return polys[order], rows[order], [keys[i] for i in order]

    def gap_polys(self, view: P.View):
        """The parent gap's rows on this canvas - on a country the host lists (``gap_lake_countries``), less a row the
        canvas's drawn lakes cover whole (`GAP_LAKE_COVER`): `punch` keeps a row
        the lakes empty whole, as a region a dataset models as a lake must stay drawable, but a gap row is no region,
        and drawn whole it is land over the lake (Malawi's enclave round Chizumulu, a beige disc with the island as a
        hole). A lake counts as drawn from `lake_min_px` across on the canvas, less those an added lake replaces."""
        polys, rows = self._layer_polys(self.sc.gap_parts, view)
        layer = self.sc.gap_parts
        if (self.iso3 not in self.eng.lists.gap_lake_countries or layer is None or layer.lakes is None
                or not len(rows)):
            return polys, rows
        floor = (self.spec.lake_min_px * view.mpp) ** 2
        replaced = self.replaced()
        under = [int(r) for r in np.unique(rows)
                 if layer.area_m2[int(r)] > 0
                 and sum(ai for li, a, ai in layer.lakes[int(r)] if a >= floor and li not in replaced)
                 >= GAP_LAKE_COVER * layer.area_m2[int(r)]]
        if not under:
            return polys, rows
        keep = ~np.isin(rows, under)
        return polys[keep], rows[keep]

    def sibling_polys(self, view: P.View, pad_px=P.PAD_PX):
        if self.pc.siblings is None or self.is_country:
            return np.zeros(0, dtype=object), np.zeros(0, dtype=np.int64)
        which, row = self.card["own_row"]
        drop = [row] if which == "siblings" and not self._as_sibling else []
        return self._layer_polys(self.pc.siblings, view, np.asarray(drop, dtype=np.int64), pad_px=pad_px)

    # --- claimed-but-not-held ground grey in the sibling layer --------------------------------------------------
    # On a country the host lists, the ground each claiming unit claims and its country does not hold is painted in
    # the foreign land's fill over that unit's sibling row - on every subdivision card's main map and on its shared
    # base alike - with no edge and no hatch. The tagged sibling fill stays under it, so a tap there still answers the
    # claiming unit on a question map. Called once, from `draw`'s land-layer loop.

    def claimed_ground(self) -> dict:
        """``sibling row -> [lon/lat geometry]``: what each claiming unit of the card's country paints out of its own
        fill, as the host decides it (`Engine.claimed_ground`); empty where it paints none."""
        if getattr(self, "_claimed_ground_rows", None) is not None:
            return self._claimed_ground_rows
        self._claimed_ground_rows = self.eng.claimed_ground(self)
        return self._claimed_ground_rows

    def paint_claimed_ground(self, ax, view: P.View, punched: np.ndarray, rows: np.ndarray, z: float) -> None:
        """The claimed ground over the sibling layer as drawn (``punched``, ``rows``), in `context_fill`, no edge."""
        ground = self.claimed_ground()
        if not ground or len(punched) == 0:
            return
        pieces = []
        for row, geoms in sorted(ground.items()):
            mine = [g for g, r in zip(punched, rows) if int(r) == row and g is not None and not g.is_empty]
            if not mine:
                continue
            polys, _ = self._region_land_polys(view, shapely.union_all(geoms))
            if len(polys) == 0:
                continue
            g = P.areal(shapely.make_valid(shapely.intersection(shapely.union_all(list(polys)),
                                                                  shapely.union_all(mine))))
            if not g.is_empty:
                pieces.extend(P.explode_polygons([g]))
        if pieces:
            draw_polygons(ax, pieces, self.spec.context_fill, "none", 0.0,
                          render._context_alpha(render.WORLD, self.spec), z)

    def target_polys(self, view: P.View, plain=False, clip=True):
        layer, row, _ = self._layer_of_target()
        levels = layer.plain if plain else layer.levels
        parts = levels[view.level]
        idx = np.nonzero(parts.part_row == row)[0]
        idx = idx[np.isin(idx, P.cull(parts, *view.reach))]
        polys, _, _ = P.project_parts(parts, idx, view, clip=clip)
        return polys

    def own_waters_polys(self, view: P.View):
        if self.sc.own_waters is None:
            return None
        polys, _ = self._layer_polys(self.sc.own_waters, view)
        return polys

    def zone_polys(self, view: P.View):
        """The maritime-border layer: every zone, less the card's own country's where its waters are tinted."""
        sea = self.eng.entries.sea
        drop = None
        if self.card["eez"] and not self.region_question:
            drop = np.asarray([i for i, card in enumerate(sea.zone_card) if card == self.iso3], dtype=np.int64)
        return self._layer_polys(sea.zones, view, drop)

    def shelves_polys(self, view: P.View):
        layer = self.eng.entries.world.shelves
        if layer is None:
            return np.zeros(0, dtype=object)
        polys, _ = self._layer_polys(layer, view)
        return polys

    # --- water on a view ------------------------------------------------------------------------------------

    def water(self, view: P.View) -> dict:
        """The canvas's lakes: `union` (every lake at least `lake_min_px` across, the added Overture lakes drawn to
        the pixel), `band` (what the level did not punch: the band of Natural Earth's lakes and the added ones),
        `added`, and `floor` (the area a lake needs). Natural Earth's lakes an added one replaces are left out
        (`replaced`)."""
        key = (view.kind, view.crs, view.extent)
        if key in self._water:
            return self._water[key]
        floor = (self.spec.lake_min_px * view.mpp) ** 2
        lk = self.eng.entries.world.lakes
        parts = lk.levels[view.level]
        idx = P.cull(parts, *view.reach)
        idx = idx[lk.area_m2[parts.part_row[idx]] >= floor]
        polys, kept, _ = P.project_parts(parts, idx, view)
        lake_rows = parts.part_row[kept]
        replaced = self.replaced()
        if replaced:
            mine = ~np.isin(lake_rows, list(replaced))
            polys, lake_rows = polys[mine], lake_rows[mine]
        band = polys[lk.area_m2[lake_rows] < P.punch_floor(view.level)]
        added = self.added_lakes(view, floor)
        out = {"floor": floor, "union": P.union(list(polys) + added), "band": P.union(list(band) + added),
               "added": P.union(added)}
        for k in ("union", "band", "added"):
            if out[k] is not None:
                shapely.prepare(out[k])
        self._water[key] = out
        return out

    def _added_polygons(self, name: str) -> list:
        """One added lake's polygons and their areas: the store's, else the host's (a lake added since the store's
        entry was built)."""
        if name in self.sc.added:
            return self.sc.added[name]
        frame = self.eng.added_lake(name)
        return [(g, P.geodesic_area(P.areal(shapely.make_valid(g)))) for g in frame.geometry.values]

    def added_lakes(self, view: P.View, floor: float) -> list:
        """The lakes added to this card (``added_lakes``), at least `floor` m2, projected and drawn to the canvas's
        pixel (`render.to_pixel`), clipped to the padded canvas."""
        out = []
        names = self.card.get("added_lakes") or []
        tol = 0.25 * view.mpp / 111_320.0 * 0.5
        lon, lat, reach = view.reach
        for name in names:
            for g, area in self._added_polygons(name):
                if area < floor:
                    continue
                if not len(P.bbox_cull(np.asarray([shapely.bounds(g)]), lon, lat, reach)):
                    continue
                s = shapely.simplify(g, tol, preserve_topology=True)
                p = shapely.make_valid(P.project_geoms([s], view.crs)[0])
                p = render.to_pixel(P.areal(p), view.mpp)
                if self.card.get("lake_open"):
                    # Its sub-pixel arms dropped where they are most of it (`LAKE_OPEN_ALGORITHM_VERSION`).
                    p = render.lake_opened(p, view.mpp)
                    if p is None:
                        continue
                p = P.areal(shapely.clip_by_rect(shapely.make_valid(p), *view.padded()))
                if not p.is_empty:
                    out.append(p)
        return out

    def punch(self, polys: np.ndarray, rows: np.ndarray, mask) -> np.ndarray:
        """`render.punch` per row with the canvas's band: a row left with nothing is kept whole."""
        if mask is None or len(polys) == 0:
            return polys
        hit = shapely.intersects(mask, polys)
        if not hit.any():
            return polys
        out = polys.copy()
        out[hit] = shapely.difference(shapely.make_valid(out[hit]), mask)
        empty = shapely.is_empty(out)
        for r in np.unique(rows[hit]):
            mine = rows == r
            if empty[mine].all():
                out[mine] = polys[mine]
        return out

    # --- Natural Earth's lakes an added lake replaces ---------------------------------------------------------
    # On a card that draws an added lake, a Natural Earth lake at least `store.LAKE_REPLACED_MIN_SHARE` inside that
    # lake's polygon(s) is not drawn: left out of the canvas's water, its stored crossings and shares not drawn, and the
    # ground under it put back into the row that holds it - the row's own share of the lake (a sibling or own row), or
    # the whole lake (a world, cut or gap row, which store no share: measured 2026-11-08, each such row holds its
    # replaced lake whole) - so the ordinary punch draws the added lake out of it and the land outside is the land it
    # is. A card that replaces nothing (every unlisted card, Keurusselkä's) draws exactly as before.

    def replaced(self) -> frozenset:
        """The `Lakes` indices of the Natural Earth lakes this card's added lakes replace
        (`store.replaced_lakes`)."""
        if self._replaced is None:
            full = self.eng.entries.world.lakes.full
            self._replaced = frozenset(li for name in self.card.get("added_lakes") or []
                                       for li, _ in P.replaced_lakes(full, [g for g, _ in self._added_polygons(name)]))
        return self._replaced

    def _pieces_of(self, kind: str, row: int) -> list:
        """A row's lon/lat ground under the replaced lakes, as the row's healed geometry holds it: its stored share of
        each (a sibling or own row), else the whole lake. **Refuses** a world, cut or gap row holding a replaced lake
        only in part: such a row stores no share, and which part is its would be a guess."""
        key = (kind, int(row))
        if key not in self._pieces:
            replaced, out = self.replaced(), []
            if kind in ("siblings", "own"):
                store = self._cross_store(kind)
                for li, _area, _lines, share in (store.rows.get(int(row), ()) if store is not None else ()):
                    if li in replaced and share is not None:
                        out.append(share)
            else:
                layer = {"world": self.eng.entries.world.countries, "cut": self.pc.world_cut,
                         "gap": self.sc.gap_parts}[kind]
                full = self.eng.entries.world.lakes.full
                for li, a, ai in (layer.lakes[int(row)] if layer is not None and layer.lakes is not None else ()):
                    if li not in replaced:
                        continue
                    if ai < (1.0 - LAKE_WHOLE_SLACK) * a:
                        raise LookupError(f"{self.code}: the {kind} row {layer.labels[int(row)]} holds "
                                          f"{ai / a:.1%} of the replaced Natural Earth lake {li}, and a {kind} row "
                                          f"stores no share of it (Card.fill_back)")
                    g = full[li]
                    if layer.healed[int(row)] and shapely.bounds(g)[2] < 0:
                        g = shapely.affinity.translate(g, xoff=360.0)
                    out.append(g)
            self._pieces[key] = out
        return self._pieces[key]

    def _sibling_holders(self, row: int) -> list:
        """The other sibling rows holding a share of a replaced lake this sibling row holds."""
        store = self.sc.sib_crossings
        replaced = self.replaced()
        mine = {li for li, _a, _l, share in store.rows.get(int(row), ()) if li in replaced and share is not None}
        return [r for r, entries in store.rows.items() if r != int(row)
                and any(li in mine and share is not None for li, _a, _l, share in entries)]

    def _projected_pieces(self, view: P.View, key: tuple, clip: bool):
        """A row's pieces on the canvas, as one geometry: projected, made valid, clipped to the padded canvas (unless
        ``clip`` is off, as for the detail panel's region); None where none reaches it."""
        memo = (view.kind, view.crs, view.extent, key, clip)
        if memo not in self._view_pieces:
            lon, lat, reach = view.reach
            pieces = [g for g in self._pieces_of(*key)
                      if len(P.bbox_cull(np.asarray([shapely.bounds(g)]), lon, lat, reach))]
            out = None
            if pieces:
                p = P.areal(shapely.make_valid(P.project_geoms([shapely.union_all(pieces)], view.crs)[0]))
                if clip and not p.is_empty:
                    p = P.areal(shapely.clip_by_rect(p, *view.padded()))
                out = None if p.is_empty else p
            self._view_pieces[memo] = out
        return self._view_pieces[memo]

    def fill_back(self, view: P.View, polys: np.ndarray, rows: np.ndarray, keys, clip: bool = True):
        """``(polys, rows, keys)`` with each row's ground under the replaced lakes put back: its pieces
        (`_pieces_of`) grown by `store.LAKE_FILL_OVERLAP_PX`, so the level's simplified shore leaves no hairline,
        less the other sibling rows' own pieces, so a border through the lake stays one line; merged with the row's
        parts they meet, in the place of the first. Unchanged on a card that replaces nothing."""
        if not self.replaced() or not len(keys):
            return polys, rows, keys
        grow = P.LAKE_FILL_OVERLAP_PX * view.mpp
        keys = [tuple(k) for k in keys]
        groups: dict = {}
        for i, k in enumerate(keys):
            groups.setdefault(k, []).append(i)
        drop, insert = set(), {}
        for k, idx in groups.items():
            piece = self._projected_pieces(view, k, clip)
            if piece is None:
                continue
            grown = shapely.buffer(piece, grow)
            if k[0] == "siblings":
                others = [self._projected_pieces(view, ("siblings", r), clip) for r in self._sibling_holders(k[1])]
                others = [o for o in others if o is not None]
                if others:
                    grown = P.areal(shapely.difference(grown, shapely.union_all(others)))
            if grown.is_empty:
                continue
            touch = [i for i in idx if shapely.intersects(polys[i], grown)]
            merged = P.union([grown] + [polys[i] for i in touch])
            parts = list(P.explode_polygons([merged])) if merged is not None else []
            at = touch[0] if touch else idx[-1]
            drop.update(touch)
            insert.setdefault(at, []).extend(parts)
        if not insert:
            return polys, rows, keys
        new_polys, new_rows, new_keys = [], [], []
        for i in range(len(polys)):
            if i not in drop:
                new_polys.append(polys[i])
                new_rows.append(rows[i])
                new_keys.append(keys[i])
            for p in insert.get(i, ()):
                new_polys.append(p)
                new_rows.append(rows[i])
                new_keys.append(keys[i])
        out = np.empty(len(new_polys), dtype=object)
        out[:] = new_polys
        return out, np.asarray(new_rows, dtype=np.int64), new_keys

    def target_drawn(self, view: P.View, clip: bool = True) -> np.ndarray:
        """`target_polys` as the card draws its region: holding the ground of the lakes it replaces (`fill_back`)."""
        polys = self.target_polys(view, clip=clip)
        polys, _, _ = self.fill_back(view, polys, np.zeros(len(polys), dtype=np.int64),
                                     self.target_keys() * len(polys), clip=clip)
        return polys

    def _region_land_polys(self, view: P.View, geom, row: int = 0):
        """A lon/lat geometry as the map draws a world row: projected, simplified at the view's tolerance, cut to the
        padded canvas, one polygon a part: ``(polys, rows)``."""
        g = P.areal(shapely.make_valid(P.project_geoms([P.heal(geom)[0]], view.crs)[0]))
        g = P.areal(shapely.clip_by_rect(shapely.simplify(g, view.tolerance), *view.padded()))
        polys = P.explode_polygons([g]) if not g.is_empty else np.zeros(0, dtype=object)
        return polys, np.full(len(polys), row, dtype=np.int64)

    def cut_region_land(self, view: P.View, polys: np.ndarray, rows: np.ndarray):
        """The world layer on a region map less Natural Earth's copy of each `region_land` card and that card's own
        land, as the card's own world loses both: ``(polys, rows)``."""
        cuts = []
        for copy, own in self.region_land.values():
            for g in (copy, own):
                p, _ = self._region_land_polys(view, g)
                cuts.extend(p)
        if not cuts or len(polys) == 0:
            return polys, rows
        cut = shapely.union_all(cuts)
        hit = shapely.intersects(polys, cut)
        if not hit.any():
            return polys, rows
        near = (cut.buffer(self.cut_remnant_px * view.mpp) if self.cut_remnant_px is not None else None)
        out_p, out_r = [], []
        for g, r, h in zip(polys, rows, hit):
            parts = [g] if not h else [p for p in shapely.get_parts(P.areal(shapely.make_valid(g.difference(cut))))
                                      if not p.is_empty]
            if h and near is not None:
                remnants = [p for p in parts if near.contains(p)]
                self.cut_remnants += len(remnants)
                if self.drop_cut_remnants and remnants:
                    parts = [p for p in parts if not near.contains(p)]
            out_p += parts
            out_r += [r] * len(parts)
        return np.asarray(out_p + [None], dtype=object)[:-1], np.asarray(out_r, dtype=np.int64)

    # --- crossings ------------------------------------------------------------------------------------------

    def _cross_store(self, kind: str):
        return {"world": self.eng.entries.sea.world_crossings, "cut": self.sc.cut_crossings,
                "gap": self.sc.gap_crossings, "siblings": self.sc.sib_crossings,
                "own": self.sc.own_crossings}[kind]

    def stored_lines(self, view: P.View, keys, floor: float, share: bool = False) -> list:
        """The stored crossings (or shares) of these rows for the lakes the canvas draws, simplified at its level
        and projected."""
        out = []
        seen = set()
        replaced = self.replaced()
        for kind, r in keys:
            if (kind, r) in seen:
                continue
            seen.add((kind, r))
            store = self._cross_store(kind)
            if store is None:
                continue
            for li, area, lines, piece in store.rows.get(int(r), ()):
                g = piece if share else lines
                if g is None or area < floor or li in replaced:
                    continue
                out.append(g)
        return self._finish_lines(view, out, share)

    def _finish_lines(self, view: P.View, geoms: list, share: bool = False) -> list:
        """Lon/lat crossings (or shares) culled to the canvas, simplified at its level, projected."""
        tol = P.tolerance_deg(view.level)
        lon, lat, reach = view.reach
        out = []
        for g in geoms:
            if not len(P.bbox_cull(np.asarray([shapely.bounds(g)]), lon, lat, reach)):
                continue
            if tol > 0:
                g = shapely.simplify(g, tol, preserve_topology=share)
            out.append(g)
        if not out:
            return []
        projected = P.project_geoms(out, view.crs)
        if share:
            projected = [shapely.clip_by_rect(shapely.make_valid(p), *view.padded()) for p in projected]
        return [p for p in projected if not p.is_empty and all(map(math.isfinite, p.bounds))]

    def anon_lines(self, view: P.View, rows, floor: float) -> list:
        """The dissolved siblings' lake crossings (`_anonymise`): each sibling row's stored crossings less those it
        shares with another sibling row - a border between two siblings is inside the dissolved shape, and its
        line in a lake no longer drawn - in lon/lat, before simplification, so the two copies coincide."""
        store = self.sc.sib_crossings
        if store is None:
            return []
        per = {}
        replaced = self.replaced()
        for r in np.unique(rows):
            gs = [lines for li, area, lines, piece in store.rows.get(int(r), ())
                  if lines is not None and area >= floor and li not in replaced]
            if gs:
                per[int(r)] = shapely.union_all(gs)
        if not per:
            return []
        geoms = list(per.values())
        tree = shapely.STRtree(geoms)
        out = []
        for i, g in enumerate(geoms):
            others = [geoms[j] for j in tree.query(g) if j != i]
            if others:
                g = shapely.difference(g, shapely.buffer(shapely.union_all(others), 1e-7))
            if not g.is_empty:
                out.append(g)
        return self._finish_lines(view, out)

    def layer_lines(self, view: P.View, keys, polys, water: dict) -> list:
        """A land layer's lake crossings: stored per row, the anonymised layer's less its internal ones, and live
        against the added lakes."""
        if isinstance(keys, tuple) and keys and keys[0] == "anon":
            lines = self.anon_lines(view, keys[1], water["floor"])
        else:
            lines = self.stored_lines(view, keys, water["floor"])
        return lines + self.live_lines(polys, water["added"])

    def live_lines(self, polys, mask) -> list:
        """`borders_in_water` against the lakes no stored crossing holds (the added ones)."""
        if mask is None or len(polys) == 0:
            return []
        hit = shapely.intersects(mask, polys)
        if not hit.any():
            return []
        lines = shapely.intersection(shapely.boundary(polys[hit]), mask)
        return [g for g in lines if not g.is_empty]

    # --- the backfill -------------------------------------------------------------------------------------

    def gap_keep(self, view: P.View, rows: np.ndarray) -> set:
        """The gap parts (rows of `gap_parts`) `render.backfill` keeps on this canvas: the backfill table's width
        and distance where their LAEA scale bound decides, else the part's own projected width and its distance to
        the sea (the store's zones at the canvas's level, the card's own waters, clipped to the canvas). Proved on
        31 cards, 107,206 pieces, none decided otherwise (`proto/notes/BACKFILL_PROBE.md`)."""
        m = view.mpp
        limit = self.spec.backfill_max_px * m
        table = self.pc.gap_table or {"parts": [], "healed": False}
        tparts = table["parts"]
        tinted = self.card["eez"]
        lon0, lat0 = P.centre_of(view.crs)
        c0 = (math.radians(lon0), math.radians(lat0))
        keep = set()
        exact_rows = []          # need the part's own width
        sea_rows = []            # wide; need the distance to the sea
        area_m2 = self.sc.gap_parts.area_m2
        for r in np.unique(rows):
            r = int(r)
            parts = [tparts[i] for i in self.sc.gap_map[r]]
            area = sum(p["area"] for p in parts)
            matched = bool(parts) and abs(area_m2[r] - area) <= P.BACKFILL_AREA_MATCH * max(area, 1e-9)
            if not matched:
                exact_rows.append((r, None))
                continue
            cmax = rloc = 0.0
            for p in parts:
                lon, lat = map(math.radians, p["tile_centre"])
                cosc = math.sin(c0[1]) * math.sin(lat) + math.cos(c0[1]) * math.cos(lat) * math.cos(lon - c0[0])
                cmax = max(cmax, math.acos(max(-1.0, min(1.0, cosc))) + p["r_ang"])
                rloc = max(rloc, p["r_ang"])
            lo = math.cos(min(cmax, math.pi) / 2)
            hi = 1 / max(lo, 1e-9)
            meridian = any(p.get("meridian") for p in parts)
            healed = bool(table.get("healed"))
            thin = None
            if len(parts) == 1 and not meridian and not healed:
                w = parts[0]["w"]
                if w * hi * (1 + P.BACKFILL_EPS) <= limit:
                    thin = True
                elif w * lo * (1 - P.BACKFILL_EPS) > limit:
                    thin = False
            if thin is None:
                exact_rows.append((r, (parts, cmax, rloc)))
                continue
            if thin:
                keep.add(r)
                continue
            sea_rows.append((r, parts, cmax, rloc))
        # exact widths, one projection for all
        if exact_rows:
            geoms = shapely.make_valid(P.project_geoms([self.sc.gap_full[r] for r, _ in exact_rows], view.crs))
            for (r, info), g in zip(exact_rows, geoms):
                if g.is_empty or not g.length:
                    continue
                if 2 * g.area / g.length <= limit:
                    keep.add(r)
                elif info is None:
                    sea_rows.append((r, None, 0.0, 0.0))
                else:
                    sea_rows.append((r,) + info)
        undecided = []
        for r, parts, cmax, rloc in sea_rows:
            if parts is None:
                undecided.append(r)
                continue
            d = min(p["d_tint" if tinted else "d_plain"] for p in parts)
            if math.isinf(d):
                keep.add(r)
                continue
            reach = d / 6_371_000.0
            meridian = any(p.get("meridian") for p in parts)
            slack = P.BACKFILL_ABS_SLACK_M + (P.BACKFILL_MERIDIAN_SNAP_M if meridian else 0.0) + \
                (1.0 if table.get("healed") else 0.0)
            c_lo = math.cos(min(cmax + reach, math.pi) / 2)
            r_lo = math.cos(min(rloc + reach, math.pi) / 2)
            k_lo = c_lo * r_lo
            d_lo = d * k_lo * (1 - P.BACKFILL_EPS) - slack
            if d_lo > m:
                keep.add(r)
            else:
                undecided.append(r)
        if undecided:
            sea = self.sea(view)
            geoms = shapely.make_valid(P.project_geoms([self.sc.gap_full[r] for r in undecided], view.crs))
            for r, g in zip(undecided, geoms):
                if sea is None or sea.is_empty or g.distance(sea) > m:
                    keep.add(r)
        return keep

    def sea(self, view: P.View):
        """`render.sea_on` on the store: the zones on the canvas (less the card's country's where its own waters
        are tinted) and its own waters, at the canvas's level, clipped to the canvas."""
        key = ("sea", view.kind)
        if key in self._water:
            return self._water[key]
        zones, _ = self.zone_polys(view)
        pieces = list(zones)
        if self.card["eez"]:
            own = self.own_waters_polys(view)
            if own is not None:
                pieces += list(own)
        pieces = list(shapely.clip_by_rect(P.make_valid_within(np.asarray(pieces, dtype=object), view.extent),
                                           *view.extent)) if pieces else []
        sea = shapely.GeometryCollection([p for p in pieces if not p.is_empty])
        self._water[key] = sea
        return sea

    # --- draw ---------------------------------------------------------------------------------------------

    def land_layers(self, view: P.View, detached: bool = False):
        """[(role, polys, rows, crossing keys)] in `context`'s order: world, the parent gap (backfilled), siblings.
        On a detached card the parent is anonymised (`render._anonymise`): the gap drawn as `ANON_PARENT` (the
        world's style), the siblings dissolved into one shape in the world's style. Each layer's rows hold the
        ground of the Natural Earth lakes an added one replaces (`fill_back`)."""
        out = []
        wp, wr, wk = self.world_polys(view)
        wp, wr, wk = self.fill_back(view, wp, wr, wk)
        out.append((render.WORLD, wp, wr, wk))
        if not self.is_country:
            gp, gr = self.gap_polys(view)
            if len(gp):
                kept = self.gap_keep(view, gr)
                sel = np.isin(gr, list(kept)) if kept else np.zeros(len(gr), dtype=bool)
                gp, gr = gp[sel], gr[sel]
            gp, gr, gk = self.fill_back(view, gp, gr, [("gap", int(r)) for r in gr])
            out.append((render.ANON_PARENT if detached else render.PARENT, gp, gr, gk))
            sp, sr = self.sibling_polys(view)
            sp, sr, _ = self.fill_back(view, sp, sr, [("siblings", int(r)) for r in sr])
            if detached and len(sp):
                dissolved = P.union(list(sp))
                parts = P.explode_polygons([dissolved]) if dissolved is not None else np.zeros(0, dtype=object)
                out.append((render.WORLD, parts, np.zeros(len(parts), dtype=np.int64), ("anon", sr)))
            else:
                out.append((render.SIBLINGS, sp, sr, [("siblings", int(r)) for r in sr]))
        return out

    def target_keys(self):
        _, row, which = self._layer_of_target()
        return [(which, row)]

    def draw(self, plan: dict, out: Path, svg: Path | None = None, part: str | None = None,
             share_locator: bool = True, overview: tuple | None = None) -> dict:
        """The card's map from its decided plan, written to ``out`` (and ``svg``, the same figure). ``part`` draws
        one of the two halves a frame's cards are stacked from:
        ``"base"`` the main map with the card's region in the sibling layer and none of its own layers, and the
        locator's context where it is centred on the frame - no detail panel; ``"overlay"`` on a transparent
        canvas of the same size what is the card's own: its lakes' tint, its region, its lake edges, the detail
        panel's frame or the ring, the whole detail panel, and on a centred locator (``share_locator``) its region
        and dot, else its whole locator. Composited, base and overlay are the whole card, which the host
        checks on the pixels.

        ``overview`` (a question map's ``(crs, extent)``) draws, in the locator's place, that whole map in one land
        fill with this canvas's outline: a click card's zoomed tile."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if part not in (None, "base", "overlay"):
            raise ValueError(f"unknown part {part!r}")
        base, overlay = part == "base", part == "overlay"
        self._as_sibling = base
        spec = self.spec
        main: P.View = plan["main"]
        width_px, height_px = plan["width_px"], plan["height_px"]
        layout = plan["layout"]
        total_width_px = layout["width"]
        extent = main.extent
        mpp = main.mpp
        fig = plt.figure(figsize=(total_width_px / spec.dpi, height_px / spec.dpi), dpi=spec.dpi)
        ax = fig.add_axes([0, 0, width_px / total_width_px, 1])
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.set_xlim(extent[0], extent[2])
        ax.set_ylim(extent[1], extent[3])
        try:
            water = self.water(main)
            band = water["band"]
            # The disputed areas and line changes this canvas draws, for a listed card only.
            disputed = self.overlays is not None or self.border_lines is not None
            shown_overlays = render.overlays_on_canvas(self.overlays, main.crs, extent, mpp, spec) if disputed else []
            shown_lines = render.lines_on_canvas(self.border_lines, main.crs, extent, mpp, spec) if disputed else []
            erase = render._erase_strip(shown_lines, mpp)
            land_drawn: list | None = [] if shown_overlays else None
            n_layers = 0
            # 0: the maritime borders (`eez` layer), unpunched outlines - drawn once the land above them is known
            zp, _ = self.zone_polys(main)
            n_layers += 1
            opaque: list = []           # the land fills drawn opaque over the sea layers (`seaside_cover`)
            sea_fills: list = []        # the waters tinted under the land, in their drawing order
            own_land: list = []         # the card's own country, for the border lines' weighting
            for role, polys, rows, keys in ([] if overlay else self.land_layers(main, plan["detached"])):
                order = n_layers
                n_layers += 1
                if len(polys) == 0:
                    continue
                if role in render.BORDER_OWN_ROLES:
                    own_land.extend(polys)
                style = render._context_style(role, spec)
                alpha = render._context_alpha(role, spec)
                if base and self.region_question and role == render.WORLD and self.region_land:
                    polys, rows = self.cut_region_land(main, polys, rows)
                punched = self.punch(polys, rows, band)
                tags = None
                if base and self.tag_regions and role == render.SIBLINGS:
                    code_of = {i: code for code, (w, i) in self.pc.own_of.items() if w == "siblings"}
                    tags = [code_of.get(int(r)) for r in rows]
                elif base and self.tag_regions and self.region_question and role == render.WORLD:
                    labels = self.eng.entries.world.countries.labels
                    tags = [labels[int(r)] if 0 <= int(r) < len(labels) else None for r in rows]
                draw_polygons(ax, punched, style["facecolor"], style["edgecolor"], style["linewidth"], alpha,
                              1 + order, tags)
                draw_lines(ax, self.layer_lines(main, keys, polys, water), style["edgecolor"], style["linewidth"],
                           alpha, 1 + order)
                if land_drawn is not None:
                    land_drawn.extend(punched)
                if alpha is None or alpha >= 1.0:
                    opaque.extend(punched)
                if erase is not None:
                    # Between this layer and the next: its fill over the strip, its stroke gone (G9).
                    render._paint_strip(ax, list(punched), erase, style["facecolor"], alpha, 1 + order + 0.5)
                if role == render.SIBLINGS:
                    self.paint_claimed_ground(ax, main, punched, rows, 1 + order + 0.6)
            if self.region_question and base:
                # The card's own country, which its world layer leaves out, in the world's style beside the others.
                drawn = self.target_drawn(main)
                drawn = self.punch(drawn, np.zeros(len(drawn), dtype=np.int64), band)
                style = render._context_style(render.WORLD, spec)
                alpha = render._context_alpha(render.WORLD, spec)
                draw_polygons(ax, drawn, style["facecolor"], style["edgecolor"], style["linewidth"], alpha, 1,
                              [self.code] * len(drawn))
                opaque.extend(drawn)
                # The cards whose land is not Natural Earth's, where its copy was cut (Peter I, Serranilla Bank).
                for code, (_, own) in sorted(self.region_land.items()):
                    if code == self.code:
                        continue
                    land = self.punch(*self._region_land_polys(main, own), band)
                    draw_polygons(ax, land, style["facecolor"], style["edgecolor"], style["linewidth"], alpha, 1,
                                  [code] * len(land))
                    opaque.extend(land)
            own_fill = None
            if plan["eez"] and not overlay and not self.region_question:
                own = self.own_waters_polys(main)
                if own is not None:
                    sea_fills.append(own)
                    own_fill = own
            own_union = None
            for zone in ([] if (overlay or self.region_question) else plan["tinted_zones"]):
                g = shapely.make_valid(P.project_geoms([P.heal(zone)[0]], main.crs)[0])
                g = shapely.simplify(g, main.tolerance)
                if own_fill is not None and len(own_fill):
                    # Less the card's own waters where they overlap, so no sea is tinted twice
                    # (`render.ZONE_LESS_OWN_ALGORITHM_VERSION`); a zone overlapping nothing is drawn as before.
                    if own_union is None:
                        own_union = shapely.make_valid(shapely.union_all(np.asarray(own_fill, dtype=object)))
                    if g.intersects(own_union) and g.intersection(own_union).area > 0:
                        g = shapely.make_valid(shapely.difference(g, own_union))
                sea_fills.append(P.explode_polygons([g]))
            # On the base the region is in the sibling layer, drawn above; it has no layers of its own.
            target = np.zeros(0, dtype=object) if base else self.target_drawn(main)
            target_punched = self.punch(target, np.zeros(len(target), dtype=np.int64), band)
            if spec.highlight_alpha is None or spec.highlight_alpha >= 1.0:
                opaque.extend(target_punched)
            if not overlay:
                # The sea layers under the land, less the coast the land covers (`seaside_cover`).
                cover = seaside_cover(opaque, mpp)
                style = render._context_style(render.EEZ_BORDERS, spec)
                if cover is None:
                    draw_polygons(ax, zp, "none", style["edgecolor"], style["linewidth"],
                                  render._context_alpha(render.EEZ_BORDERS, spec), 1 + 0)
                else:
                    draw_lines(ax, seaside_lines(zp, cover), style["edgecolor"], style["linewidth"],
                               render._context_alpha(render.EEZ_BORDERS, spec), 1 + 0)
                for polys in sea_fills:
                    if cover is not None:
                        polys = seaside_fill(polys, cover, mpp)
                    draw_polygons(ax, polys, spec.eez_fill, spec.eez_edge, spec.eez_linewidth, spec.eez_alpha, 0.5)
            z_top = 1 + n_layers + 1
            if not base:
                own_water = self.stored_lines(main, self.target_keys(), water["floor"], share=True)
                if water["added"] is not None and len(target):
                    own_water += [g for g in shapely.intersection(shapely.make_valid(target), water["added"])
                                  if not g.is_empty]
                draw_polygons(ax, P.explode_polygons(own_water), spec.eez_fill, "none", None, spec.eez_alpha,
                              z_top)
                draw_polygons(ax, target_punched, spec.highlight_fill, spec.highlight_edge,
                              spec.highlight_linewidth, spec.highlight_alpha, z_top)
            if not overlay:
                self.draw_shelves(ax, main, water, z_top + 0.5)
            if not base:
                lake_borders = self.stored_lines(main, self.target_keys(), water["floor"]) + \
                    self.live_lines(target, water["added"])
                draw_lines(ax, lake_borders, spec.highlight_edge, spec.highlight_linewidth, None, 1 + n_layers + 3)
            if shown_overlays and not overlay:
                land_drawn.extend(target_punched)
                render._draw_overlays(ax, shown_overlays, extent, mpp, render.OVERLAY_ZORDER_MAIN, spec, land_drawn,
                                      own=list(target_punched))
            if shown_lines and not overlay:
                own = render.own_ground(own_land + list(self.target_drawn(main)), shown_overlays)
                render._draw_border_lines(ax, shown_lines, render.LINES_ZORDER_MAIN, spec, own, mpp)
            if overlay and self.card.get("overlay_above"):
                # What the whole map draws above the highlight, again above the overlay's.
                above = self.above_highlight(plan, water, target_punched)
                if above["overlays"]:
                    render._draw_overlays(ax, above["overlays"], extent, mpp, render.OVERLAY_ZORDER_MAIN, spec,
                                          above["land"], clip=above["clip"], own=list(target_punched))
                if above["lines"]:
                    render._draw_border_lines(ax, above["lines"], render.LINES_ZORDER_MAIN, spec, above["own"], mpp,
                                              clip=above["clip"])
            ax.set_xlim(extent[0], extent[2])
            ax.set_ylim(extent[1], extent[3])
            with_marker = plan["marker_radius"] is not None
            detail_subject = plan["detail_subject"]
            detail_framed = plan["with_detail"] and not base and self.frame_wanted(plan) and render._draw_panel_frame(
                ax, render.frame_outline(detail_subject[2], detail_subject[1], main.crs), mpp, spec, 40,
                clip=bool(self.card.get("frame_clip")))
            if detail_framed:
                with_marker = False
            elif with_marker and not self.coarse_ring_wanted(plan):
                with_marker = False
            if with_marker and plan["visible"].centre is not None and not base:
                render._draw_marker_ring(ax, plan["visible"].centre, plan["marker_radius"], mpp, spec)
            if self.card.get("part_rings") and not base:
                # The parts the frame or ring leaves out, ringed (`PART_RINGS_ALGORITHM_VERSION`).
                for centre, radius in self.part_rings(plan, bool(detail_framed), with_marker):
                    render._draw_marker_ring(ax, centre, radius, mpp, spec)
            if plan["with_detail"] and not base:
                self.draw_detail(fig, plan, tuple(layout["detail"]))
            if overview is not None:
                self.draw_overview(fig, plan, tuple(layout["locator"]), overview)
            elif plan["with_inset"]:
                rect = tuple(layout["locator"])
                if base:
                    if plan["locator_centred"]:
                        self.draw_locator(fig, plan, rect, part="base")
                elif overlay and plan["locator_centred"] and share_locator:
                    self.draw_locator(fig, plan, rect, part="overlay")
                else:
                    self.draw_locator(fig, plan, rect)
            out.parent.mkdir(parents=True, exist_ok=True)
            background = {"transparent": spec.background_alpha == 0.0,
                          "facecolor": "none" if spec.background_alpha == 0.0 else "white", "pad_inches": 0}
            # An SVG is the same figure through the lean writer (`svgmap`). Byte-stable.
            from . import svgmap
            if out.suffix.lower() == ".svg":
                svgmap.save(fig, out, dpi=spec.dpi, **background)
            else:
                fig.savefig(out, dpi=spec.dpi, **background)
                if svg is not None:
                    svgmap.save(fig, svg, dpi=spec.dpi, **background)
        finally:
            plt.close(fig)
        # FrameInfo: measured on the full target punched by the main canvas's water (`describe`).
        info = describe(self.target_full(main.crs), water["union"], extent, plan["with_inset"], with_marker,
                        plan["eez"], plan["with_detail"])
        return {"width": total_width_px, "height": height_px, **info.as_dict(), CANVASES_KEY: plan["canvases"],
                **signatures(plan, self.is_country)}

    # --- the frame or the ring, and what a stacked card's overlay redraws above its highlight ------------------
    def _main_frame(self, plan: dict):
        """The detail panel's frame carried onto the main map, and the panel's metres per pixel."""
        subject, main = plan["detail_subject"], plan["main"]
        detail = (plan["canvases"].get("detail") or {}).get("mpp")
        return render.frame_outline(subject[2], subject[1], main.crs), detail

    def part_rings(self, plan: dict, framed: bool, ringed: bool) -> list:
        """`render.part_rings` on the card's main map: its land's parts on the canvas, with the drawn frame
        (``framed``) and ring (``ringed``) as the marks."""
        from shapely.geometry import Point, Polygon

        main = plan["main"]
        target = self.target_full(main.crs)
        if target is None or target.is_empty:
            return []
        land = P.areal(shapely.make_valid(shapely.clip_by_rect(shapely.make_valid(target), *main.extent)))
        parts = [p for p in shapely.get_parts(land) if not p.is_empty]
        marks = []
        if framed:
            outline, _ = self._main_frame(plan)
            if outline is not None:
                marks.append(outline if outline.geom_type in ("Polygon", "MultiPolygon") else Polygon(outline.coords))
        if ringed and plan["visible"].centre is not None and plan["marker_radius"] is not None:
            marks.append(Point(plan["visible"].centre).buffer(plan["marker_radius"] * main.mpp))
        return render.part_rings(parts, main.mpp, plan["width_px"], plan["height_px"], marks, self.spec)

    def frame_wanted(self, plan: dict) -> bool:
        """Whether the main map may draw the detail frame: always, but on a ``frame_ring`` card, only
        where `render.main_frame_drawn` says so (the ring otherwise)."""
        if not self.card.get("frame_ring"):
            return True
        outline, detail_mpp = self._main_frame(plan)
        return render.main_frame_drawn(outline, plan["main"].mpp, plan["marker_radius"], detail_mpp,
                                       self.spec.highlight_ring_px)

    def coarse_ring_wanted(self, plan: dict) -> bool:
        """Whether the main map may draw the ring where no frame is drawn: always, but on a ``frame_ring`` card
        whose panel is no finer than the map, only an ordinary ring (`render.coarse_ring_drawn`)."""
        if not (self.card.get("frame_ring") and plan["with_detail"]):
            return True
        _outline, detail_mpp = self._main_frame(plan)
        if not render.panel_coarse(plan["main"].mpp, detail_mpp):
            return True
        return render.coarse_ring_drawn(plan["marker_radius"], self.spec)

    def frame_ring_change(self, plan: dict) -> bool:
        """Whether `render.main_frame_drawn` changes this card's main map: the frame drawn without it (at least
        `PANEL_FRAME_MIN_PX`) and not under the rule. What the host measures for its list."""
        if not plan["with_detail"]:
            return False
        outline, detail_mpp = self._main_frame(plan)
        if outline is None:
            return False
        b = outline.bounds
        if max(b[2] - b[0], b[3] - b[1]) / plan["main"].mpp < render.PANEL_FRAME_MIN_PX:
            return False
        return not render.main_frame_drawn(outline, plan["main"].mpp, plan["marker_radius"], detail_mpp,
                                           self.spec.highlight_ring_px)

    def above_highlight(self, plan: dict, water: dict, target_punched) -> dict:
        """What the whole main map draws above the highlight, decided as `draw` decides it on the whole canvas, and the
        canvas polygon a stacked card's overlay redraws it in (`render.above_highlight_clip`): ``overlays`` and their
        ``land``, ``lines`` and the ``own`` ground that weights them, ``clip``."""
        spec, main = self.spec, plan["main"]
        extent, mpp = main.extent, main.mpp
        out = {"overlays": [], "lines": [], "land": None, "own": None, "clip": None}
        if self.overlays is None and self.border_lines is None:
            return out
        clip = render.above_highlight_clip(target_punched, mpp, spec)
        if clip is None:
            return out
        shown_overlays = render.overlays_on_canvas(self.overlays, main.crs, extent, mpp, spec)
        shown_lines = render.lines_on_canvas(self.border_lines, main.crs, extent, mpp, spec)
        land, own_land = [], []
        for role, polys, rows, _keys in self.land_layers(main, plan["detached"]):
            if len(polys) == 0:
                continue
            if role in render.BORDER_OWN_ROLES:
                own_land.extend(polys)
            land.extend(self.punch(polys, rows, water["band"]))
        land.extend(target_punched)
        shapely.prepare(clip)
        out["clip"] = clip
        out["land"] = land
        out["overlays"] = [o for o in shown_overlays if render._on_land(o[2], land).intersects(clip)]
        if shown_lines:
            # Weighted on every shown overlay, as the whole map weights them (`own_ground`), not only those redrawn.
            out["own"] = render.own_ground(own_land + list(self.target_drawn(main)), shown_overlays)
            out["lines"] = [x for x in shown_lines if x[2].intersects(clip)]
        return out

    def above_highlight_px(self, plan: dict) -> dict:
        """``{"lines": px, "overlays": px2}``: how much line (canvas px of length) and overlay ground (px2) a stacked card's
        overlay would redraw above its highlight. What the host measures for its list, through `above_highlight`."""
        main = plan["main"]
        water = self.water(main)
        target = self.target_drawn(main)
        target_punched = self.punch(target, np.zeros(len(target), dtype=np.int64), water["band"])
        above = self.above_highlight(plan, water, target_punched)
        clip, mpp = above["clip"], main.mpp
        if clip is None:
            return {"lines": 0.0, "overlays": 0.0}
        lines = sum(g.intersection(clip).length for _n, _l, g in above["lines"]) / mpp
        # A paint-out alone (`render.PAINT_ONLY`) paints only the card's own land.
        ground = sum(render._on_land(g, list(target_punched) if s.endswith(render.PAINT_ONLY) else above["land"])
                     .intersection(clip).area for _k, s, g in above["overlays"])
        return {"lines": round(float(lines), 1), "overlays": round(float(ground / mpp ** 2), 1)}

    def draw_shelves(self, ax, view: P.View, water: dict, z: float):
        polys = self.shelves_polys(view)
        if not len(polys):
            return
        if water["union"] is not None:
            polys = np.asarray([p for p in shapely.difference(shapely.make_valid(polys), water["union"])
                                if not p.is_empty], dtype=object)
        colour, alpha = render.SHELF_TINT
        draw_polygons(ax, P.explode_polygons(polys), colour, "none", 0.0, alpha, z)

    def panel_context(self, ax, view: P.View, water: dict, by_role: bool, lake_borders: bool, detached: bool,
                      erase=None, collect: list | None = None, own: list | None = None):
        spec = self.spec
        for role, polys, rows, keys in self.land_layers(view, detached):
            if len(polys) == 0:
                continue
            if own is not None and role in render.BORDER_OWN_ROLES:
                own.extend(polys)
            if by_role:
                style = render._context_style(role, spec)
                fill, edge, alpha = style["facecolor"], style["edgecolor"], render._context_alpha(role, spec)
            else:
                fill, edge, alpha = spec.inset_land_fill, spec.inset_land_edge, 1.0
            punched = self.punch(polys, rows, water["band"])
            draw_polygons(ax, punched, fill, edge, spec.inset_linewidth * 0.5, alpha, 1)
            if collect is not None:
                collect.extend(punched)
            if erase is not None:
                render._paint_strip(ax, list(punched), erase, fill, alpha, 1)
            if lake_borders:
                draw_lines(ax, self.layer_lines(view, keys, polys, water), edge, spec.inset_linewidth * 0.5, alpha,
                           1)
            if by_role and role == render.SIBLINGS:
                self.paint_claimed_ground(ax, view, punched, rows, 1)

    def panel_inputs(self, detached: bool) -> dict:
        """What `render._draw_detail_panel` is fed for a wrapped panel, from the card's panel entry: the context
        layers (anonymised for a detached card), the stored Overture readers, the shelves where they reach it; the
        card's own geometry and waters from its supply entry; the panel's zoom row from the host's lists."""
        from .render import ContextLayer

        if self._panel_entry is None:
            self._panel_entry = self.eng.entries.panel(self.code)
        e = self._panel_entry
        readers = e["readers"]
        zoom_row = self.card.get("panel_zoom")
        panel_zoom = None
        if zoom_row is not None:
            overture = zoom_row.get("context") == "overture"
            panel_zoom = render.PanelZoom(floor_m=float(zoom_row["floor_km"]) * 1000.0,
                                          coast=readers["coast"] if overture else None,
                                          reefs=readers["reefs"] if overture else None,
                                          frame_point=self.eng.frame_point(zoom_row))
        return {"geometry": self.card["geometry"],
                "layers": [ContextLayer(frame=f, role=r) for r, f in (e["anon_layers"] if detached else e["layers"])],
                "eez_geometry": self.own_zone(), "panel_water": readers.get("panel_water"), "panel_zoom": panel_zoom,
                "lakes": None, "ice_shelves": e["ice_shelves"], "panel_rings": bool(self.card.get("panel_rings")),
                "entry": e}

    def draw_detail_stored(self, fig, plan: dict, rect):
        """`render._draw_detail_panel` (a deeper panel on Overture's coast, a panel drawing Overture's water) on the
        canvas this engine decided, fed from the card's panel entry (`panel_inputs`). Refuses a panel whose reach
        leaves what the entry kept (`store.panel_covers`): it would miss context the entry never held."""
        t = self.panel_inputs(plan["detached"])
        subject, _crs, extent = plan["detail_subject"]
        reach = render.detail_reach(subject, extent)
        if not P.panel_covers(t["entry"], reach):
            raise LookupError(f"{self.code}: the detail panel's reach {reach} leaves its panel entry's "
                              f"{t['entry']['reach']} (rebuild its {self.iso3} panel entry)")
        layers = t["layers"]
        disputed = self.overlays is not None or self.border_lines is not None
        render._draw_detail_panel(
            fig, t["geometry"], layers, self.spec, rect, plan["detail_subject"], t["lakes"],
            own_zone=t["eez_geometry"], panel_water=t["panel_water"],
            **({"overlays": self.overlays, "border_lines": self.border_lines} if disputed else {}),
            ice_shelves=t["ice_shelves"],
            **({"reefs": plan["reefs"]} if plan["reefs"] is not None else {}),
            panel_rings=t["panel_rings"],
            **({"panel_zoom": t["panel_zoom"]} if t["panel_zoom"] is not None else {}),
            code=self.code, own_water_cards=self.eng.lists.panel_own_water_cards,
            lake_edge_cards=self.eng.lists.panel_lake_edge_cards,
        )

    def draw_detail(self, fig, plan: dict, rect):
        if self.wrap_panel:
            return self.draw_detail_stored(fig, plan, rect)
        spec = self.spec
        subject, crs, extent = plan["detail_subject"]
        panel_px = max(1.0, rect[2] * fig.get_size_inches()[0] * spec.dpi)
        view = P.View("detail", crs, extent, (extent[2] - extent[0]) / panel_px, render.detail_reach(subject, extent))
        ax = render._panel_axes(fig, rect, extent, spec)
        water = self.water(view)
        disputed = self.overlays is not None or self.border_lines is not None
        mpp = view.mpp
        shown_overlays = render.overlays_on_canvas(self.overlays, crs, extent, mpp, spec) if disputed else []
        shown_lines = render.lines_on_canvas(self.border_lines, crs, extent, mpp, spec) if disputed else []
        land: list | None = [] if shown_overlays else None
        own_land: list | None = [] if shown_lines else None
        self.panel_context(ax, view, water, by_role=True, lake_borders=True, detached=plan["detached"],
                           erase=render._erase_strip(shown_lines, mpp), collect=land, own=own_land)
        region = self.target_drawn(view, clip=False)
        own_water = self.stored_lines(view, self.target_keys(), water["floor"], share=True)
        if water["added"] is not None and len(region):
            own_water += [g for g in shapely.intersection(shapely.make_valid(region), water["added"])
                          if not g.is_empty]
        lake_edges = self.stored_lines(view, self.target_keys(), water["floor"]) + \
            self.live_lines(region, water["added"])
        punched = self.punch(region, np.zeros(len(region), dtype=np.int64), water["band"])
        draw_polygons(ax, P.explode_polygons(own_water), spec.eez_fill, "none", None, spec.eez_alpha, 4)
        if plan["reefs"] is not None:
            # A bank's reef, under the region in `REEF_STYLE`.
            reef = P.areal(shapely.make_valid(P.project_geoms([P.heal(plan["reefs"])[0]], crs)[0]))
            reef = P.areal(shapely.make_valid(reef.intersection(box(*extent))))
            if not reef.is_empty:
                fill, alpha, edge, width = render.REEF_STYLE
                reef = shapely.simplify(reef, view.tolerance)
                draw_polygons(ax, [reef], fill, "none", None, alpha, 4.5)
                draw_lines(ax, [shapely.boundary(reef)], edge, width * 72.0 / spec.dpi, None, 4.6)
        draw_polygons(ax, punched, spec.highlight_fill, spec.highlight_edge, spec.highlight_linewidth, None, 5)
        self.draw_shelves(ax, view, water, 5.5)
        draw_lines(ax, lake_edges, spec.highlight_edge, spec.highlight_linewidth, None, 6)
        enclosure = water_geom = None
        if self.card.get("panel_rings"):
            enclosure = self.target_full(crs)
            water_geom = water["union"]
        projected = P.union(list(punched)) if len(punched) else None
        if projected is not None:
            shapes = contour_shapes(projected, view.mpp, spec, enclosure, water_geom)
            draw_polygons(ax, P.explode_polygons(shapes), "none", spec.highlight_ring_color,
                          spec.highlight_ring_linewidth, None, 6)
        if shown_overlays:
            land.extend(punched)
            render._draw_overlays(ax, shown_overlays, extent, mpp, render.OVERLAY_ZORDER_PANEL, spec, land,
                                  own=list(punched))
        if shown_lines:
            render._draw_border_lines(ax, shown_lines, render.LINES_ZORDER_PANEL, spec,
                                      render.own_ground(own_land + list(region), shown_overlays), mpp)
        ax.set_xlim(extent[0], extent[2])
        ax.set_ylim(extent[1], extent[3])

    def draw_overview(self, fig, plan: dict, rect, overview: tuple):
        """A zoomed tile's gutter: the whole question
        map ``overview`` = ``(crs, extent)`` on the locator's white panel, all land one neutral fill, the tile's own
        canvas outlined in the ring's dark red - a crop of that map, so an upright rectangle. Nothing marks a region."""
        spec = self.spec
        crs, extent = overview
        ax = render._panel_axes(fig, rect, extent, spec)
        panel_px = max(1.0, rect[2] * fig.get_size_inches()[0] * spec.dpi)
        view = P.View("overview", crs, extent, (extent[2] - extent[0]) / panel_px)
        water = self.water(view)
        self.panel_context(ax, view, water, by_role=False, lake_borders=False, detached=False)
        if self.region_question:
            drawn = self.target_drawn(view)
            draw_polygons(ax, self.punch(drawn, np.zeros(len(drawn), dtype=np.int64), water["band"]),
                          spec.inset_land_fill, spec.inset_land_edge, spec.inset_linewidth * 0.5, 1.0, 1)
        self.draw_shelves(ax, view, water, 6.5)
        main = plan["main"]
        outline = render.frame_outline(main.extent, main.crs, crs)
        # The box's size as drawn (`render.panel_drawn_mpp`, OVERVIEW_FRAME_VERSION 2): the panel's axes shrink to the
        # whole map's shape, so ``view.mpp``, taken from the gutter's width, can be finer than the drawing.
        w_in, h_in = fig.get_size_inches()
        drawn_mpp = render.panel_drawn_mpp(extent, rect, (w_in * spec.dpi, h_in * spec.dpi))
        if outline is not None:
            b = outline.bounds
            # Read by the host's guard on the maps whose preview must show the tile's box.
            self.overview_frame_px = max(b[2] - b[0], b[3] - b[1]) / drawn_mpp
        render._draw_panel_frame(ax, outline, drawn_mpp, spec, 7, min_px=render.OVERVIEW_FRAME_MIN_PX)
        ax.set_xlim(extent[0], extent[2])
        ax.set_ylim(extent[1], extent[3])

    def draw_locator(self, fig, plan: dict, rect, part: str | None = None):
        """The locator panel; ``part`` as `draw`'s: ``"base"`` its panel, context, shelves and the main map's frame,
        ``"overlay"`` the region and its dot on a transparent panel of the same box."""
        spec = self.spec
        crs, extent, (cx, cy), reach = plan["locator"]
        if part == "overlay":
            ax = fig.add_axes(rect, zorder=50, facecolor="none")
            ax.set_axis_off()
            ax.set_aspect("equal")
            ax.set_xlim(extent[0], extent[2])
            ax.set_ylim(extent[1], extent[3])
        else:
            ax = render._panel_axes(fig, rect, extent, spec)
        panel_px = max(1.0, rect[2] * fig.get_size_inches()[0] * spec.dpi)
        view = P.View("locator", crs, extent, (extent[2] - extent[0]) / panel_px, reach)
        water = self.water(view)
        if part != "overlay":
            self.panel_context(ax, view, water, by_role=False, lake_borders=False, detached=plan["detached"])
        if part == "base":
            self.draw_shelves(ax, view, water, 6.5)
            main = plan["main"]
            render._draw_panel_frame(ax, render.frame_outline(main.extent, main.crs, crs), view.mpp, spec, 7)
            ax.set_xlim(extent[0], extent[2])
            ax.set_ylim(extent[1], extent[3])
            return
        xs, ys, extra = cx, cy, {}
        if plan["dots"]:
            at = P.project_geoms([shapely.Point(x, y) for x, y in plan["dots"]], crs)
            xs, ys, extra = [p.x for p in at], [p.y for p in at], {"linestyle": "none"}
        ax.plot(xs, ys, **extra, marker="o", markersize=spec.inset_marker_px * 72.0 / spec.dpi,
                markerfacecolor=spec.highlight_fill, markeredgecolor=spec.highlight_edge,
                markeredgewidth=spec.highlight_linewidth, zorder=5)
        region = self.target_polys(view, plain=True)
        draw_polygons(ax, region, spec.highlight_fill, spec.highlight_edge, spec.highlight_linewidth * 0.6, None, 6)
        if part == "overlay":
            ax.set_xlim(extent[0], extent[2])
            ax.set_ylim(extent[1], extent[3])
            return
        self.draw_shelves(ax, view, water, 6.5)
        main = plan["main"]
        render._draw_panel_frame(ax, render.frame_outline(main.extent, main.crs, crs), view.mpp, spec, 7)
        ax.set_xlim(extent[0], extent[2])
        ax.set_ylim(extent[1], extent[3])


# --- drawing ------------------------------------------------------------------------------------------------
# One matplotlib collection per drawn layer, drawn as geopandas drew it: geopandas' `plot` gives each polygon its
# own `PathPatch` (`Path.make_compound_path` of its rings, each `closed=True`) in one `PatchCollection` with the
# layer's alpha; a `PathCollection` of the same paths in the same order fills and strokes the same pixels without a
# patch object per polygon. Lines go into one `LineCollection`, as `_plot_linestring_collection` puts them.

def _parts_in_order(geoms, keep_types) -> np.ndarray:
    """Every simple part of the geometries, in their order (`get_parts` keeps a multi part's parts in place, as
    geopandas explodes them)."""
    parts = np.asarray([g for g in geoms if g is not None], dtype=object)
    if parts.size == 0:
        return np.zeros(0, dtype=object)
    while (shapely.get_type_id(parts) >= 4).any():
        parts = shapely.get_parts(parts)
    t = shapely.get_type_id(parts)
    return parts[np.isin(t, keep_types) & ~shapely.is_empty(parts)]


def polygon_paths(geoms) -> list:
    from matplotlib.path import Path as MPath

    polys = _parts_in_order(geoms, [3])
    if len(polys) == 0:
        return []
    # matplotlib fills by the nonzero rule, so a hole wound as its shell is painted; no step before this one keeps the
    # winding (`clip_by_rect` rebuilds a cut shell clockwise and copies its holes as they come; 2026-11-05)
    polys = shapely.orient_polygons(polys)
    _, coords, (ring_off, part_off) = shapely.to_ragged_array(polys, include_z=False)
    paths = []
    for p in range(len(part_off) - 1):
        r0, r1 = part_off[p], part_off[p + 1]
        v0, v1 = ring_off[r0], ring_off[r1]
        codes = np.full(v1 - v0, MPath.LINETO, dtype=np.uint8)
        codes[ring_off[r0:r1] - v0] = MPath.MOVETO
        codes[ring_off[r0 + 1:r1 + 1] - v0 - 1] = MPath.CLOSEPOLY
        paths.append(MPath(coords[v0:v1], codes))
    return paths


def draw_polygons(ax, geoms, facecolor, edgecolor, linewidth, alpha, zorder, tags=None) -> None:
    """``tags``, one per geometry, ride on the paths as matplotlib urls (``wif:<code>``), which the lean SVG writer
    writes as each region's own tagged fill (`svgmap`, the click card's question base) and Agg ignores."""
    from matplotlib.collections import PathCollection

    if tags is None:
        paths = polygon_paths(geoms)
        urls = None
    else:
        paths, urls = [], []
        for g, tag in zip(geoms, tags):
            mine = polygon_paths([g])
            paths += mine
            urls += [None if tag is None else f"wif:{tag}"] * len(mine)
    if not paths:
        return
    kw = {"facecolors": facecolor, "edgecolors": edgecolor, "zorder": zorder}
    if linewidth is not None:
        kw["linewidths"] = linewidth
    if alpha is not None:
        kw["alpha"] = alpha
    collection = PathCollection(paths, **kw)
    render.add_collection(ax, collection)
    if urls is not None and any(urls):
        # After `add_collection`'s two placeholder urls, and never fewer than two, which keeps the shortcut off too.
        collection.set_urls(urls + [None] * (2 - len(urls)))


def draw_lines(ax, geoms, color, linewidth, alpha, zorder) -> None:
    from matplotlib.collections import LineCollection

    parts = _parts_in_order(geoms, [1, 2])
    if len(parts) == 0:
        return
    kw = {"colors": color, "linewidths": linewidth, "zorder": zorder}
    if alpha is not None:
        kw["alpha"] = alpha
    render.add_collection(ax, LineCollection([np.asarray(shapely.get_coordinates(g)) for g in parts], **kw))


# --- measures -----------------------------------------------------------------------------------------------

def visible_size(target, extent, mpp) -> render.VisibleSize:
    """`render.visible_size_px` on one projected geometry."""
    if target is None or target.is_empty:
        return render.VisibleSize(0.0, 0.0, None)
    clipped = shapely.clip_by_rect(shapely.make_valid(target), *extent)
    if clipped.is_empty:
        return render.VisibleSize(0.0, 0.0, None)
    minx, miny, maxx, maxy = clipped.bounds
    if not all(map(math.isfinite, (minx, miny, maxx, maxy))):
        return render.VisibleSize(0.0, 0.0, None)
    span = float(max(maxx - minx, maxy - miny)) / mpp
    return render.VisibleSize(span, float(clipped.area) / mpp ** 2, (float((minx + maxx) / 2),
                                                                      float((miny + maxy) / 2)))


def describe(target, water, extent, has_inset, has_marker, uses_eez, has_detail) -> render.FrameInfo:
    """`render._describe_frame` on the target punched by the main canvas's water, as the canvas reaches it."""
    import geopandas as gpd

    if water is not None:
        cut = shapely.difference(target, water)
        target = target if cut.is_empty else cut
    return render._describe_frame(gpd.GeoSeries([target]), extent, has_inset, has_marker, uses_eez, has_detail)


def contour_shapes(projected, mpp, spec, enclosure=None, water=None, rules=render.PANEL_RING_RULES) -> list:
    """`render.contour_shapes`, the `near` rule as an STRtree `dwithin` over the readable parts (CL-MA's 138 s
    distance loop, 0.45 s, the same 45 answers: `proto/notes/TAIL_PROFILE.md`)."""
    parts = [p for p in getattr(projected, "geoms", [projected]) if not p.is_empty]
    total = sum(p.area for p in parts)
    if not parts or total <= 0:
        return []
    offset = spec.detail_contour_px * mpp
    ruled = enclosure is not None
    inside = render._readable_outlines(enclosure, mpp, spec) if ruled and "lake" in rules else None
    readable = None
    if ruled and "near" in rules:
        shapes = [p for p in parts if render._span_px(p, mpp) >= spec.detail_contour_min_px]
        readable = shapely.STRtree(shapes) if shapes else None
    contours = []
    for part in parts:
        if part.area < spec.detail_contour_part_min_share * total:
            continue
        if render._span_px(part, mpp) >= spec.detail_contour_min_px:
            continue
        ring = part.buffer(offset)
        if inside is not None and inside.contains(part.representative_point()):
            if not render.ring_fits_in_water(ring, water, mpp, spec):
                continue
        if readable is not None and len(readable.query(part, predicate="dwithin", distance=offset)):
            continue
        contours.append(ring)
    if not contours:
        return []
    if ruled and "merge" in rules:
        return render._merge_close_rings(contours, mpp, spec)
    merged = shapely.union_all(contours)
    return list(getattr(merged, "geoms", [merged]))


def seaside_cover(opaque: list, mpp: float):
    """What the opaque land drawn over a canvas's sea layers hides of them: the land grown
    by `render.SEASIDE_COAST_PX`, under its own outline. None where there is no land or GEOS cannot union it."""
    if not len(opaque):
        return None
    # Each polygon grown, then the union: 8.7 s on Nunavut's 49,391 against 69 s the other way round, the
    # corners of a half-pixel buffer cut by under 0.15 px (`quad_segs` 1).
    grown = shapely.buffer(shapely.make_valid(np.asarray(opaque, dtype=object)), render.SEASIDE_COAST_PX * mpp,
                           quad_segs=1)
    cover = _robust(shapely.union_all, grown, mpp=mpp)
    if cover is not None:
        shapely.prepare(cover)
    return cover


def _robust(op, *args, mpp: float):
    """`op` on the canvas's geometry, retried on `render.SEASIDE_GRID_PX` where GEOS meets a robustness failure
    (Russia's own waters, 3,135 holes, against its coast); None where that fails too."""
    try:
        return op(*args)
    except shapely.errors.GEOSException:
        try:
            return op(*args, grid_size=render.SEASIDE_GRID_PX * mpp)
        except shapely.errors.GEOSException:
            return None


def seaside_lines(polys, cover) -> list:
    """The maritime borders as lines, less what the land covers: a zone's coast drawn only to be painted over."""
    if not len(polys):
        return []
    lines = shapely.difference(shapely.boundary(np.asarray(polys, dtype=object)), cover)
    return [g for g in lines if not g.is_empty]


def seaside_fill(polys, cover, mpp: float) -> np.ndarray:
    """A tinted water's polygons grown under the land that covers them, up to `render.SEASIDE_INLAND_PX` inland on a
    coarse line, so their coast and every island hole they had are no longer drawn: the same tint where it shows."""
    d = render.SEASIDE_INLAND_PX * mpp
    out = []
    for p in polys:
        # a part projection left invalid (Russia's own waters) would make every overlay with it fail
        valid = p if p.is_valid else shapely.make_valid(p)
        reach = shapely.simplify(shapely.buffer(valid, d, quad_segs=2), d / 2)
        hidden = _robust(shapely.intersection, cover, reach, mpp=mpp)
        grown = None if hidden is None else _robust(shapely.union, valid, hidden, mpp=mpp)
        out.append(p if grown is None else grown)
    return P.explode_polygons(out)
