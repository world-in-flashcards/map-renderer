"""The prepared store's geometry: the levels, the flat parts, healing across 180 degrees, the entry files."""
import math

import shapely
from shapely.geometry import Polygon, box

from wif_map import store
from wif_map.render import DEFAULT_SPEC


def test_the_levels_are_anchored_on_the_locator():
    assert math.isclose(store.ANCHOR_M, DEFAULT_SPEC.inset_extent_km * 1000.0 / store.panel_px(), rel_tol=1e-12)
    assert len(store.LEVELS_M) == 21 and store.LEVELS_M[0] == 0.0
    # the 12,000 km locator draws exactly level 19; every level is sqrt(2) coarser than the one before
    assert store.level_for(store.ANCHOR_M) == 19
    assert all(math.isclose(b / a, store.SQRT2) for a, b in zip(store.LEVELS_M[1:], store.LEVELS_M[2:]))
    # a canvas finer than level 1 draws full detail
    assert store.level_for(store.LEVELS_M[1] / 2) == 0


def test_flat_parts_give_the_rows_back():
    a, b = box(10, 10, 11, 11), Polygon([(20, 0), (22, 0), (22, 2), (20, 2)], [[(20.5, 0.5), (21, 0.5), (21, 1)]])
    parts = store.flatten([a, b])
    assert parts.parts == 2 and list(parts.part_row) == [0, 1]
    back = store.full_geometry(parts)
    assert math.isclose(back.area, a.area + b.area)


def test_a_row_across_180_is_healed_and_given_back():
    west, east = box(179.0, -1.0, 180.0, 1.0), box(-180.0, -1.0, -179.0, 1.0)
    healed, joined = store.heal(shapely.MultiPolygon([west, east]))
    # the half west of 0 moved by +360 and unioned: one polygon from 179 to 181 degrees
    assert joined and healed.geom_type == "Polygon" and healed.bounds == (179.0, -1.0, 181.0, 1.0)
    assert store.heal(box(10, 10, 11, 11))[1] is False
    back = store.unheal(healed)
    assert back.bounds[0] >= -180.0 and back.bounds[2] <= 180.0
    assert math.isclose(back.area, 4.0)


def test_an_entry_file_keeps_its_key(tmp_path):
    path = tmp_path / "country" / "XYZ.pkl"
    store.save({"rows": [1, 2]}, path, {"key": {"digest": "abc123"}})
    assert store.load(path) == {"rows": [1, 2]}
    assert store.built_digest(path) == "abc123"
    assert store.built_digest(tmp_path / "none.pkl") is None


def test_a_card_projection_knows_its_centre():
    crs = store.local_laea(24.5, 60.25)
    assert store.centre_of(crs) == (24.5, 60.25)
    x, y = store.fwd(crs).transform(24.5, 60.25)
    assert abs(x) < 1e-6 and abs(y) < 1e-6
