"""The render module's pure pieces, on synthetic geometry: the spec's fingerprint, the projection, the layout."""
import dataclasses

import pytest
from shapely.geometry import MultiPolygon, box

from wif_map import render
from wif_map.render import DEFAULT_SPEC, RenderSpec


def test_the_default_spec_fingerprint_is_pinned():
    # Every rendered map is cached under this fingerprint: a change to any constant re-renders every map. Change the
    # pin only together with a deliberate change to the drawing.
    assert render.RENDER_ALGORITHM_VERSION == 26
    assert DEFAULT_SPEC.fingerprint() == "03871564092491c0"


def test_every_spec_field_reaches_the_fingerprint():
    for field in dataclasses.fields(RenderSpec):
        value = getattr(DEFAULT_SPEC, field.name)
        if isinstance(value, bool):
            other = not value
        elif isinstance(value, (int, float)):
            other = value + 1
        elif isinstance(value, str):
            other = value + "x"
        else:
            continue
        changed = dataclasses.replace(DEFAULT_SPEC, **{field.name: other})
        assert changed.fingerprint() != DEFAULT_SPEC.fingerprint(), field.name


def test_the_fingerprint_is_stable_across_instances():
    assert RenderSpec().fingerprint() == DEFAULT_SPEC.fingerprint()


def test_the_projection_is_centred_on_the_region():
    finland_ish = box(20.0, 60.0, 31.0, 70.0)
    lon, lat = render.spherical_centroid(finland_ish)
    assert 25.0 < lon < 26.0 and 64.0 < lat < 66.0
    crs = render.projection_for(finland_ish)
    assert crs == render.laea(lon, lat)
    assert crs.startswith("+proj=laea")


def test_a_region_across_the_antimeridian_is_centred_on_it():
    # Two halves of one island group, cut at 180 degrees: a planar centroid would land near 0.
    halves = MultiPolygon([box(177.0, -19.0, 180.0, -16.0), box(-180.0, -19.0, -178.0, -16.0)])
    lon, lat = render.spherical_centroid(halves)
    assert abs(abs(lon) - 180.0) < 2.0
    assert -19.0 < lat < -16.0


def test_the_two_halves_are_joined_across_the_meridian():
    halves = MultiPolygon([box(177.0, -19.0, 180.0, -16.0), box(-180.0, -19.0, -178.0, -16.0)])
    joined = render.join_across_meridian(halves)
    assert joined.geom_type == "Polygon"
    assert joined.bounds == pytest.approx((177.0, -19.0, 182.0, -16.0))


def test_a_region_near_a_pole_is_drawn_on_the_pole():
    near_pole = box(-180.0, -90.0, 180.0, -80.0)
    assert render.is_polar(render.projection_for(near_pole))


def test_the_layout_keeps_the_main_map_at_its_scale():
    alone = render.card_layout(1000, 768, False, False, DEFAULT_SPEC)
    both = render.card_layout(1000, 768, True, True, DEFAULT_SPEC)
    assert alone["width"] == 1000 and alone["detail"] is None and alone["locator"] is None
    assert both["width"] > 1000
    # The main map takes the same pixels with panels as without: its fraction times the image width is 1000.
    assert both["main"][2] * both["width"] == pytest.approx(1000)
    # Detail above, locator below.
    assert both["detail"][1] > both["locator"][1]


def test_image_fraction_maps_the_extent_onto_the_panel():
    extent = (0.0, 0.0, 100.0, 50.0)
    rect = [0.0, 0.0, 1.0, 1.0]
    assert render.image_fraction(0.0, 50.0, extent, rect) == (0.0, 0.0)            # top left
    assert render.image_fraction(100.0, 0.0, extent, rect) == (1.0, 1.0)           # bottom right
    assert render.image_fraction(50.0, 25.0, extent, rect) == (0.5, 0.5)
    assert render.image_fraction(150.0, 25.0, extent, rect) is None
    assert render.image_fraction(float("nan"), 0.0, extent, rect) is None


# --- the map rules of 2026-11-29 ------------------------------------------------------------------------------------

def test_a_lake_mostly_of_sub_pixel_arms_is_drawn_as_its_opening():
    # A 10 x 10 px lake keeps its shape; a comb of 0.4 px arms is mostly arms and loses them.
    mpp = 100.0
    lake = box(0, 0, 1000, 1000)
    assert render.lake_opened(lake, mpp).equals(lake)
    comb = MultiPolygon([box(i * 300, 0, i * 300 + 40, 2000) for i in range(10)])
    assert render.lake_opened(comb, mpp) is None
    body = box(0, 0, 400, 400).union(MultiPolygon([box(400, i * 100, 3000, i * 100 + 30) for i in range(4)]))
    opened = render.lake_opened(body, mpp)
    assert opened is not None and opened.area < 0.5 * body.area and opened.within(body.buffer(1))


def test_part_rings_ring_the_groups_no_mark_covers():
    mpp = 1000.0
    near = [box(0, 0, 2000, 2000), box(20_000, 0, 22_000, 2000)]        # 20 px apart: one ring
    far = [box(300_000, 300_000, 302_000, 302_000)]                    # another
    rings = render.part_rings(near + far, mpp, 800, 600, [], DEFAULT_SPEC)
    assert len(rings) == 2
    assert all(r >= DEFAULT_SPEC.highlight_ring_px for _, r in rings)
    covered = render.part_rings(near + far, mpp, 800, 600, [box(250_000, 250_000, 350_000, 350_000)], DEFAULT_SPEC)
    assert len(covered) == 1
    big = [box(0, 0, 100_000, 100_000)]                                  # 100 px: reads, no ring
    assert render.part_rings(big, mpp, 800, 600, [], DEFAULT_SPEC) == []
