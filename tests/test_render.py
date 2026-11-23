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
