"""The boundary datasets' readers: cells normalised, geometry repaired from the caller's tables, the sea-zone helpers,
and the refusal of an absent or half-pulled Overture mirror."""
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, box

from wif_map import readers


def test_cells_are_normalised():
    assert readers.normalise_gid("GHA1_2") == "GHA.1_2"
    assert readers.normalise_gid("GHA.1_2") == "GHA.1_2"
    # five shapes of the same code, each recovered from the country's own alpha-2
    for raw, want in [("BRU", "BE-BRU"), ("KP01", "KP-01"), ("SYR-DI", "SY-DI"), ("AF_KAN", "AF-KAN"),
                      ("BE-VLG", "BE-VLG")]:
        iso3 = {"BE": "BEL", "KP": "PRK", "SY": "SYR", "AF": "AFG"}[want[:2]]
        assert readers.normalise_iso3166_2(raw, iso3, want[:2]) == want
    # a country's own code on every row is no subdivision code, and R's null marker is no value
    assert readers.normalise_iso3166_2("CHN", "CHN", "CN") == "CHN"
    assert readers.normalise_iso3166_2("NA", "NAM", "NA") == ""
    assert readers.is_placeholder_code("AU-X01~") and not readers.is_placeholder_code("AU-NSW")


def test_unit_types_take_the_callers_repairs():
    truncations = {"Autonomous Administrative Divisi": "Autonomous Administrative Division"}
    assert readers.repair_truncation("Autonomous Administrative Divisi", truncations) == (
        "Autonomous Administrative Division")
    assert readers.gadm_type("Provice", {}, {"provice": "province"}) == "province"
    assert readers.gadm_type("Region", {}, {}) == "region"


def test_a_native_name_keeps_the_half_the_tables_name():
    tables = dict(separators={"A / B": "A|B"}, by_country={"XXX": readers.SECOND}, by_code={"XX-1": readers.FIRST})
    assert readers.native_name("Ab|Ab", **tables) == "Ab"
    assert readers.native_name("A|B", "YYY", **tables) == "A"
    assert readers.native_name("A|B", "XXX", **tables) == "B"
    assert readers.native_name("A|B", "XXX", "XX-1", **tables) == "A"
    assert readers.native_name("A / B", "XXX", **tables) == "B"


def test_unidentified_rows_are_dropped():
    gdf = gpd.GeoDataFrame({"GID_1": ["A.1_1", "NA", ""]}, geometry=[box(0, 0, 1, 1)] * 3, crs="EPSG:4326")
    assert list(readers.drop_unidentified(gdf, "GID_1")["GID_1"]) == ["A.1_1"]


def _units(rows):
    return gpd.GeoDataFrame({"code": [c for c, _ in rows]}, geometry=[g for _, g in rows],
                            crs="EPSG:4326").set_index("code")


def test_a_swap_trades_the_rows_and_raises_once_fixed():
    gdf = _units([("XX-1", box(0, 0, 1, 1)), ("XX-2", box(2, 0, 3, 1))])
    # XX-1's own ground is the right-hand box, which the file filed under XX-2
    entries = {"XX-1": ("XX-2", 2.5, 0.5), "XX-2": ("XX-1", 0.5, 0.5)}
    swapped = readers.swap_gb_geometry(gdf, "XXX", entries, label="T")
    assert swapped.loc["XX-1"].geometry.covers(Point(2.5, 0.5))
    assert swapped.loc["XX-2"].geometry.covers(Point(0.5, 0.5))
    assert readers.swap_gb_geometry(gdf, "XXX", None) is gdf
    with pytest.raises(LookupError, match="has been fixed - remove XXX from T"):
        readers.swap_gb_geometry(swapped, "XXX", entries, label="T")


def test_code_repairs_raise_where_the_value_is_gone():
    raw = pd.Series(["XX-1", "XX-BAD"])
    assert list(readers.repair_gb_codes(raw, "XXX", 1, {"XX-BAD": "XX-2"})) == ["XX-1", "XX-2"]
    with pytest.raises(LookupError, match=r"no longer writes XX-GONE.*T\[\('XXX', 1\)\]"):
        readers.repair_gb_codes(raw, "XXX", 1, {"XX-GONE": "XX-3"}, label="T")


def test_carved_levels_are_read_off_the_gids():
    carved = {"GN-S": ("GIN", "Siguiri", "region", ("GIN.1.2_1", "GIN.8.4.6_1")), "ZZ-1": ("ZZZ", "", "", ("Z.1_1",))}
    assert readers.carved_levels("GIN", carved) == {2, 3}
    assert readers.carved_levels("AAA", carved) == set()


def test_a_zone_goes_to_the_smallest_card_whose_land_it_holds():
    zone = box(0, 0, 100_000, 100_000)
    island = box(40_000, 40_000, 45_000, 45_000)
    continent = box(-5_000_000, -5_000_000, 5_000_000, 5_000_000)
    assert readers.card_for_zone(zone, [("BIG", continent), ("ISL", island)]) == "ISL"
    assert readers.card_for_zone(zone, [("FAR", box(9e6, 9e6, 9.1e6, 9.1e6))]) is None


def test_a_territorial_sea_has_its_breadth():
    land = Point(10.0, 0.0).buffer(0.01)
    band = readers.territorial_sea(land, 12)
    # 12 nm is 22.2 km, about 0.2 degrees at the equator, beyond the islet's own radius
    assert band.covers(Point(10.0 + 0.01 + 0.19, 0.0)) and not band.covers(Point(10.0 + 0.01 + 0.21, 0.0))


def test_an_absent_or_half_pulled_mirror_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="no Overture water mirror.*mirror the `base` theme"):
        readers.check_overture_base(tmp_path, "water", "2026-01-01.0")
    with pytest.raises(FileNotFoundError, match="pull it yourself"):
        readers.check_overture_base(tmp_path, "water", "2026-01-01.0", how="pull it yourself")
    where = readers.overture_base_dir(tmp_path, "water", "2026-01-01.0")
    where.mkdir(parents=True)
    (where / "part-0.parquet").write_bytes(b"")
    (where / "part-1.parquet.part").write_bytes(b"")
    with pytest.raises(RuntimeError, match="still downloading"):
        readers.check_overture_base(tmp_path, "water", "2026-01-01.0")
    (where / "part-1.parquet.part").unlink()
    with pytest.raises(RuntimeError, match="no pull stamp"):
        readers.check_overture_base(tmp_path, "water", "2026-01-01.0")
    (tmp_path / "release/2026-01-01.0" / f"{readers.OVERTURE_STAMP}-base-water").write_text("")
    assert readers.check_overture_base(tmp_path, "water", "2026-01-01.0") == where
