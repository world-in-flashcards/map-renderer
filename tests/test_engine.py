"""The engine's host contract: the grouping digests, the default hooks, a card that is not in its entry."""
import types

import pytest

from wif_map import engine
from wif_map.render import DEFAULT_SPEC


def _plan(on_frame=True, centred=True):
    main = types.SimpleNamespace(crs="+proj=laea +lat_0=10 +lon_0=20", extent=(0.0, 0.0, 1000.0, 800.0))
    return {"on_frame": on_frame, "main": main, "layout": {"width": 1200, "main": [0.0, 0.0, 0.8, 1.0]},
            "height_px": 768, "with_inset": True, "locator_centred": centred,
            "locator": ("+proj=laea +lat_0=10 +lon_0=20", (-5.0, -5.0, 5.0, 5.0))}


def test_a_frames_cards_share_its_digests():
    a, b = engine.signatures(_plan(), False), engine.signatures(_plan(), False)
    assert a == b and len(a["frame"]) == 16 and len(a["locator"]) == 16
    assert engine.signatures(_plan(centred=False), False)["locator"] is None
    assert engine.signatures(_plan(), True) == {"frame": None, "locator": None}
    assert engine.signatures(_plan(on_frame=False), False) == {"frame": None, "locator": None}


def test_the_default_hooks_add_nothing_and_live_data_is_refused():
    eng = engine.Engine(DEFAULT_SPEC, entries=None, lists=None)
    assert eng.entry_of("AT-3", "AUT") == "AUT"
    assert eng.frame_point({"floor_km": "5"}) is None
    assert eng.locator_floor_main_m("AT-3", (0, 0, 1, 1)) is None
    assert eng.claimed_ground(None) == {}
    for hook, args in (("outlying_zones", ("AT-3",)), ("reefs_for", ("AT-3",)), ("disputed_overlays", ("AT-3",)),
                       ("disputed_lines", ()), ("added_lake", ("L1",)), ("today_inputs", ("AT-3",))):
        with pytest.raises(NotImplementedError):
            getattr(eng, hook)(*args)


def test_a_card_missing_from_its_entry_is_refused():
    entry = types.SimpleNamespace(cards={})
    entries = types.SimpleNamespace(country=lambda name: (None, entry, None))
    eng = engine.Engine(DEFAULT_SPEC, entries=entries, lists=None)
    with pytest.raises(LookupError, match="AT-3: not in the prepared store's AUT entry"):
        engine.Card(eng, "AT-3", "AUT")
