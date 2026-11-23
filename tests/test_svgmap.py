"""The lean SVG writer, on a synthetic figure: deterministic bytes, compact paths, tagged regions."""
import io
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

from wif_map import svgmap  # noqa: E402


def _square(x0, y0, side):
    return MPath([(x0, y0), (x0 + side, y0), (x0 + side, y0 + side), (x0, y0 + side), (x0, y0)],
                 [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.LINETO, MPath.CLOSEPOLY])


def _figure(urls=None):
    fig = plt.figure(figsize=(2, 1), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 100)
    ax.set_axis_off()
    paths = [_square(20, 20, 40), _square(60, 20, 40), _square(140, 30, 20)]
    collection = PathCollection(paths, facecolor="#c8c8c8", edgecolor="#555555", linewidth=1.0,
                                joinstyle="round", capstyle="round")
    if urls is not None:
        collection.set_urls(urls)
    ax.add_collection(collection)
    return fig


def _svg(fig, **kwargs) -> str:
    out = io.BytesIO()
    svgmap.save(fig, out, dpi=100, transparent=True, **kwargs)
    plt.close(fig)
    return out.getvalue().decode("utf-8")


def test_the_same_figure_writes_the_same_bytes():
    assert _svg(_figure()) == _svg(_figure())


def test_it_writes_an_svg_of_the_canvas_size():
    text = _svg(_figure())
    assert text.lstrip().startswith("<svg") or text.lstrip().startswith("<?xml")
    assert re.search(r'width="200(px)?"', text) and re.search(r'height="100(px)?"', text)
    assert "<path" in text


def test_tagged_regions_carry_their_code():
    text = _svg(_figure(urls=[svgmap.TAG_PREFIX + "AAA", svgmap.TAG_PREFIX + "BBB", None]))
    assert 'data-code="AAA"' in text and 'data-code="BBB"' in text


def test_untagged_figures_carry_no_codes():
    assert "data-code" not in _svg(_figure())
