# World in Flashcards Map Renderer

A region's boundaries in, a consistent map image out: the drawing layer behind the
[World in Flashcards](https://github.com/world-in-flashcards/decks) Anki deck.

## What is in it

- `wif_map.render` - every render constant (`RenderSpec`, `DEFAULT_SPEC`) and the drawing of one card's map with
  matplotlib: the main map framed on the region in an equal-area projection centred on it, a detail panel where the
  region is too small to read, and a locator globe. The region is highlighted, its siblings and the parent's gaps in
  their own fills, the sea zones tinted, small parts ringed, disputed ground hatched.
- `wif_map.svgmap` - a lean SVG writer for such a figure: what matplotlib draws, written as compact paths.
- `wif_map.store` - the prepared store's geometry: boundaries made valid, healed across 180 degrees, lake-punched and
  simplified once into levels sqrt(2) apart, held as flat coordinate arrays; the entry types and their pickled files;
  the canvas a card is drawn on (`View`) and the projection, validity and culling helpers it is drawn with.
- `wif_map.engine` - one card's map from that store: `Card.decide` frames the main map and decides the detail panel
  and the locator, `Card.draw` draws them (whole, or as a shared base and the card's own overlay). A host subclasses
  `Engine` for its lists (which rule applies to which card) and its hooks (live data a measuring run needs, a
  panel's framing point, a locator's floor, ground painted grey in a sibling layer).
- `wif_map.readers` - reading the boundary datasets: their cells normalised (codes, unit types, native names), and
  their geometry repaired where a dataset files ground under the wrong unit, swaps two units' polygons, truncates a
  value or leaves out islands another source draws. Each repair takes its table from the caller - which unit, which
  points guard it - and raises once the data no longer holds the defect, so a fixed dataset is noticed. Also the
  sea-zone helpers (internal waters, a zone's card by the land near it, a territorial sea) and the readers of a
  local Overture Maps mirror (`base` land, coast, reefs and water, selected by geometry and kind, never by name),
  which need the `overture` extra (DuckDB).

The package knows nothing of Anki and holds no judgement of its own about the data: the caller passes its tables
to `readers`, builds the store's entries, or hands `render` geometry (GeoDataFrames in WGS84 or the
card's projection) and a spec, and gets back a figure, its PNG or SVG, and the canvases it drew (the frame of each
view, for placing points on the picture afterwards).

`RenderSpec.fingerprint()` is the hash of every constant that reaches a map, with `RENDER_ALGORITHM_VERSION`: a
caller can key a cache of rendered maps on it, so a change to a constant re-renders every map and nothing else does.

## Development

```
uv sync
uv run pytest
```

## Licence

MIT, see [LICENSE](LICENSE). The maps this draws carry the terms of the boundary data they are drawn from.
