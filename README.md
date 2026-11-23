# World in Flashcards Map Renderer

A region's boundaries in, a consistent map image out: the drawing layer behind the
[World in Flashcards](https://github.com/world-in-flashcards/decks) Anki deck.

## What is in it

- `wif_map.render` - every render constant (`RenderSpec`, `DEFAULT_SPEC`) and the drawing of one card's map with
  matplotlib: the main map framed on the region in an equal-area projection centred on it, a detail panel where the
  region is too small to read, and a locator globe. The region is highlighted, its siblings and the parent's gaps in
  their own fills, the sea zones tinted, small parts ringed, disputed ground hatched.
- `wif_map.svgmap` - a lean SVG writer for such a figure: what matplotlib draws, written as compact paths.

The package knows nothing of Anki and reads no dataset: the caller hands it geometry (GeoDataFrames in WGS84 or the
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
