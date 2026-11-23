"""The World in Flashcards Map Renderer: a region's boundaries in, a consistent map image out.

`render` holds every render constant and draws a card's map (main map, detail panel, locator) with matplotlib;
`svgmap` writes such a figure as a lean SVG; `store` prepares the world's geometry once - healed, lake-punched and
simplified into levels - so that drawing a card is only project, cull and draw; `engine` decides a card's canvases
and draws its map from that store, asking its host, through a few hooks, for what the store does not hold;
`readers` reads and repairs the boundary datasets' cells and geometry, the repair tables passed in by the caller,
and reads a local mirror of Overture Maps' `base` theme.
"""
