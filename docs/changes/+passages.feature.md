`Grid` and `Grid.update_topography` can keep a least depth along named passages with `passages`, for example in a narrow strait that the smoothing of the topography makes too shallow.

* A chain of water cells along the given points becomes at least that deep, and the cells around it just deep enough to keep the slope limit. No cell becomes shallower, and the land mask does not change.
* The grid file records for each passage the depth of the sill and the smallest cross-section before and after, its width at the narrowest place, and which cells were deepened; the new variable `h_added` holds the depth added in every cell.
* `update_mask` and `align_grids` raise an error if they would change the mask or the depth near a passage, because the record would then be wrong.
