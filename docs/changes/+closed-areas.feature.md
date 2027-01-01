`Grid` and `Grid.update_mask` can turn the water in named longitude-latitude boxes to land with `closed_areas`, for example to close a strait. Only the largest water body then stays water.

* The grid file records how many cells each area closed and which water bodies the closures cut off.
* An area without any water, a repeated name or a malformed box raises an error.
* A child grid's closed areas stay closed when `align_grids` matches its mask to the parent's; the parent's do not apply to the child.
