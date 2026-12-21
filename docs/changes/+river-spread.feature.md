`RiverForcing` can spread a large river over several coastal cells near its mouth with `spread_cells`, so that less water enters any one ocean cell.

* Every wet face of the chosen cells carries the same flux; the river's total discharge, temperature, salinity and tracers do not change.
* Cells are chosen by distance in grid cells without a connectivity check, so look at the result with `plot_locations`.
