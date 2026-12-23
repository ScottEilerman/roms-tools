A river in `spread_cells` of `RiverForcing` can share coastal cells with small rivers, with `spread_shares_below`, so that it stays near its mouth where many small rivers hold the cells.

* A cell is shared if its rivers together have a long-term mean discharge below the given number, in m3/s.
* The rivers of a shared cell are mixed by discharge, and a river without a value of a tracer does not count for that tracer.
* The forcing file lists the cells of the spread rivers with their distance from the river's position and the small rivers in them; `RiverForcing.spread_river_cells` gives the same table.
