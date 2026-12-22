`CDRForcing.compute_total_cdr_source` reported the amounts of the release definitions, which hid a forcing file that held others; it now totals the forcing dataset, read as ROMS reads it.
* Totals change for a `VolumeRelease` with `time_interpolation=True` whose volume flux and concentration both vary: each is interpolated on its own and then multiplied, as in ROMS.
