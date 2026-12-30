A `CDRForcing` whose step releases (`time_interpolation=False`, the default) have different `times` now writes the fluxes and concentrations asked for: each value is held until the release's next one instead of being interpolated in time.
* In files written before, such releases can start too early and carry several times their amount, or less than it: write those files again.
* Files with one release, with releases that share their `times`, or with `time_interpolation=True` are unchanged.
