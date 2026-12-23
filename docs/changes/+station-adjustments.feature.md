`RiverForcing` can correct single rivers with `station_adjustments`: it scales the discharge of the river stations within a distance of a position, or sets their alkalinity and DIC, constant or by month.

* `ALK_ALT_CO2` and `DIC_ALT_CO2` take the same values, and rivers that share a cell mix them by discharge.
* The forcing file lists every adjusted station with its mean discharge before and after; `RiverForcing.adjusted_stations` gives the same table.
* An entry without a station, a station in two entries or a malformed entry raises an error.
