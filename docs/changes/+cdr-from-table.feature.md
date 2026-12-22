`CDRForcing.from_table` builds the CDR-LiTE releases of a run from a CSV file or DataFrame with one row per release, sized by a rate or a total amount.
* `where` selects the rows of one run; the order of the rows decides the tracer numbers.
* `CDRForcing.tracer_map` and `save_tracer_map` list which release feeds which tracer, with its position, dates and amount; `cdr_tracer_map` does the same for a saved forcing file.
