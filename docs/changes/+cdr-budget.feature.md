`compute_cdr_metrics` can add a domain's interior alkalinity and DIC budgets, in mol, with the export through its open boundaries and the budget residual.
* The export and residual need the `_uscl` output, passed as `boundary`; `region_masks` adds the budget of each region; with neither, the output is unchanged.
* `check_cdr_metrics_inputs` checks the inputs of several domains before any is computed, and `compute_cdr_budget` computes the budget alone.
* `UpscaledCDR` carries each domain's budget variables.
