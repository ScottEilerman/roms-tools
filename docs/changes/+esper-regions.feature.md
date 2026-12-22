The ESPER source can be evaluated as if at another longitude inside named polygons with `regions`, for marginal seas where ESPER picks the coefficients of the wrong ocean by position.

* It works in `InitialConditions` and `BoundaryForcing`; give both the same regions.
* The output variables record the regions in their `esper_regions` attribute.
* A malformed polygon, one without a water cell of the grid, or two that overlap raise an error.
