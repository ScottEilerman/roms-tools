"""Check what the targets handed to ``xe.Regridder`` end with."""

import numpy as np


def spy_on_regridder(monkeypatch):
    """Record every ``xe.Regridder(ds_in, ds_out, **kwargs)`` call while building it.

    Returns the real class and the list that the calls are appended to.
    """
    import xesmf as xe

    real = xe.Regridder
    calls = []

    def spy(ds_in, ds_out, **kwargs):
        calls.append((ds_in, ds_out, kwargs))
        return real(ds_in, ds_out, **kwargs)

    monkeypatch.setattr(xe, "Regridder", spy)
    return real, calls


def assert_targets_end_mapped(real, calls):
    """Every target ESMF computes weights for ends with a row of mapped points.

    Rebuilding without extrapolation tells a mapped point from an extrapolated one.
    """
    computed = [call for call in calls if "weights" not in call[2]]
    assert computed
    for ds_in, ds_out, _ in computed:
        plain = real(ds_in, ds_out, method="bilinear", unmapped_to_nan=True)
        totals = np.asarray(plain.weights.data.todense()).sum(axis=1)
        last_row = totals.reshape(plain.shape_out)[-1]
        assert not np.isnan(last_row).any()
