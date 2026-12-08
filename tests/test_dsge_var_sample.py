"""makedataset with dsge_var: the dataset starts dsge_varlag observations before first_obs, and Dynare's smoothers and
options_.nobs use it (dsgevar_forward_*: 94 smoothed periods for nobs=90, dsge_varlag=4)."""
from types import SimpleNamespace



def _mixin():
    import pydyn.results_est as re_
    for v in vars(re_).values():
        if isinstance(v, type) and hasattr(v, "_dsge_var_smoother_sample"):
            return v
    raise AssertionError("no class with _dsge_var_smoother_sample")


def test_smoother_sample_includes_the_var_initial_conditions():
    C = _mixin()
    obj = C.__new__(C)
    est = SimpleNamespace(options={"dsge_var": 0.8, "dsge_varlag": 4, "first_obs": 50}, nobs=90)
    assert obj._dsge_var_smoother_sample(est) == {"first_obs": 46, "nobs": 94}
    assert obj._dsge_var_initial_conditions(est) == 4
    est2 = SimpleNamespace(options={"dsge_var": None, "dsge_varlag": 4, "first_obs": 50}, nobs=90)
    assert obj._dsge_var_smoother_sample(est2) == {}
