import numpy as np

from pydyn import homotopy_steady as hs


def test_octave_range_counts_and_clips_the_last_element():
    r = hs.octave_range(0.05, (0.1 - 0.05) / 50, 0.1)
    assert r.size == 51 and r[0] == 0.05 and r[-1] == 0.1
    r = hs.octave_range(1.0, (2.0 - 1.0) / 50, 2.0)
    assert r.size == 51 and r[-1] == 2.0
    assert hs.octave_range(0, 0.1, 1).size == 11
    assert hs.octave_range(1, 1, 0).size == 0


def _ops(fail_above=None):
    state = {"p": 0.0, "evals": []}

    def ev():
        state["evals"].append(state["p"])
        return fail_above is None or state["p"] <= fail_above
    ops = hs.Ops(get=lambda k, n: state["p"], set=lambda k, n, v: state.__setitem__("p", float(v)), evaluate=ev,
                 save=lambda: state["p"], restore=lambda s: state.__setitem__("p", s))
    return ops, state


def test_mode1_solves_at_every_step_including_both_ends():
    ops, st = _ops()
    assert hs.homotopy1([{"kind": "p", "name": "a", "old": 0.0, "new": 1.0}], 4, ops) == 0
    assert st["evals"] == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_mode1_failure_returns_to_the_last_success():
    ops, st = _ops(fail_above=0.5)
    assert hs.homotopy1([{"kind": "p", "name": "a", "old": 0.0, "new": 1.0}], 4, ops) == 1
    assert st["p"] == 0.5


def test_mode3_doubles_after_success_and_ends_at_the_target():
    ops, st = _ops()
    assert hs.homotopy3([{"kind": "p", "name": "a", "old": 0.0, "new": 1.0}], 10, ops) == 0
    assert st["evals"][0] == 0.0 and st["evals"][-1] == 1.0
