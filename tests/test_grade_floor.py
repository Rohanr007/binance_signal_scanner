from types import SimpleNamespace

import numpy as np
import pytest
from signal_bot import entry_grade, _entry_veto
from win_study import probability_review


@pytest.mark.parametrize("score,grade", [(65,None),(69,None),(70,"B"),(74,"B"),(75,"B+"),
    (79,"B+"),(80,"A"),(89,"A"),(90,"A+"),(100,"A+"),(101,None),(None,None),
    (True,None),(70.5,None),(np.nan,None)])
def test_grade_guard(score, grade):
    assert entry_grade(score) == grade
    sig = SimpleNamespace(score=score, grade=grade, ml_active=True, ml_task="regression",
                          expected_r=.2, ml_prob=.2)
    assert bool(_entry_veto(sig, .01)) == (grade is None)
    sig.grade = "C+"
    assert _entry_veto(sig, .01)


def test_win_study_only_uses_filled_development_labels():
    dev = [dict(feat=[i%2], r=1 if i%2 else -1, exit_ts=i, filled=True) for i in range(220)]
    valid = [dict(r, entry_ts=500) for r in dev[:2]]
    a, stats = probability_review(dev, valid, [.1,.1])
    assert stats["brier"] < stats["constant_brier"]
    assert list(a) == [0., .1]
    b, _ = probability_review(dev+[dict(dev[0], filled=False)],
                              [dict(r, r=-r["r"]) for r in valid], [.1,.1])
    np.testing.assert_equal(a, b)
    with pytest.raises(ValueError):
        probability_review(dev+[dict(dev[0], exit_ts=500)], valid, [.1,.1])
