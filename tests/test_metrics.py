import math

import pytest

from codelocator.metrics import aggregate, gold_ranks, instance_metrics


def test_gold_ranks():
    assert gold_ranks(["a", "b", "c"], ["c", "x"]) == [3.0, math.inf]


def test_single_gold_at_rank_2():
    m = instance_metrics(["a", "g", "b"], ["g"])
    assert m["acc@1"] == 0.0 and m["acc@3"] == 1.0
    assert m["rr"] == 0.5 and m["ap"] == 0.5


def test_acc_requires_all_gold_files():
    m = instance_metrics(["g1", "a", "b", "c", "g2"], ["g1", "g2"])
    assert m["acc@1"] == 0.0 and m["acc@3"] == 0.0 and m["acc@5"] == 1.0
    assert m["rr"] == 1.0
    assert m["ap"] == pytest.approx((1 / 1 + 2 / 5) / 2)


def test_missing_gold():
    m = instance_metrics(["a", "b"], ["g"])
    assert m["acc@10"] == 0.0 and m["rr"] == 0.0 and m["ap"] == 0.0


def test_aggregate_means():
    rows = [instance_metrics(["g"], ["g"]), instance_metrics(["a", "g"], ["g"])]
    s = aggregate(rows)
    assert s["acc@1"] == 0.5 and s["mrr"] == 0.75 and s["n"] == 2
