"""Check the optimized implementation against direct integration."""

import math
import random
from statistics import mean

import pytest

from benchmark.metrics import metrics


def direct(scores, k, budget):
    x, y, area = 0, 0.0, 0.0
    for stop in [*range(100, len(scores), 100), len(scores)]:
        top = mean(sorted(scores[:stop], reverse=True)[:k])
        area += (stop - x) * (y + top) / 2
        x, y = stop, top
    return (area + y * (budget - x)) / budget


@pytest.mark.parametrize("n", [1, 9, 10, 99, 100, 101, 350, 9999, 10000])
def test_pmo(n):
    rng = random.Random(n)
    scores = [rng.random() for _ in range(n)]
    actual = metrics(scores)
    assert actual["budget_reached"] == (n == 10000)
    for k in (1, 10, 100):
        assert actual[f"top{k}"] == pytest.approx(mean(sorted(scores, reverse=True)[:k]))
        assert actual[f"auc{k}"] == pytest.approx(direct(scores, k, 10000), abs=1e-12)


def test_early_stop_and_order():
    values = [0.0] * 100 + [1.0] * 10
    assert metrics(values, 200)["auc10"] == pytest.approx((5 + 90) / 200)
    assert metrics(values[::-1], 200)["auc10"] == pytest.approx(150 / 200)


@pytest.mark.parametrize("values", [[], [1.01], [-0.1], [math.nan], [math.inf], [0, 0, 0]])
def test_bad_trajectory(values):
    with pytest.raises(ValueError):
        metrics(values, budget=2)


@pytest.mark.parametrize("invalid", [True, 0, -1, 2.5])
def test_invalid_integration_parameters(invalid):
    with pytest.raises(ValueError):
        metrics([1.0], budget=invalid)
    with pytest.raises(ValueError):
        metrics([1.0], interval=invalid)
