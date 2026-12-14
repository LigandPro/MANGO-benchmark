"""Top-k metrics on an ordered sequence of distinct valid oracle scores."""

from heapq import heappush, heapreplace

BUDGET = 10_000
INTERVAL = 100


def metrics(scores, budget=BUDGET, interval=INTERVAL):
    """PMO trapezoids from zero, closing the last partial interval before a flat tail."""
    if any(type(n) is not int or n < 1 for n in (budget, interval)):
        raise ValueError("Budget and interval must be positive integers")
    count = len(scores)
    if not 0 < count <= budget:
        raise ValueError("Expected a nonempty trajectory within budget")
    best = {k: [] for k in (1, 10, 100)}
    top100 = best[100]
    area = dict.fromkeys(best, 0.0)
    previous = dict.fromkeys(best, 0.0)
    last = 0
    for i, value in enumerate(scores, start=1):
        if not 0 <= value <= 1:
            raise ValueError(f"Invalid score at call {i}: {value}")
        # A score outside the top 100 cannot improve any smaller top-k.
        if i <= 100 or value > top100[0]:
            for k, heap in best.items():
                if i <= k:
                    heappush(heap, value)
                elif value > heap[0]:
                    heapreplace(heap, value)
        if i % interval and i != count:
            continue
        for k, heap in best.items():
            current = sum(heap) / len(heap)
            area[k] += (i - last) * (previous[k] + current) / 2
            previous[k] = current
        last = i
    result = {"calls": last, "budget_reached": last == budget}
    for k, terminal in previous.items():
        result[f"auc{k}"] = (area[k] + (budget - last) * terminal) / budget
        result[f"top{k}"] = terminal
    return result
