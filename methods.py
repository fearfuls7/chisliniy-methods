from dataclasses import dataclass
from math import ceil, inf, nextafter, sqrt

RHO = (sqrt(5) - 1) / 2


@dataclass
class Result:
    x: float
    fx: float
    interval: tuple
    iterations: int
    nf: int
    reason: str
    history: list


def start(f, a, b, eps, budget):
    if not a < b or (eps is not None and eps <= 0):
        raise ValueError("Требуются a < b и положительная точность")
    if eps is None and budget is None:
        raise ValueError("Требуется точность или бюджет")
    if budget is not None and budget < 3:
        raise ValueError("Бюджет должен быть не меньше 3")
    return {a: f(a), b: f(b)}, []


def value(f, cache, x):
    if x not in cache:
        cache[x] = f(x)
    return cache[x]


def allowed(cache, budget, points):
    if budget is None:
        return True
    needed = len(cache) + 1
    for x in set(points):
        if x not in cache:
            needed += 1
    return needed <= budget


def accurate(a, b, eps):
    return eps is not None and b - a <= 2 * eps


def finish(f, a, b, cache, history, budget, reason):
    x = (a + b) / 2
    fx = value(f, cache, x)
    assert budget is None or len(cache) <= budget
    return Result(x, fx, (a, b), len(history), len(cache), reason, history)


def grid_nodes(a, b, eps):
    return ceil((b - a) / eps) + 1


def grid(f, a, b, eps=None, budget=None):
    cache, history = start(f, a, b, eps, budget)
    if accurate(a, b, eps):
        return finish(f, a, b, cache, history, budget, "точность")
    if eps is not None:
        nodes = grid_nodes(a, b, eps)
    else:
        nodes = budget - 1
    if eps and budget is None and (b - a) / (nodes - 1) >= eps:
        nodes += 1
    if budget is not None:
        nodes = min(nodes, budget - 1)
    intervals = nodes - 1
    xs = [a]
    for i in range(1, intervals):
        xs.append(a + (b - a) * i / intervals)
    xs.append(b)
    i = 0
    for j in range(1, nodes):
        if value(f, cache, xs[j]) < value(f, cache, xs[i]):
            i = j
    left = xs[max(0, i - 1)]
    right = xs[min(nodes - 1, i + 1)]
    history.append((a, b, "сетка", tuple(xs), left, right))
    a, b = left, right
    if accurate(a, b, eps):
        reason = "точность"
    elif budget is not None:
        reason = "бюджет"
    else:
        reason = "округление"
    return finish(f, a, b, cache, history, budget, reason)


def trial_stop(a, b, cache, budget, c, d):
    if not a < c < d < b:
        return "округление"
    if not allowed(cache, budget, (c, d)):
        return "бюджет"
    return None


def dichotomy(f, a, b, eps=None, budget=None, delta=None):
    cache, history = start(f, a, b, eps, budget)
    if accurate(a, b, eps):
        return finish(f, a, b, cache, history, budget, "точность")
    if delta is None:
        if eps is not None:
            delta = eps / 2
        else:
            delta = (b - a) * 1e-12
    if not 0 < delta < b - a:
        raise ValueError("Требуется 0 < δ < b−a")
    while not accurate(a, b, eps):
        mid = (a + b) / 2
        c = mid - delta / 2
        d = mid + delta / 2
        reason = trial_stop(a, b, cache, budget, c, d)
        if reason:
            return finish(f, a, b, cache, history, budget, reason)
        if value(f, cache, c) <= value(f, cache, d):
            history.append((a, b, "dichotomy", (c, d), a, d))
            b = d
        else:
            history.append((a, b, "dichotomy", (c, d), c, b))
            a = c
    return finish(f, a, b, cache, history, budget, "точность")


def golden(f, a, b, eps=None, budget=None):
    cache, history = start(f, a, b, eps, budget)
    ratio = 1 - RHO
    c = a + ratio * (b - a)
    d = a + RHO * (b - a)
    while not accurate(a, b, eps):
        reason = trial_stop(a, b, cache, budget, c, d)
        if reason:
            return finish(f, a, b, cache, history, budget, reason)
        if value(f, cache, c) <= value(f, cache, d):
            history.append((a, b, "golden", (c, d), a, d))
            b = d
            d = c
            c = a + ratio * (b - a)
        else:
            history.append((a, b, "golden", (c, d), c, b))
            a = c
            c = d
            d = b - ratio * (b - a)
    return finish(f, a, b, cache, history, budget, "точность")


def fibonacci(f, a, b, eps=None, budget=None):
    cache, history = start(f, a, b, eps, budget)
    numbers = [0, 1, 1, 2]
    m = 3
    while eps is None or (b - a) / numbers[m] >= 2 * eps:
        if budget is not None and m >= budget - 2:
            break
        numbers.append(numbers[m] + numbers[m - 1])
        m += 1
    c = a + numbers[m - 2] / numbers[m] * (b - a)
    d = a + numbers[m - 1] / numbers[m] * (b - a)

    while not accurate(a, b, eps):
        if m == 3:
            d = nextafter(c, b)
        reason = trial_stop(a, b, cache, budget, c, d)
        if reason:
            return finish(f, a, b, cache, history, budget, reason)
        left_half = value(f, cache, c) <= value(f, cache, d)
        if left_half:
            history.append((a, b, "fibonacci", (c, d), a, d))
            b = d
            saved = c
        else:
            history.append((a, b, "fibonacci", (c, d), c, b))
            a = c
            saved = d
        if accurate(a, b, eps):
            break
        if m == 3:
            return finish(f, a, b, cache, history, budget, "бюджет" if budget is not None else "округление")
        m -= 1
        if m == 3:
            c = saved
        else:
            offset = numbers[m - 2] / numbers[m] * (b - a)
            if left_half:
                c, d = a + offset, saved
            else:
                c, d = saved, b - offset
    return finish(f, a, b, cache, history, budget, "точность")


def sequential(f, a, b, eps=None, budget=None, method="golden", delta=None):
    if method == "dichotomy":
        return dichotomy(f, a, b, eps, budget, delta)
    if method == "golden":
        return golden(f, a, b, eps, budget)
    if method == "fibonacci":
        return fibonacci(f, a, b, eps, budget)
    raise ValueError(method)


def brent(f, a, b, eps):
    budget = None
    cache, history = start(f, a, b, eps, budget)
    if accurate(a, b, eps):
        return finish(f, a, b, cache, history, budget, "точность")
    x = w = v = a + (1 - RHO) * (b - a)
    fx = fw = fv = value(f, cache, x)
    previous_span = b - a
    while not accurate(a, b, eps):
        old_a, old_b = a, b
        mid = (a + b) / 2
        margin = max(eps / 16, abs(nextafter(x, inf) - x) * 4)
        candidate = None
        if x != w and x != v and w != v:
            slope = (fw - fx) / (w - x)
            curvature = ((fv - fw) / (v - w) - slope) / (v - x)
            if curvature > 0:
                vertex = (x + w) / 2 - slope / (2 * curvature)
                if a + margin < vertex < b - margin and margin <= abs(vertex - x) < previous_span / 2:
                    candidate = vertex
        if candidate is None:
            kind = "золотой"
            if x < mid:
                end = b
            else:
                end = a
            previous_span = abs(end - x)
            candidate = x + (1 - RHO) * (end - x)
        else:
            kind = "парабола"
            previous_span = abs(candidate - x)
        if not a < candidate < b or candidate == x:
            return finish(f, a, b, cache, history, budget, "округление")
        u = candidate
        fu = value(f, cache, u)
        if fu < fx or (fu == fx and u < x):
            if u < x:
                b = x
            else:
                a = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v in (x, w):
                v, fv = u, fu
        history.append((old_a, old_b, kind, (u,), a, b))
    return finish(f, a, b, cache, history, budget, "точность")
