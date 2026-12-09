import csv
import gzip
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import dataclass
from decimal import Decimal, localcontext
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
    if eps is not None and budget is None and a < b and eps > 0:
        if grid_nodes(a, b, eps) + 2 > 100000:
            return Result(None, None, (a, b), 0, 0, "превышен лимит", [])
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


OUT = Path(__file__).resolve().parent / "lab2" / "results"
C, R = 0.37, 0.4


def f1(x):
    return x


def f2(x):
    return -x


def f3(x):
    return (x - C) ** 2


def f4(x):
    return abs(x - C)


def f5(x):
    return (x - C) ** 4


def f6(x):
    return max(abs(x - C) - R, 0) ** 2


def constant(x):
    return 1


def boundary(x):
    return (x - 2) ** 2


def g(x):
    return min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)


CASES = {
    'f1': (f1, -2, -2, -2),
    'f2': (f2, 2, 2, -2),
    'f3': (f3, C, C, 0),
    'f4': (f4, C, C, 0),
    'f5': (f5, C, C, 0),
    'f6': (f6, C - R, C + R, 0),
    'constant': (constant, -2, 2, 1),
    'boundary': (boundary, 2, 2, 0),
    'g': (g, 1.2, 1.2, 0),
}
METHODS = ("grid", "dichotomy", "golden", "fibonacci")
LABELS = {"grid": "Сетка", "dichotomy": "Дихотомия",
          "golden": "Золотое", "fibonacci": "Фибоначчи"}


def save_plot(name,xlabel,ylabel):
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUT / (name + ".png"), dpi=160)
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    histories = gzip.open(OUT / "history.jsonl.gz","wt",encoding="utf-8")

    def experiment(group,key,method,eps=None,budget=None,a=-2,b=2,A=1,B=0):
        original,lo,hi,minimum = CASES[key]
        def f(x):
            return A*original(x)+B
        row = {
            "group": group, "function": key, "method": method,
            "a": a, "b": b, "eps": eps, "budget": budget,
            "A": A, "B": B
        }
        rows.append(row)
        if method == "grid" and eps and grid_nodes(a,b,eps) + 2 > 100000:
            row.update(reason="превышен лимит",nodes=grid_nodes(a,b,eps))
            return
        if method == "grid":
            result = grid(f,a,b,eps,budget)
        elif method == "brent":
            result = brent(f,a,b,eps)
        else:
            result = sequential(f,a,b,eps,budget,method)
        left,right = result.interval
        row.update(nf=result.nf,iterations=result.iterations,left=left,right=right,
                   L=right-left,x=result.x,fx=result.fx,Ex=max(lo-result.x,result.x-hi,0),
                   Ef=original(result.x)-minimum,Ef_scaled=result.fx-(A*minimum+B),
                   reason=result.reason)
        if method == "brent":
            count = 0
            for step in result.history:
                if step[2] == "парабола":
                    count += 1
            row["parabolas"] = count
        if key=="g":
            for k,(_,_,kind,points,l,r) in enumerate(result.history,1):
                if not l <= lo <= r:
                    row["first_loss"] = k
                    if kind!="сетка":
                        c,d = points
                        row.update(loss_c=c,loss_d=d,loss_fc=f(c),loss_fd=f(d))
                    break
        if group == "scale":
            power = 2 if key == "f3" else 4
            with localcontext() as ctx:
                ctx.prec = 80
                for i, (_, _, _, (c, d), _, _) in enumerate(result.history, 1):
                    dc = Decimal(str(c)) - Decimal("0.37")
                    dd = Decimal(str(d)) - Decimal("0.37")
                    exact_diff = Decimal(str(A)) * (dc ** power - dd ** power)
                    fc = f(c)
                    fd = f(d)
                    if (exact_diff <= 0) != (fc <= fd):
                        row.update(first_changed=i, changed_c=c, changed_d=d,
                                   changed_fc=fc, changed_fd=fd,
                                   exact_diff=str(exact_diff))
                        break
        histories.write(json.dumps(dict(run=row, steps=result.history), ensure_ascii=False) + "\n")
        return result

    for key in ("f1", "f2", "f3", "f4", "f5", "f6"):
        for eps in (1e-2,1e-4,1e-6):
            for method in METHODS:
                experiment("accuracy",key,method,eps)
    for key in ("constant","boundary"):
        for method in METHODS:
            experiment("special",key,method,1e-4)
    for key in ("f3","f6"):
        for n in (10,20,40):
            for method in METHODS:
                experiment("budget",key,method,budget=n)
    for a in (-2, 0.5):
        results = {}
        for method in METHODS:
            results[method] = experiment("two_wells", "g", method, 1e-4, a=a)
        xs = [a + (2 - a) * i / 1000 for i in range(1001)]
        plt.plot(xs, [g(x) for x in xs], label="g(x)")
        save_plot("g_" + str(a), "x", "g(x)")
        for method in METHODS[1:]:
            left = [a]
            right = [2]
            for step in results[method].history:
                left.append(step[-2])
                right.append(step[-1])
            plt.plot(range(len(left)), left, ".-", label=LABELS[method] + " a")
            plt.plot(range(len(right)), right, ".-", label=LABELS[method] + " b")
        save_plot("bounds_" + str(a), "Шаг", "Граница")
    for key in ("f3","f5"):
        for A in (1e-12,1,1e12):
            for B in (0,1e16):
                experiment("scale", key, "golden", 1e-6, A=A, B=B)
    for key in ("f3","f4","f5"):
        for eps in (1e-4,1e-6):
            for method in ("brent","golden"):
                experiment("brent",key,method,eps)
    for ratio in (False,True):
        for method in METHODS[1:]:
            res = sequential(CASES["f3"][0],-2,2,1e-6,method=method)
            lengths = [4]
            for step in res.history:
                left = step[-2]
                right = step[-1]
                lengths.append(right - left)
            ys = lengths
            if ratio:
                ys = []
                for i in range(1, len(lengths)):
                    ys.append(lengths[i] / lengths[i - 1])
            plt.plot(range(1 if ratio else 0, len(ys) + (1 if ratio else 0)), ys, ".-", label=LABELS[method])
        if not ratio:
            plt.yscale("log")
        save_plot("ratios" if ratio else "lengths", "Шаг",
                  "Коэффициент сокращения" if ratio else "Длина интервала")
    for key in ("f3","f6"):
        for group,x,y in [("accuracy","eps","nf"),("budget","nf","L"),
                          ("budget","nf","Ex"),("budget","nf","Ef")]:
            for method in METHODS:
                xs = []
                ys = []
                for row in rows:
                    if row["group"] == group and row["method"] == method:
                        if row["function"] != key:
                            continue
                        if y in row:
                            xs.append(row[x])
                            ys.append(row[y])
                        elif group == "accuracy" and "nodes" in row:
                            xs.append(row[x])
                            ys.append(row["nodes"])
                plt.plot(xs, ys, "o-", label=LABELS[method])
            if x == "eps":
                plt.xscale("log")
                plt.yscale("log")
            elif key == "f6" and y in ("Ex", "Ef"):
                plt.yscale("symlog", linthresh=1e-14)
            else:
                plt.yscale("log")
            ylabel = {"nf": "Nf", "L": "Длина", "Ex": "Ошибка точки", "Ef": "Ошибка значения"}
            save_plot(f"{key}_{x}_{y}", "Точность" if x == "eps" else "Nf", ylabel[y])
    histories.close()
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with (OUT / "experiments.csv").open("w",newline="",encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out,fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
