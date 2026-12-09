"""Число решений показательного сравнения. Запуск: python3 lab1.py"""
import csv
import math
import signal
import statistics
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

OUT = Path(__file__).resolve().parent / "lab1" / "results"
K = 500


def naive_power(a, y, b):
    residue = 1
    for _ in range(y):
        residue = residue * a % b
    return residue


def count_naive(a: int, b: int, c: int) -> int:
    total = 0
    for y in range(b):
        if naive_power(a, y, b) == c:
            total += 1
    return total


def count_fastpow(a: int, b: int, c: int) -> int:
    total = 0
    for y in range(b):
        if pow(a, y, b) == c:
            total += 1
    return total


def scan(a, b, c, selected=None):
    residue = 1
    total = 0
    for y in range(b):
        if residue == c and (selected is None or y in selected):
            total += 1
        residue = residue * a % b
    return total


def count_iter(a: int, b: int, c: int) -> int:
    return scan(a, b, c)


def sample(b):
    points = set()
    for i in range(K):
        points.add(i * (b - 1) // (K - 1))
    return points


def count_sp_naive(a: int, b: int, c: int) -> int:
    total = 0
    for y in sample(b):
        if naive_power(a, y, b) == c:
            total += 1
    return total


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    total = 0
    for y in sample(b):
        if pow(a, y, b) == c:
            total += 1
    return total


def count_sp_iter(a: int, b: int, c: int) -> int:
    return scan(a, b, c, sample(b))


@lru_cache(None)
def distribution(a, b):
    counts = [0] * b
    residue = 1
    for _ in range(b):
        counts[residue] += 1
        residue = residue * a % b
    return counts


def full(a, b, c):
    return distribution(a, b)[c]


def neighbours(a, b, c):
    for change in (-1, 1):
        yield f"a{change:+}", ((a + change) % b, b, c)
        yield f"c{change:+}", (a, b, (c + change) % b)
        m = b + change
        if m >= 2:
            yield f"b{change:+}", (a % m, m, c % m)


def sensitivity(p, model):
    a, b, c = p
    initial = model(a, b, c)
    rows = []
    for name, point in neighbours(a, b, c):
        new_a, new_b, new_c = point
        change_a = abs(new_a - a) / max(abs(a), 1)
        change_b = abs(new_b - b) / max(abs(b), 1)
        change_c = abs(new_c - c) / max(abs(c), 1)
        input_change = max(change_a, change_b, change_c)
        if input_change > 0:
            result = model(new_a, new_b, new_c)
            output_change = abs(result - initial) / max(initial, 1)
            rows.append((name, point, result, output_change / input_change))
    return rows


def table(name, header, rows):
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split())
        writer.writerows(rows)


def benchmark(method, p):
    start = time.perf_counter()
    value = method(*p)
    return time.perf_counter() - start, value


def timeout_handler(*_):
    raise TimeoutError


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    methods = (count_naive, count_fastpow, count_iter)
    checks = []
    for p, expected in [((2,7,4),2), ((2,7,3),0), ((3,11,1),1),
                        ((0,7,0),1), ((0,7,1),1)]:
        vals = [method(*p) for method in methods]
        ys = [y for y in range(p[1]) if pow(p[0], y, p[1]) == p[2]]
        assert vals == [len(ys)] * 3
        checks.append((*p, expected, *vals, str(ys)))
    table("checks", "a b c условие naive fastpow iter y", checks)
    sizes = [100, 300, 1000, 3000, 10000]
    times = []
    slopes = []
    for method in methods:
        series = [statistics.median(benchmark(method, (2,b,1))[0] for _ in range(3))
                  for b in sizes]
        times.append(series)
        slopes.append(math.log(series[-1]/series[0]) / math.log(sizes[-1]/sizes[0]))
        plt.loglog(sizes, series, "o-", label=method.__name__)
    plt.xlabel("Модуль b")
    plt.ylabel("Время, с")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "time.png")
    plt.close()
    table("time", "b naive_s fastpow_s iter_s", zip(sizes, *times))
    hist = Counter()
    fractions = []
    maximum = (-1, None)
    stable = None
    for b in range(2, 51):
        changed = 0
        for a in range(b):
            for c in range(b):
                p = a,b,c
                hist[full(*p)] += 1
                kappa = max(row[-1] for row in sensitivity(p, full))
                changed += kappa > 0
                if kappa > maximum[0]:
                    maximum = kappa, p
                if b >= 3 and kappa == 0 and stable is None:
                    stable = p
        fractions.append((b, changed / b**2))
    for data, name, xlabel, ylabel in [(sorted(hist.items()), "histogram","N","Число точек"),
                                       (fractions,"changes","b","Доля точек с хотя бы одним изменением N")]:
        x,y = zip(*data)
        if name == "histogram":
            plt.bar(x,y)
            plt.yscale("log")
        else:
            plt.plot(x,y)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(OUT / (name+".png"))
        plt.close()
        table(name, "x y", data)
    rows = []
    for b in (7,11,13,17):
        for a in (2,3,5):
            for c in range(b):
                rows.append((a,b,c,full(a,b,c),*[full(*q) for _,q in neighbours(a,b,c)]))
    table("perturbations", "a b c N a-1 c-1 b-1 a+1 c+1 b+1", rows)
    points = [(2,7,c) for c in range(7)] + [(3,11,1),(5,13,2),(2,17,1)]
    conditions = []
    for p in points:
        for label,q,n,s in sensitivity(p, full):
            conditions.append((*p,full(*p),label,*q,n,s))
    table("conditions", "a b c N шаг a2 b2 c2 N2 S", conditions)
    sparse = (count_sp_naive, count_sp_fastpow, count_sp_iter)
    checks = []
    for p in [(0,7,0),(2,499,1),(3,1000,1),(5,10000,5),(2,100000,1),(3,100000,3)]:
        vals = [method(*p) for method in sparse]
        assert len(set(vals)) == 1
        checks.append((*p,*vals))
    table("sparse_checks", "a b c naive fastpow iter", checks)
    timing = []
    # SIGALRM is available on macOS/Linux. The estimate also avoids huge scans.
    signal.signal(signal.SIGALRM, timeout_handler)
    for method in sparse:
        last = None
        for b in (10**3,10**5,10**7,10**9,10**12,10**15):
            scale = math.log2(b) if method is count_sp_fastpow else b
            estimate = last[1] * scale / last[0] if last else 0
            status = "не выполнять (оценка)"
            seconds = estimate
            if estimate <= 60:
                signal.setitimer(signal.ITIMER_REAL, 60)
                try:
                    seconds, _ = benchmark(method,(2,b,1))
                    last = scale,seconds
                    status = "замер"
                except TimeoutError:
                    seconds = max(60,estimate)
                    status = "не выполнять (тайм-аут; нижняя граница)"
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            timing.append((b,method.__name__,seconds,status))
    table("sparse_time", "b метод секунды статус", timing)
    sparse_k = []
    for b in (10**6,10**9,10**12):
        p = (2,b,1)
        for label,q,n,s in sensitivity(p,count_sp_fastpow):
            sparse_k.append((*p,count_sp_fastpow(*p),label,*q,n,s))
    table("sparse_conditions", "a b c N шаг a2 b2 c2 N2 S", sparse_k)
    print("Наклоны:", slopes, "Замедление:",times[0][-1]/times[2][-1],
          "Оценка для 100000 (с):",100*times[0][-1])
    print("N=0:",hist[0],"N>=2:",sum(v for n,v in hist.items() if n>=2),
          "Максимум:",maximum,"Устойчивая точка:",stable)


if __name__ == "__main__":
    main()
