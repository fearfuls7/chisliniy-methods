"""Методы одномерной минимизации. История содержит границы до и после шага."""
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


class Run:
    def __init__(self, f, a, b, eps, budget):
        if not a < b or (eps is not None and eps <= 0):
            raise ValueError("Требуются a < b и положительная точность")
        if eps is None and budget is None:
            raise ValueError("Требуется точность или бюджет")
        if budget is not None and budget < 3:
            raise ValueError("Для концов и середины требуется бюджет не меньше 3")
        self.f, self.eps, self.budget = f, eps, budget
        self.a, self.b = a, b
        self.cache = {}
        self.history = []
        self.value(a)
        self.value(b)

    def value(self, x):
        if x not in self.cache:
            self.cache[x] = self.f(x)
        return self.cache[x]

    def allowed(self, points):
        if self.budget is None:
            return True
        needed = len(self.cache) + 1  # Одно вычисление оставляем для середины.
        for x in set(points):
            if x not in self.cache:
                needed += 1
        return needed <= self.budget

    def accurate(self):
        return self.eps is not None and self.b-self.a <= 2*self.eps

    def step(self, kind, points, a, b):
        self.history.append((self.a,self.b,kind,tuple(points),a,b))
        self.a,self.b = a,b

    def finish(self, reason):
        x = (self.a+self.b)/2
        fx = self.value(x)
        assert self.budget is None or len(self.cache) <= self.budget
        return Result(x,fx,(self.a,self.b),len(self.history),len(self.cache),reason,self.history)


def grid_nodes(a,b,eps):
    return ceil((b-a)/eps)+1


def grid(f,a,b,eps=None,budget=None):
    run = Run(f,a,b,eps,budget)
    if run.accurate():
        return run.finish("точность")
    nodes = grid_nodes(a,b,eps) if eps else budget-1
    if eps and budget is None and (b-a)/(nodes-1) >= eps:
        # Дополнительный интервал оставляет запас на округление координат.
        nodes += 1
    if budget is not None:
        nodes = min(nodes,budget-1)
    intervals = nodes-1
    xs = [a] + [a+(b-a)*i/intervals for i in range(1,intervals)] + [b]
    i = 0
    for j in range(1, nodes):
        if run.value(xs[j]) < run.value(xs[i]):
            i = j
    left,right = xs[max(0,i-1)],xs[min(nodes-1,i+1)]
    run.step("сетка",xs,left,right)
    # Округление границ сетки иногда добавляет несколько ulp к теоретической длине.
    reason = "точность" if run.accurate() else ("бюджет" if budget else "округление")
    return run.finish(reason)


def trial_stop(run, c, d):
    if not run.a < c < d < run.b:
        return "округление"
    if not run.allowed((c, d)):
        return "бюджет"
    return None


def dichotomy(f, a, b, eps=None, budget=None, delta=None):
    run = Run(f, a, b, eps, budget)
    if run.accurate():
        return run.finish("точность")
    if delta is None:
        delta = eps / 2 if eps else (b - a) * 1e-12
    if not 0 < delta < b - a:
        raise ValueError("Требуется 0 < δ < b−a")
    while not run.accurate():
        mid = (run.a + run.b) / 2
        c = mid - delta / 2
        d = mid + delta / 2
        reason = trial_stop(run, c, d)
        if reason:
            return run.finish(reason)
        if run.value(c) <= run.value(d):
            run.step("dichotomy", (c, d), run.a, d)
        else:
            run.step("dichotomy", (c, d), c, run.b)
    return run.finish("точность")


def golden(f, a, b, eps=None, budget=None):
    run = Run(f, a, b, eps, budget)
    ratio = 1 - RHO
    c = a + ratio * (b - a)
    d = a + RHO * (b - a)
    while not run.accurate():
        reason = trial_stop(run, c, d)
        if reason:
            return run.finish(reason)
        if run.value(c) <= run.value(d):
            run.step("golden", (c, d), run.a, d)
            d = c  # Старая левая проба становится правой.
            c = run.a + ratio * (run.b - run.a)
        else:
            run.step("golden", (c, d), c, run.b)
            c = d
            d = run.b - ratio * (run.b - run.a)
    return run.finish("точность")


def fibonacci(f, a, b, eps=None, budget=None):
    run = Run(f, a, b, eps, budget)
    numbers = [0, 1, 1, 2]
    m = 3
    while eps is None or (b - a) / numbers[m] >= 2 * eps:
        if budget is not None and m >= budget - 2:
            break
        numbers.append(numbers[m] + numbers[m - 1])
        m += 1
    c = a + numbers[m - 2] / numbers[m] * (b - a)
    d = a + numbers[m - 1] / numbers[m] * (b - a)

    while not run.accurate():
        if m == 3:
            # По формуле пробы совпадают. Берём ближайшее число справа.
            d = nextafter(c, run.b)
        reason = trial_stop(run, c, d)
        if reason:
            return run.finish(reason)
        left_half = run.value(c) <= run.value(d)
        if left_half:
            run.step("fibonacci", (c, d), run.a, d)
            saved = c
        else:
            run.step("fibonacci", (c, d), c, run.b)
            saved = d
        if run.accurate():
            break
        if m == 3:
            return run.finish("бюджет" if budget is not None else "округление")
        m -= 1
        if m == 3:
            c = saved
        else:
            offset = numbers[m - 2] / numbers[m] * (run.b - run.a)
            if left_half:
                c, d = run.a + offset, saved
            else:
                c, d = saved, run.b - offset
    return run.finish("точность")


def sequential(f, a, b, eps=None, budget=None, method="golden", delta=None):
    if method == "dichotomy":
        return dichotomy(f, a, b, eps, budget, delta)
    if method == "golden":
        return golden(f, a, b, eps, budget)
    if method == "fibonacci":
        return fibonacci(f, a, b, eps, budget)
    raise ValueError(method)


def brent(f,a,b,eps):
    run = Run(f,a,b,eps,None)
    if run.accurate():
        return run.finish("точность")
    x = w = v = a+(1-RHO)*(b-a)
    fx = fw = fv = run.value(x)
    previous_span = b-a
    while not run.accurate():
        a,b = run.a,run.b
        mid = (a+b)/2
        margin = max(eps/16, abs(nextafter(x,inf)-x)*4)
        candidate = None
        if len({x,w,v}) == 3:
            slope = (fw-fx)/(w-x)
            curvature = ((fv-fw)/(v-w)-slope)/(v-x)
            if curvature > 0:
                vertex = (x+w)/2 - slope/(2*curvature)
                if a+margin < vertex < b-margin and margin <= abs(vertex-x) < previous_span/2:
                    candidate = vertex
        if candidate is None:
            kind = "золотой"
            end = b if x < mid else a
            previous_span = abs(end-x)
            candidate = x+(1-RHO)*(end-x)
        else:
            kind = "парабола"
            previous_span = abs(candidate-x)
        if not a < candidate < b or candidate == x:
            return run.finish("округление")
        u = candidate
        fu = run.value(u)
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
            elif fu <= fv or v in (x,w):
                v,fv = u,fu
        run.step(kind,(u,),a,b)
    return run.finish("точность")
