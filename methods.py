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
        return self.budget is None or len(self.cache) + len(set(points)-self.cache.keys()) + 1 <= self.budget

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
    i = min(range(nodes),key=lambda i:run.value(xs[i]))
    left,right = xs[max(0,i-1)],xs[min(nodes-1,i+1)]
    run.step("сетка",xs,left,right)
    # Округление границ сетки иногда добавляет несколько ulp к теоретической длине.
    reason = "точность" if run.accurate() else ("бюджет" if budget else "округление")
    return run.finish(reason)


def sequential(f,a,b,eps=None,budget=None,method="golden",delta=None):
    run = Run(f,a,b,eps,budget)
    if run.accurate():
        return run.finish("точность")
    if method == "dichotomy":
        if delta is None:
            delta = eps/2 if eps else (b-a)*1e-12
        if not 0 < delta < b-a:
            raise ValueError("δ — расстояние между пробами, 0 < δ < b−a")
    elif method == "golden":
        c,d = a+(1-RHO)*(b-a), a+RHO*(b-a)
    elif method == "fibonacci":
        fib = [0,1,1,2]
        # Небольшой запас для последней разведённой пары.
        while ((eps is None or (b-a)/fib[-1] >= 2*eps)
               and (budget is None or len(fib)-1 < budget-2)):
            fib.append(fib[-1]+fib[-2])
        m = len(fib)-1
        c,d = a+fib[m-2]/fib[m]*(b-a), a+fib[m-1]/fib[m]*(b-a)
    else:
        raise ValueError(method)
    while not run.accurate():
        a,b = run.a,run.b
        if method == "dichotomy":
            mid = (a+b)/2
            c,d = mid-delta/2,mid+delta/2
        final = method == "fibonacci" and m == 3
        if final:
            # Сохранённая проба в середине. Вторую отделяем на один float.
            d = nextafter(c,b)
        if not a < c < d < b:
            return run.finish("округление")
        if not run.allowed((c,d)):
            return run.finish("бюджет")
        left = run.value(c) <= run.value(d)
        run.step(method,(c,d),a if left else c,d if left else b)
        if run.accurate():
            break
        if final:
            return run.finish("бюджет" if budget is not None else "округление")
        a,b = run.a,run.b
        if method == "fibonacci":
            m -= 1
            if m == 3:
                c = c if left else d
                continue
            ratio = fib[m-2]/fib[m]
        elif method == "golden":
            ratio = 1-RHO
        else:
            continue
        if left:
            c,d = a+ratio*(b-a),c
        else:
            c,d = d,b-ratio*(b-a)
    return run.finish("точность")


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
            v,fv,w,fw,x,fx = w,fw,x,fx,u,fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v,fv,w,fw = w,fw,u,fu
            elif fu <= fv or v in (x,w):
                v,fv = u,fu
        run.step(kind,(u,),a,b)
    return run.finish("точность")
