import csv
import gzip
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from methods import brent, grid, grid_nodes, sequential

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
METHODS = ("grid","dichotomy","golden","fibonacci")


def save_plot(name,xlabel,ylabel):
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / (name+".png"))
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
        if method == "grid" and eps and grid_nodes(a,b,eps)>100000:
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
        histories.write(json.dumps(dict(run=row,steps=result.history),ensure_ascii=False)+"\n")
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
    for a in (-2,0.5):
        for method in METHODS:
            experiment("two_wells","g",method,1e-4,a=a)
        xs = [a+(2-a)*i/1000 for i in range(1001)]
        plt.plot(xs,[CASES["g"][0](x) for x in xs],label="g(x)")
        save_plot("g_"+str(a),"x","g(x)")
    for key in ("f3","f5"):
        for A in (1e-12,1,1e12):
            for B in (0,1e16):
                res = experiment("scale",key,"golden",1e-6,A=A,B=B)
                orig = CASES[key][0]
                for i,(_,_,_,(c,d),_,_) in enumerate(res.history,1):
                    if (orig(c)<=orig(d)) != (A*orig(c)+B<=A*orig(d)+B):
                        rows[-1].update(first_changed=i,changed_c=c,changed_d=d,
                                        changed_fc=A*orig(c)+B,changed_fd=A*orig(d)+B)
                        break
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
            plt.plot(range(len(ys)),ys,".-",label=method)
        if not ratio:
            plt.yscale("log")
        save_plot("ratios" if ratio else "lengths","k","L(k+1)/L(k)" if ratio else "L(k)")
    for key in ("f3","f6"):
        for group,x,y in [("accuracy","eps","nf"),("budget","nf","L"),
                          ("budget","nf","Ex"),("budget","nf","Ef")]:
            for method in METHODS:
                xs = []
                ys = []
                for row in rows:
                    if row["group"] == group and row["method"] == method:
                        if row["function"] == key and y in row:
                            xs.append(row[x])
                            ys.append(row[y])
                plt.plot(xs, ys, "o-", label=method)
            if x=="eps":
                plt.xscale("log")
                plt.gca().invert_xaxis()
            plt.yscale("symlog",linthresh=1e-10)
            save_plot(f"{key}_{x}_{y}",x,y)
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
