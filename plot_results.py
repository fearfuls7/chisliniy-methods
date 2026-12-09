from pathlib import Path
import csv, gzip, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root = Path(__file__).parent
base = root / 'lab1/results'

def read(name):
    with (base / (name + '.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def fig():
    return plt.subplots(figsize=(6.4, 4.8))

def end(f, ax, name, x, y, title='', legend=True, grid=True):
    ax.set(xlabel=x, ylabel=y, title=title)
    if grid:
        ax.grid(True)
    if legend:
        ax.legend()
    f.tight_layout()
    f.savefig(base / (name + '.png'), dpi=160)
    plt.close(f)
f, ax = fig()
rs = read('time')
for k, label in [('naive_s', 'Naive'), ('fastpow_s', 'Fastpow'), ('iter_s', 'Iter')]:
    ax.loglog([int(r['b']) for r in rs], [float(r[k]) for r in rs], 'o-', label=label)
end(f, ax, 'time', 'b', 'Время (с)', 'Время выполнения алгоритмов')
f, ax = fig()
rs = read('histogram')
ax.bar([int(r['x']) for r in rs], [int(r['y']) for r in rs], width=1)
end(f, ax, 'histogram', 'Количество решений N', 'Число троек (a,b,c)', 'Распределение количества решений при b ≤ 50', False, False)
f, ax = fig()
rs = read('changes')
ax.plot([int(r['x']) for r in rs], [float(r['y']) for r in rs])
end(f, ax, 'changes', 'b', 'Доля точек с изменением N', 'Доля чувствительных точек', False)
base = root / 'lab2/results'
rs = read('experiments')
with gzip.open(base / 'history.jsonl.gz', 'rt') as f:
    histories = [json.loads(line) for line in f]
labels = {'grid': 'Сетка', 'dichotomy': 'Дихотомия', 'golden': 'Золотое', 'fibonacci': 'Фибоначчи'}

def steps(group, key, method, eps=None, a=None):
    for experiment in histories:
        run = experiment['run']
        if run['group'] != group or run['function'] != key or run['method'] != method:
            continue
        if eps is not None and run['eps'] != eps:
            continue
        if a is not None and run['a'] != a:
            continue
        return experiment['steps']
    raise ValueError('История эксперимента не найдена')
for ratio in (False, True):
    f, ax = fig()
    for method in list(labels)[1:]:
        hist = steps('accuracy', 'f3', method, eps=1e-06)
        ls = [4] + [r[-1] - r[-2] for r in hist]
        arr = [b / a for a, b in zip(ls, ls[1:])] if ratio else ls
        ax.plot(range(len(arr)), arr, '.-', label=labels[method])
    if not ratio:
        ax.set_yscale('log')
    end(f, ax, 'ratios' if ratio else 'lengths', 'Шаг', 'Коэффициент сокращения' if ratio else 'Длина интервала')
for key in ('f3', 'f6'):
    for group, x, y in [('accuracy', 'eps', 'nf'), ('budget', 'nf', 'L'), ('budget', 'nf', 'Ex'), ('budget', 'nf', 'Ef')]:
        f, ax = fig()
        for m, label in labels.items():
            series = [r for r in rs if r['group'] == group and r['function'] == key and (r['method'] == m) and r[y]]
            ax.plot([float(r[x]) for r in series], [float(r[y]) for r in series], '.-', label=label)
        if x == 'eps':
            ax.set_xscale('log')
        if key == 'f6' and y in ('Ef', 'Ex'):
            ax.set_yscale('symlog', linthresh=1e-14)
        else:
            ax.set_yscale('log')
        end(f, ax, key + '_' + x + '_' + y, 'Точность' if x == 'eps' else 'Nf', {'nf': 'Nf', 'L': 'Длина', 'Ex': 'Ошибка точки', 'Ef': 'Ошибка значения'}[y])
for a in (-2, 0.5):
    f, ax = fig()
    xs = [a + (2 - a) * j / 1000 for j in range(1001)]
    ax.plot(xs, [min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15) for x in xs], label='g(x)')
    end(f, ax, 'g_' + str(a), 'x', 'g(x)')
    f, ax = fig()
    for m in list(labels)[1:]:
        hist = steps('two_wells', 'g', m, a=a)
        for k, n in [(-2, 'a'), (-1, 'b')]:
            ax.plot(([a] if k == -2 else [2]) + [s[k] for s in hist], '.-', label=labels[m] + ' ' + n)
    end(f, ax, 'bounds_' + str(a), 'Шаг', 'Граница')
