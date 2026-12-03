import os, json, math
from statistics import median as med

def pct(a, q):
    a = sorted(a); return a[min(len(a) - 1, int(q * len(a)))]

def active(t, v):
    thr = 0.18 * pct(v, 0.7)
    sv = sorted(v)
    gap = max(range(len(sv) - 1), key=lambda i: sv[i + 1] / sv[i])
    if sv[gap + 1] / sv[gap] > 3 and sv[gap] < .25 * pct(v, .9):
        thr = math.sqrt(sv[gap] * sv[gap + 1])
    return [(x, math.log(y)) for x, y in zip(t, v) if y > thr]

def deglitch(p):
    out = []
    for i, (x, y) in enumerate(p):
        if 0 < i < len(p) - 1:
            a, b = p[i - 1][1], p[i + 1][1]
            if abs(a - b) < 0.35 and abs(y - a) > 0.75 and abs(y - b) > 0.75:
                continue
        out.append((x, y))
    return out

def bins(p):
    nb = min(48, max(16, len(p) // 2))
    t0, t1 = p[0][0], p[-1][0]; w = (t1 - t0) / nb or 1
    g = [[] for _ in range(nb)]
    for x, y in p:
        g[min(nb - 1, int((x - t0) / w))].append((x, y))
    return [(med([a for a, _ in c]), pct([b for _, b in c], .7),
             min(len(c), 5) ** .5) for c in g if c], w

def classify(p):
    b, bw = bins(p)
    T = [x for x, _, _ in b]; Y = [y for _, y, _ in b]; W = [w for _, _, w in b]
    n = len(b)
    dif = [Y[i + 1] - Y[i] for i in range(n - 1)]
    s = min(.35, max(.02, 1.4826 * med([abs(d - med(dif)) for d in dif]) / 1.414))
    def cost(pred):
        return sum(w * (math.sqrt(1 + ((y - q) / (2.5 * s)) ** 2) - 1)
                   for y, q, w in zip(Y, pred, W))
    need = max(.13, 2.5 * s)
    best = (cost([med(Y)] * n), 'no_change', None)
    pen = 1.2
    for i in range(2, n - 3):
        if T[i] - T[0] < 6: continue
        pre = med(Y[:i])
        # step / finite ramp to plateau
        for j in range(i, min(n - 2, i + 13)):
            if T[-1] - T[j] < 8: continue
            post = med(Y[j:])
            if post - pre < need: continue
            pred = [pre if k < i else post if k >= j else
                    pre + (post - pre) * (k - i + 1) / (j - i + 1)
                    for k in range(n)]
            c = cost(pred) + pen + (3 if j > i else 0)
            h = (j + n) // 2
            drop = med(Y[j:h]) - med(Y[h:]) if h > j else 0
            if drop > .3 * (post - pre): c += 4 * drop / s
            if c < best[0]:
                on = T[i] - bw / 2
                best = (c, 'step_stable', -on if j > i else on)
        # sustained rise: linear / slowing / accelerating in log space
        span = T[-1] - T[i]
        if span >= 10:
            for f in (lambda u: u, lambda u: u ** .5, lambda u: u * u):
                sh = [0 if k < i else f((T[k] - T[i]) / span) for k in range(n)]
                den = sum(w * q * q for q, w in zip(sh, W))
                if not den: continue
                a = sum(w * q * (y - pre) for q, y, w in zip(sh, Y, W)) / den
                if a < need: continue
                c = cost([pre + a * q for q in sh]) + pen
                late = [y for x, y in zip(T, Y) if T[-1] - 14 <= x < T[-1] - 7]
                if late and med(Y[-3:]) - med(late) < .03: c += 4
                if c < best[0]: best = (c, 'sustained_rise', T[i] - bw / 2)
        # spike with recovery
        for pk in range(i + 1, n - 3):
            if T[pk] - T[i] > 45: break
            for r in range(pk + 1, n - 1):
                if T[r] - T[pk] > 60: break
                if T[r] - T[i] < 6: continue
                base = med(Y[:i])
                tail = med(Y[r:]) - base
                sh = []
                for k in range(n):
                    if k < i or k >= r: sh.append(0)
                    elif k <= pk: sh.append((k - i + 1) / (pk - i + 1))
                    else: sh.append(max(.55, 1 - .45 * (k - pk) / (r - pk)))
                den = sum(w * q * q for q, w in zip(sh, W))
                a = sum(w * q * (y - base) for q, y, w in zip(sh, Y, W)) / den
                if a < need or tail > .55 * a: continue
                sup = sum(W[k] ** 2 for k in range(n)
                          if Y[k] > base + .5 * a)
                if sup < 6: continue
                pred = [base + a * q + (tail if k >= r else 0)
                        for k, q in enumerate(sh)]
                c = cost(pred) + pen + .4
                if c < best[0]: best = (c, 'spike_recovery', T[i] - bw / 2)
    if best[1] != 'no_change' and best[0] > cost([med(Y)] * n) - 1.0:
        return 'no_change', None
    return best[1], best[2]

def refine(q, lab, on):
    if on is None: return None
    if on < 0: return -on  # ramp onset from model
    if lab in ('sustained_rise', 'spike_recovery'):
        base = med([y for x, y in q if x < on + 5] or [q[0][1]])
        eff = (pct([y for _, y in q], .92) if lab == 'spike_recovery'
               else med([y for _, y in q[-8:]])) - base
        thr = base + max(.12, .18 * eff)
        for i, (x, y) in enumerate(q):
            if x < on - 5: continue
            nxt = [b for _, b in q[i:i + 6]]
            if len(nxt) >= 4 and med(nxt) > thr:
                return x
        return on
    best = (1e18, on)
    for i, (x, y) in enumerate(q):
        if not on - 12 <= x <= on + 12: continue
        pre = [b for a, b in q if x - 40 <= a < x]
        post = [b for a, b in q if x <= a < x + 30]
        if len(pre) < 4 or len(post) < 3: continue
        c = sum(abs(b - med(pre)) for b in pre) / len(pre) + \
            sum(abs(b - med(post)) for b in post) / len(post)
        if c < best[0]: best = (c, x)
    return best[1]

def solve(t, v):
    p = active(t, v)
    if len(p) < 15 or p[-1][0] - p[0][0] < 14:
        return 'insufficient_data', None
    q = deglitch(p)
    # rule C: clear elevated tail of 2-5 readings only
    for k in range(2, 6):
        if len(q) <= k + 8: break
        tail, pre = q[-k:], q[:-k]
        base = med([y for _, y in pre])
        noise = med([abs(y - base) for _, y in pre]) * 1.4826
        lift = med([y for _, y in tail]) - base
        if lift < max(.35, 5 * noise): continue
        if min(y for _, y in tail) < base + .6 * lift: continue
        if pre[-1][1] > base + .5 * lift: continue
        if pct([y for _, y in pre], .9) > base + lift - .15: continue
        if tail[0][1] - tail[-1][1] > .45 * lift: continue  # decaying transient
        last_pre = max(x for x, _ in p if x < tail[0][0])
        if p[-1][0] - (last_pre + tail[0][0]) / 2 >= 7: continue
        lab, on = classify(pre)
        if lab != 'no_change': return lab, refine(pre, lab, on)
        return 'insufficient_data', None
    lab, on = classify(q)
    return lab, refine(q, lab, on)

def main():
    src = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    dst = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(dst, exist_ok=True)
    for name in sorted(os.listdir(src)):
        if not name.endswith('.in'): continue
        d = json.load(open(os.path.join(src, name)))
        lab, on = solve(d['timestamps'], d['values'])
        if on is not None:
            on = min(max(on, d['timestamps'][0]), d['timestamps'][-1])
        with open(os.path.join(dst, name[:-3] + '.out'), 'w') as f:
            f.write(json.dumps({'label': lab, 'onset_time': on}) + '\n')

if __name__ == '__main__':
    main()
