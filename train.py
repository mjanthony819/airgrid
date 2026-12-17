"""Train AirGrid: day-ahead mean PM2.5 forecast.

Split by time with a purge: a row belongs to a period only if its whole 24-hour
label window sits inside that period (see prepare.py). 2010-2012 train, 2013
validation for choosing the model, 2014 test.

Reported twice: over all hourly forecast origins in the test year, and over a
one-origin-per-day slice (midnight origins) so overlapping 24-hour outcomes do
not inflate the apparent sample size.
"""
import json
import numpy as np

D = np.load('data/dataset.npz', allow_pickle=True)
Xtr, Xva, Xte, Xday = D['train'], D['val'], D['test'], D['day_test']
ytr, yva, yte, yday = D['y_train'], D['y_val'], D['y_test'], D['y_day_test']
pte, pday = D['persist_test'], D['persist_day_test']
names = list(D['feature_names'])

mu, sd = Xtr.mean(0), Xtr.std(0)
sd[sd == 0] = 1.0
Ztr, Zva, Zte, Zday = [(X - mu) / sd for X in (Xtr, Xva, Xte, Xday)]


def metrics(y, pred):
    err = pred - y
    return {
        'rmse': float(np.sqrt(np.mean(err ** 2))),
        'mae': float(np.mean(np.abs(err))),
        'r2': float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
        'n': int(len(y)),
    }


clim = float(ytr.mean())
A = np.hstack([Ztr, np.ones((len(Ztr), 1))])
best = None
for lam in [0.01, 0.1, 1.0, 10.0, 100.0]:
    AtA = A.T @ A + lam * np.eye(A.shape[1])
    AtA[-1, -1] -= lam
    w = np.linalg.solve(AtA, A.T @ ytr)
    vr = float(np.sqrt(np.mean((np.hstack([Zva, np.ones((len(Zva), 1))]) @ w - yva) ** 2)))
    if best is None or vr < best[0]:
        best = (vr, lam, w)
val_rmse, lam, w_ridge = best


def ridge_pred(Z):
    return np.hstack([Z, np.ones((len(Z), 1))]) @ w_ridge


def train_mlp(hidden=48, epochs=260, lr=1e-3, batch=256, seed=7):
    rng = np.random.default_rng(seed)
    n, d = Ztr.shape
    W1 = rng.normal(0, np.sqrt(2 / d), (d, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0, np.sqrt(2 / hidden), hidden)
    b2 = 0.0
    params = [W1, b1, W2, np.array(b2)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_state, best_val = None, float('inf')
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch):
            bi = idx[s:s + batch]
            xb, yb = Ztr[bi], ytr[bi]
            H = np.tanh(xb @ params[0] + params[1])
            pred = H @ params[2] + params[3]
            g = 2 * (pred - yb) / len(bi)
            gW2 = H.T @ g
            gb2 = g.sum()
            gH = np.outer(g, params[2]) * (1 - H ** 2)
            grads = [xb.T @ gH, gH.sum(0), gW2, np.array(gb2)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                p -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        vr = float(np.sqrt(np.mean((np.tanh(Zva @ params[0] + params[1]) @ params[2] + params[3] - yva) ** 2)))
        if vr < best_val - 1e-4:
            best_val, best_state = vr, [p.copy() for p in params]
    return best_state, best_val


state, mlp_val = train_mlp()


def mlp_pred(Z):
    return np.tanh(Z @ state[0] + state[1]) @ state[2] + state[3]


def table(y, persist, preds):
    base = metrics(y, persist)
    rows = {'persistence': base, 'climatology': metrics(y, np.full_like(y, clim))}
    for k, p in preds.items():
        m = metrics(y, p)
        m['skill'] = 1 - m['rmse'] / base['rmse']
        rows[k] = m
    return rows


hourly = table(yte, pte, {'ridge': ridge_pred(Zte), 'mlp': mlp_pred(Zte)})
daily = table(yday, pday, {'ridge': ridge_pred(Zday), 'mlp': mlp_pred(Zday)})

print('%-30s %8s %8s %7s %9s %7s' % ('model', 'RMSE', 'MAE', 'R2', 'skill', 'n'))
for label, rows in (('hourly origins, 2014', hourly), ('one origin per day, 2014', daily)):
    print('--', label)
    for k, m in rows.items():
        print('%-30s %8.2f %8.2f %7.3f %8s %7d' % (
            k, m['rmse'], m['mae'], m['r2'],
            ('%.1f%%' % (m['skill'] * 100)) if 'skill' in m else '-', m['n']))
print()
print('val RMSE ridge %.3f (lambda %.2f), mlp %.3f' % (val_rmse, lam, mlp_val))

json.dump({
    'task': 'mean PM2.5 over the next 24 hours, past-only features, purged split',
    'features': names, 'mu': mu.tolist(), 'sd': sd.tolist(),
    'ridge': {'w': w_ridge[:-1].tolist(), 'b': float(w_ridge[-1]), 'lambda': lam},
    'mlp': {'W1': state[0].tolist(), 'b1': state[1].tolist(), 'W2': state[2].tolist(), 'b2': float(state[3])},
    'baselines': {'climatology': clim},
    'metrics': {'hourly': hourly, 'daily': daily},
    'n': {'train': int(len(ytr)), 'val': int(len(yva)), 'test': int(len(yte)), 'day_test': int(len(yday))},
}, open('model.json', 'w'))
print('wrote model.json')
