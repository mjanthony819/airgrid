"""Train AirGrid: day-ahead mean PM2.5 forecast.

Split is by time: 2010-2012 train, 2013 validation (model selection only),
2014 test (never seen during training or selection).
Baselines: persistence (yesterday's mean) and the training climatology.
Models: ridge regression, and a one-hidden-layer network trained with Adam.
"""
import json
import numpy as np

D = np.load('data/dataset.npz', allow_pickle=True)
Xtr, Xva, Xte = D['train'], D['val'], D['test']
ytr, yva, yte = D['y_train'], D['y_val'], D['y_test']
ptr, pva, pte = D['persist_train'], D['persist_val'], D['persist_test']
names = list(D['feature_names'])

mu = Xtr.mean(axis=0)
sd = Xtr.std(axis=0)
sd[sd == 0] = 1.0
Ztr, Zva, Zte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd


def metrics(y, pred):
    err = pred - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {'rmse': rmse, 'mae': mae, 'r2': 1 - ss_res / ss_tot}


# ---- baselines ----------------------------------------------------------
clim = float(ytr.mean())
base = {
    'persistence': metrics(yte, pte),
    'climatology': metrics(yte, np.full_like(yte, clim)),
}

# ---- ridge --------------------------------------------------------------
best = None
for lam in [0.01, 0.1, 1.0, 10.0, 100.0]:
    A = np.hstack([Ztr, np.ones((len(Ztr), 1))])
    AtA = A.T @ A + lam * np.eye(A.shape[1])
    AtA[-1, -1] -= lam  # do not penalise the intercept
    w = np.linalg.solve(AtA, A.T @ ytr)
    val_pred = np.hstack([Zva, np.ones((len(Zva), 1))]) @ w
    val_rmse = float(np.sqrt(np.mean((val_pred - yva) ** 2)))
    if best is None or val_rmse < best[0]:
        best = (val_rmse, lam, w)
val_rmse, lam, w_ridge = best
ridge_test = np.hstack([Zte, np.ones((len(Zte), 1))]) @ w_ridge
ridge = metrics(yte, ridge_test)

# ---- one hidden layer network -------------------------------------------
rng = np.random.default_rng(7)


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
    for ep in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch):
            bi = idx[s:s + batch]
            xb, yb = Ztr[bi], ytr[bi]
            H = np.tanh(xb @ W1 + b1)
            pred = H @ W2 + b2
            err = pred - yb
            g_pred = 2 * err / len(bi)
            gW2 = H.T @ g_pred
            gb2 = g_pred.sum()
            gH = np.outer(g_pred, W2) * (1 - H ** 2)
            gW1 = xb.T @ gH
            gb1 = gH.sum(axis=0)
            grads = [gW1, gb1, gW2, np.array(gb2)]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                mh = m[i] / (1 - 0.9 ** t)
                vh = v[i] / (1 - 0.999 ** t)
                p -= lr * mh / (np.sqrt(vh) + 1e-8)
        val_pred = np.tanh(Zva @ params[0] + params[1]) @ params[2] + params[3]
        vr = float(np.sqrt(np.mean((val_pred - yva) ** 2)))
        if vr < best_val - 1e-4:
            best_val = vr
            best_state = [p.copy() for p in params]
    return best_state, best_val


state, mlp_val = train_mlp()
mlp_test = np.tanh(Zte @ state[0] + state[1]) @ state[2] + state[3]
mlp = metrics(yte, mlp_test)

# ---- report -------------------------------------------------------------
skill = lambda m: 1 - m['rmse'] / base['persistence']['rmse']
rows = [
    ('persistence (yesterday mean)', base['persistence'], 0.0),
    ('climatology (train mean)', base['climatology'], skill(base['climatology'])),
    ('ridge regression (lambda=%.2f)' % lam, ridge, skill(ridge)),
    ('one hidden layer (48 tanh)', mlp, skill(mlp)),
]
print('%-34s %8s %8s %7s %9s' % ('model', 'RMSE', 'MAE', 'R2', 'skill'))
for name, m, sk in rows:
    print('%-34s %8.2f %8.2f %7.3f %8.1f%%' % (name, m['rmse'], m['mae'], m['r2'], sk * 100))
print()
print('test rows:', len(yte), '| persistence RMSE on test: %.2f' % base['persistence']['rmse'])
print('val RMSE ridge %.3f (lambda %.2f), mlp %.3f' % (val_rmse, lam, mlp_val))

export = {
    'task': 'mean PM2.5 over the next 24 hours, from the previous 48 hours plus weather',
    'features': names,
    'mu': mu.tolist(),
    'sd': sd.tolist(),
    'ridge': {'w': w_ridge[:-1].tolist(), 'b': float(w_ridge[-1]), 'lambda': lam},
    'mlp': {
        'W1': state[0].tolist(), 'b1': state[1].tolist(),
        'W2': state[2].tolist(), 'b2': float(state[3]),
    },
    'baselines': {'climatology': clim},
    'metrics': {'persistence': base['persistence'], 'climatology': base['climatology'],
                'ridge': ridge, 'mlp': mlp},
    'n': {'train': int(len(ytr)), 'val': int(len(yva)), 'test': int(len(yte))},
}
with open('model.json', 'w') as f:
    json.dump(export, f)
print('wrote model.json')
