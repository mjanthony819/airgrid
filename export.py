"""Export what the browser app needs: per-day test predictions and a sample of
test days with their features, so the page can compute its own error numbers."""
import json
import numpy as np

D = np.load('data/dataset.npz', allow_pickle=True)
model = json.load(open('model.json'))

Xte = D['test']
yte = D['y_test']
pte = D['persist_test']
dates = [str(t) for t in D['test_index']]
names = list(D['feature_names'])
mu = np.array(model['mu']); sd = np.array(model['sd'])
Z = (Xte - mu) / sd
ridge = Z @ np.array(model['ridge']['w']) + model['ridge']['b']
W1 = np.array(model['mlp']['W1']); b1 = np.array(model['mlp']['b1'])
W2 = np.array(model['mlp']['W2']); b2 = model['mlp']['b2']
mlp = np.tanh(Z @ W1 + b1) @ W2 + b2

pred = {
    'dates': dates,
    'actual': [round(float(v), 1) for v in yte],
    'ridge': [round(float(v), 1) for v in ridge],
    'mlp': [round(float(v), 1) for v in mlp],
    'persistence': [round(float(v), 1) for v in pte],
}
json.dump(pred, open('test-predictions.json', 'w'))

rng = np.random.default_rng(11)
idx = np.sort(rng.choice(len(yte), size=240, replace=False))
sample = []
for i in idx:
    sample.append({
        'date': dates[i],
        'features': [round(float(v), 3) for v in Xte[i]],
        'actual': round(float(yte[i]), 1),
        'persistence': round(float(pte[i]), 1),
    })
json.dump({'featureNames': names, 'days': sample}, open('test-days.json', 'w'))
print('test rows', len(yte), '| sampled days', len(sample))
