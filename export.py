"""Export what the browser app needs: per-origin test predictions and the
one-per-day test slice, so the page can compute its own error numbers."""
import json
import numpy as np

D = np.load('data/dataset.npz', allow_pickle=True)
model = json.load(open('model.json'))
names = list(D['feature_names'])
mu = np.array(model['mu']); sd = np.array(model['sd'])
W1 = np.array(model['mlp']['W1']); b1 = np.array(model['mlp']['b1'])
W2 = np.array(model['mlp']['W2']); b2 = model['mlp']['b2']
w = np.array(model['ridge']['w']); rb = model['ridge']['b']


def predict(X):
    Z = (X - mu) / sd
    ridge = Z @ w + rb
    mlp = np.tanh(Z @ W1 + b1) @ W2 + b2
    return ridge, mlp


for xkey, ykey, pkey, ikey, out in [
    ('test', 'y_test', 'persist_test', 'test_index', 'test-predictions.json'),
    ('day_test', 'y_day_test', 'persist_day_test', 'day_test_index', 'day-predictions.json'),
]:
    X = D[xkey]
    ridge, mlp = predict(X)
    payload = {
        'dates': [str(t) for t in D[ikey]],
        'actual': [round(float(v), 1) for v in D[ykey]],
        'ridge': [round(float(v), 1) for v in ridge],
        'mlp': [round(float(v), 1) for v in mlp],
        'persistence': [round(float(v), 1) for v in D[pkey]],
    }
    json.dump(payload, open(out, 'w'))
    print(xkey, len(payload['dates']), 'rows ->', out)

X = D['day_test']
ridge, mlp = predict(X)
days = []
for i in range(len(X)):
    days.append({
        'date': str(D['day_test_index'][i]),
        'features': [round(float(v), 3) for v in X[i]],
        'actual': round(float(D['y_day_test'][i]), 1),
        'persistence': round(float(D['persist_day_test'][i]), 1),
        'ridge': round(float(ridge[i]), 1),
        'mlp': round(float(mlp[i]), 1),
    })
json.dump({'featureNames': names, 'days': days}, open('test-days.json', 'w'))
print('wrote test-days.json with', len(days), 'days')
