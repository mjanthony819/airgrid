"""Build the hourly feature table for the AirGrid day-ahead PM2.5 forecast.

Validity rules, because the first version of this file got them wrong:

1. Past-only features. PM2.5 is never interpolated. A lag or a rolling window is
   only usable if every hour in it was actually observed; otherwise the row is
   dropped. Weather is forward-filled at most three hours, which only ever
   carries a past reading forward.
2. Observed targets only. The label is the mean of the next 24 hours and it is
   kept only when all 24 hours were observed.
3. Purge at the split boundaries. A row belongs to a period only if its whole
   24-hour label window sits inside that period, so no label crosses from train
   into validation or from validation into test.

Source: UCI "Beijing PM2.5" (CC BY 4.0), 43,824 hourly rows, 2010-2014.
"""
import numpy as np
import pandas as pd

RAW = 'data/PRSA_data_2010.1.1-2014.12.31.csv'
OUT = 'data/dataset.npz'
HORIZON = 24

df = pd.read_csv(RAW)
df['ts'] = pd.to_datetime(df[['year', 'month', 'day', 'hour']])
df = df.set_index('ts').sort_index()
df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq='h'))
pm = pd.to_numeric(df['pm2.5'], errors='coerce')
df['pm'] = pm

# weather: past-only forward fill, three hours at most
for c in ['DEWP', 'TEMP', 'PRES', 'Iws', 'Is', 'Ir']:
    df[c] = df[c].ffill(limit=3)
df['cbwd'] = df['cbwd'].ffill(limit=3)

feat = {}
for lag in [0, 1, 2, 3, 6, 12, 24, 48]:
    feat['pm_lag%d' % lag] = pm.shift(lag)          # NaN if that hour was missing
for w in [6, 24, 48]:
    feat['pm_roll%d' % w] = pm.rolling(w).mean()    # requires all w hours observed
feat['pm_roll24_std'] = pm.rolling(24).std()
feat['temp'] = df['TEMP']
feat['dewp'] = df['DEWP']
feat['pres'] = df['PRES']
feat['wind'] = df['Iws']
feat['snow'] = df['Is']
feat['rain'] = df['Ir']
feat['wind_nw'] = (df['cbwd'] == 'NW').astype(float)
feat['wind_se'] = (df['cbwd'] == 'SE').astype(float)
feat['wind_ne'] = (df['cbwd'] == 'NE').astype(float)
feat['wind_cv'] = (df['cbwd'] == 'cv').astype(float)
feat['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
feat['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
feat['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
feat['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)

data = pd.DataFrame(feat, index=df.index)
# label: mean of the next 24 hours, only when all 24 were observed
data['y'] = pm.shift(-1).rolling(HORIZON).mean().shift(-(HORIZON - 1))
# baseline: mean of the 24 hours ending at the origin, all observed
data['persistence'] = pm.rolling(24).mean()

data = data.dropna()
window_end = data.index + pd.Timedelta(hours=HORIZON)
in_period = window_end.year == data.index.year

train = data[(data.index.year <= 2012) & in_period]
val = data[(data.index.year == 2013) & in_period]
test = data[(data.index.year == 2014) & in_period]

# one origin per day, for a day-level view with no overlapping outcomes
day_test = test[test.index.hour == 0]

feature_cols = [c for c in data.columns if c not in ('y', 'persistence')]
out = {
    'train': train[feature_cols].to_numpy(float),
    'val': val[feature_cols].to_numpy(float),
    'test': test[feature_cols].to_numpy(float),
    'day_test': day_test[feature_cols].to_numpy(float),
    'y_train': train['y'].to_numpy(float),
    'y_val': val['y'].to_numpy(float),
    'y_test': test['y'].to_numpy(float),
    'y_day_test': day_test['y'].to_numpy(float),
    'persist_train': train['persistence'].to_numpy(float),
    'persist_val': val['persistence'].to_numpy(float),
    'persist_test': test['persistence'].to_numpy(float),
    'persist_day_test': day_test['persistence'].to_numpy(float),
    'feature_names': np.array(feature_cols),
    'test_index': np.array([str(t) for t in test.index]),
    'day_test_index': np.array([str(t) for t in day_test.index]),
}
np.savez_compressed(OUT, **out)
print('usable hourly origins:', len(data), '(raw hours 43824)')
print('train %d | val %d | test %d | one-per-day test %d' % (len(train), len(val), len(test), len(day_test)))
print('periods: train %s..%s  val %s..%s  test %s..%s' % (
    train.index.min(), train.index.max(), val.index.min(), val.index.max(), test.index.min(), test.index.max()))
