"""Build the hourly feature table for the AirGrid day-ahead PM2.5 forecast.

Source: UCI "Beijing PM2.5" (CC BY 4.0), 43,824 hourly rows, 2010-2014.
Target: mean PM2.5 over the next 24 hours (a full day ahead), which is the
horizon a city health office actually needs.
"""
import numpy as np
import pandas as pd

RAW = 'data/PRSA_data_2010.1.1-2014.12.31.csv'
OUT = 'data/dataset.npz'

df = pd.read_csv(RAW)
df['ts'] = pd.to_datetime(df[['year', 'month', 'day', 'hour']])
df = df.set_index('ts').sort_index()
df['pm'] = pd.to_numeric(df['pm2.5'], errors='coerce')

# full hourly index, then bridge short gaps only (<= 3 hours) and drop the rest
full = pd.date_range(df.index.min(), df.index.max(), freq='h')
df = df.reindex(full)
df['pm'] = df['pm'].interpolate(limit=3, limit_area='inside')
for c in ['DEWP', 'TEMP', 'PRES', 'Iws', 'Is', 'Ir']:
    df[c] = df[c].interpolate(limit=3, limit_area='inside')
df['cbwd'] = df['cbwd'].ffill(limit=3)

df['y'] = df['pm'].shift(-1).rolling(24).mean().shift(-23)  # mean of t+1..t+24
lag_cols = {}
for lag in [0, 1, 2, 3, 6, 12, 24, 48]:
    lag_cols['pm_lag%d' % lag] = df['pm'].shift(lag)
for w in [6, 24, 48]:
    lag_cols['pm_roll%d' % w] = df['pm'].shift(1).rolling(w).mean()
lag_cols['pm_roll24_std'] = df['pm'].shift(1).rolling(24).std()
feat = pd.DataFrame(lag_cols, index=df.index)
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

data = feat.copy()
data['y'] = df['y']
data['persistence'] = df['pm'].shift(1).rolling(24).mean()  # yesterday's mean, the honest baseline
data = data.dropna()

print('rows after cleaning:', len(data))
print('span:', data.index.min(), '->', data.index.max())

years = data.index.year
mask = {
    'train': years <= 2012,
    'val': years == 2013,
    'test': years == 2014,
}
feature_cols = [c for c in data.columns if c not in ('y', 'persistence')]
out = {k: data.loc[m, feature_cols].to_numpy(dtype=np.float64) for k, m in mask.items()}
out['y_train'] = data.loc[mask['train'], 'y'].to_numpy()
out['y_val'] = data.loc[mask['val'], 'y'].to_numpy()
out['y_test'] = data.loc[mask['test'], 'y'].to_numpy()
out['persist_train'] = data.loc[mask['train'], 'persistence'].to_numpy()
out['persist_val'] = data.loc[mask['val'], 'persistence'].to_numpy()
out['persist_test'] = data.loc[mask['test'], 'persistence'].to_numpy()
out['feature_names'] = np.array(feature_cols)
out['test_index'] = np.array([str(t) for t in data.loc[mask['test']].index])
np.savez_compressed(OUT, **out)
print('saved', OUT)
print('train', out['X_train'].shape if 'X_train' in out else data.loc[mask['train'], feature_cols].shape,
      'val', data.loc[mask['val'], feature_cols].shape, 'test', data.loc[mask['test'], feature_cols].shape)
print('features:', feature_cols)
