# AirGrid - UrbanForge submission

Track: AI & Automation (urban air quality). Solo entry.

Live: https://mjanthony819.github.io/airgrid/
Repo: https://github.com/mjanthony819/airgrid

## The problem

City air-quality dashboards report the last hour. A health office cannot act on
that: it needs tomorrow. School outdoor hours, advisories for respiratory
patients and traffic restrictions are all decided a day ahead.

## The solution

AirGrid forecasts the mean PM2.5 for the next 24 hours from the previous 48 hours
of measurements and airport weather, and it publishes its error next to the error
of the obvious benchmark, yesterday's average. Two models ship, ridge regression
and a one-hidden-layer network, both running in the browser from exported weights.

## Technical explanation

- 26 features: PM2.5 lags (0, 1, 2, 3, 6, 12, 24, 48 h), rolling means (6, 24, 48 h),
  24-hour standard deviation, temperature, dew point, pressure, cumulative wind
  speed, snow, rain, four wind-direction indicators, cyclical hour and month.
- Target: mean PM2.5 over the next 24 hours, kept only when all 24 hours were
  actually observed.
- Past-only features: PM2.5 is never interpolated; weather is forward-filled at
  most three hours. No observation after the forecast origin reaches its features.
- Purged split: a row belongs to a period only if its whole 24-hour label window
  sits inside it. 2010-2012 train, 2013 validation for model selection, 2014 test.
- Ridge penalty chosen on validation only. The network is 48 tanh units trained
  with Adam, early-stopped on validation.

## Results (2014, held out)

All 6,784 hourly origins:

| model | RMSE | MAE | R² | skill vs persistence |
| --- | --- | --- | --- | --- |
| yesterday's mean | 74.57 | 51.71 | 0.114 | - |
| climatology | 79.23 | 58.26 | -0.000 | -6.2% |
| ridge | 52.54 | 36.99 | 0.560 | 29.5% |
| network | 52.96 | 36.69 | 0.553 | 29.0% |

One origin per day, 282 days:

| model | RMSE | MAE | R² | skill |
| --- | --- | --- | --- | --- |
| yesterday's mean | 74.64 | 52.52 | 0.075 | - |
| ridge | 50.41 | 36.63 | 0.578 | 32.5% |
| network | 51.05 | 36.17 | 0.567 | 31.6% |

Hourly origins overlap, so the day-level view is the one to quote. These are
retrospective numbers on one city, not an operational forecast.

## Development process

- The first pipeline interpolated PM2.5 across the whole timeline before forming
  lags, which let later observations into earlier forecasts. It was rebuilt to use
  observed values only and to drop rows that need a missing hour.
- The first split was by forecast timestamp with no purge, so labels crossed the
  train/validation and validation/test boundaries. The split now requires each
  24-hour label window to sit inside its period.
- A random train/test split was rejected for the same reason: it leaks future
  hours into training.
- The climatology baseline is in the table even though it makes the dataset look
  noisier; on this data the recent past beats the seasonal average.
- The page reports hourly origins and a one-per-day slice separately, because
  counting overlapping outcomes as independent samples overstates the evidence.

## Limits

One city and 2010-2014 data; a daily mean, not a street reading; no source
attribution; airport weather rather than city weather; about 28% of raw hours
dropped because a needed hour was missing. Stated on the page too.

## Data

UCI Beijing PM2.5, CC BY 4.0, attributed on the page and in the README.

## AI disclosure

Built with AI assistance: the training scripts, the models, the evaluation and the
page were produced by an AI agent on the account holder's behalf, and every number
reported was produced by running the shipped code.
