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
of the obvious benchmark, yesterday's average. Two models ship: ridge regression
and a one-hidden-layer network. Both run in the browser from exported weights.

## Technical explanation

- 26 features: PM2.5 lags (0, 1, 2, 3, 6, 12, 24, 48 h), rolling means (6, 24, 48 h),
  24-hour standard deviation, temperature, dew point, pressure, wind speed, snow,
  rain, four wind-direction indicators, cyclical hour and month.
- Target: mean PM2.5 over the next 24 hours.
- Split by time: 2010-2012 train, 2013 validation for model selection, 2014 test.
- Ridge penalty chosen on validation only. The network is 48 tanh units trained
  with Adam, early-stopped on validation.

## Results (2014, held out, 8,175 days)

| model | RMSE | MAE | R² | skill vs persistence |
| --- | --- | --- | --- | --- |
| yesterday's mean | 75.09 | 52.61 | 0.152 | - |
| climatology | 81.59 | 58.91 | -0.001 | -8.7% |
| ridge | 52.88 | 37.17 | 0.580 | 29.6% |
| network | 52.22 | 36.58 | 0.590 | 30.5% |

The page recomputes these in the browser from the shipped predictions.

## Development process

- The first feature set used only the last 24 hours of PM2.5 and no weather; it
  barely beat persistence, which is why weather and the 48-hour window are in.
- A random train/test split was rejected: it leaks future hours into training and
  inflates the score. The split is by year.
- The climatology baseline was added because persistence alone can flatter a
  model in a city with a strong seasonal cycle.

## Limits

One city and 2010-2014 data; a daily mean, not a street reading; no source
attribution; airport weather rather than city weather. Stated on the page too.

## Data

UCI Beijing PM2.5, CC BY 4.0, attributed on the page and in the README.

## AI disclosure

Built with AI assistance: the training scripts, the models, the evaluation and the
page were produced by an AI agent on the account holder's behalf, and every number
reported was produced by running the shipped code.
