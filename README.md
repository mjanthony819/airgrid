# AirGrid

A day-ahead PM2.5 forecast for city air-quality teams, with the numbers it has to
beat stated on the same page.

Live: https://mjanthony819.github.io/airgrid/

The problem: a health office acts a day ahead. School outdoor hours, advisories
for respiratory patients, traffic restrictions. Most air-quality dashboards show
the last hour. AirGrid forecasts the mean PM2.5 for the next 24 hours, and it
publishes its error next to the error of the obvious benchmark, yesterday's
average.

## A preliminary retrospective benchmark, not an operational result

Everything below is a retrospective measurement on one city's 2014 data. It is
evidence that the approach works on that data, and nothing more: it is not a
deployed forecast, not a claim about any other city, and not a claim about
forecast skill in live operation.

## Validity rules this pipeline follows

Three things had to be fixed before any number here meant anything, and the code
now enforces all three:

1. **Past-only features.** PM2.5 is never interpolated. A lag or a rolling window
   is used only when every hour in it was observed; otherwise the row is dropped.
   Weather is forward-filled at most three hours, which only carries a past
   reading forward. No observation from after the forecast origin reaches that
   forecast's features.
2. **Observed targets only.** The label is the mean of the next 24 hours and it
   is kept only when all 24 hours were observed.
3. **A purged split.** A row belongs to a period only if its whole 24-hour label
   window sits inside that period, so no label crosses from train into validation
   or from validation into test. Split by time: 2010-2012 train, 2013 validation
   for choosing the model, 2014 test.

## Measured on the held-out year

Two views, because hourly forecast origins overlap: consecutive origins share 23
of their 24 outcome hours, so counting them as independent samples overstates how
much evidence there is.

All hourly origins in 2014 (6,784):

| model | RMSE (µg/m³) | MAE | R² | skill vs yesterday's mean |
| --- | --- | --- | --- | --- |
| yesterday's mean (baseline) | 74.57 | 51.71 | 0.114 | - |
| training climatology | 79.23 | 58.26 | -0.000 | -6.2% |
| ridge regression | **52.54** | 36.99 | **0.560** | **29.5%** |
| one hidden layer, 48 tanh | 52.96 | 36.69 | 0.553 | 29.0% |

One origin per day, midnight origins only (282 days):

| model | RMSE | MAE | R² | skill |
| --- | --- | --- | --- | --- |
| yesterday's mean | 74.64 | 52.52 | 0.075 | - |
| ridge regression | **50.41** | 36.63 | **0.578** | **32.5%** |
| one hidden layer, 48 tanh | 51.05 | 36.17 | 0.567 | 31.6% |

The day-level view is the one to quote: 282 independent-ish days, about 32% of the
baseline error removed. The network does not beat ridge here, which is worth
saying rather than hiding.

## What the model sees

26 features, all from the previous 48 hours:

- PM2.5 at lags 0, 1, 2, 3, 6, 12, 24, 48 hours, rolling means over 6, 24 and 48
  hours, and the 24-hour standard deviation
- temperature, dew point, pressure, cumulative wind speed, snow and rain
- wind direction as four one-hot indicators (NW, SE, NE, calm)
- cyclical hour of day and month

Target: the mean PM2.5 over the following 24 hours.

## What runs where

- `prepare.py` builds the feature table and applies the validity rules above.
- `train.py` trains both models, selects the ridge penalty on 2013, and writes
  `model.json`.
- `export.py` writes `test-predictions.json`, `day-predictions.json` and
  `test-days.json`, the files the page reads.
- `app.js` runs the exported models in the browser. No server, no API key, no data
  leaving the page.

Reproduce end to end:

```
curl -sLO 'https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip'
unzip beijing+pm2+5+data.zip -d data
python3 prepare.py && python3 train.py && python3 export.py
```

The training scripts need only numpy and pandas.

## Data and licence

UCI Machine Learning Repository, "Beijing PM2.5" (donated by Song Chen), licensed
CC BY 4.0: https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data

Hourly PM2.5 from the US Embassy in Beijing and meteorological readings from
Beijing Capital International Airport, 2010-2014. 43,824 raw hours; 31,731 usable
forecast origins once the validity rules are applied. The raw CSV is not committed
here; the scripts fetch it.

## Limits

- One city, 2010-2014. It is not a model of any other city and should not be
  pointed at one without retraining.
- It forecasts a daily mean. That is not a street-level reading and it says
  nothing about indoor air.
- It does not attribute sources.
- Weather is the airport's, not the city's, and the two differ.
- Rows needing an unobserved hour are dropped, which removes about 28% of the raw
  hours. That is a lot, and it is the price of not inventing data.

## Provenance

Built with AI assistance: the training scripts, the models, the evaluation and the
page were produced by an AI agent on the account holder's behalf. Every number in
this file was produced by running the shipped code.
