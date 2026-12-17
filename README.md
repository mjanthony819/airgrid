# AirGrid

A day-ahead PM2.5 forecast for city air-quality teams, with the numbers it has to
beat stated on the same page.

Live: https://mjanthony819.github.io/airgrid/

The problem: a health office acts a day ahead. School outdoor hours, advisories
for respiratory patients, traffic restrictions. Most air-quality dashboards show
the last hour. AirGrid forecasts the mean PM2.5 for the next 24 hours, and it
publishes its error next to the error of the obvious benchmark, yesterday's
average.

## Measured on a year the model never saw

Split by time, not at random: 2010-2012 train, 2013 for choosing the model, 2014
test. The numbers below are recomputed in the browser from the shipped
predictions, so what the page shows is what the code produced.

| model | RMSE (µg/m³) | MAE | R² | skill vs yesterday's mean |
| --- | --- | --- | --- | --- |
| yesterday's mean (baseline) | 75.09 | 52.61 | 0.152 | - |
| training climatology | 81.59 | 58.91 | -0.001 | -8.7% |
| ridge regression | 52.88 | 37.17 | 0.580 | 29.6% |
| one hidden layer, 48 tanh units | **52.22** | **36.58** | **0.590** | **30.5%** |

8,175 test days. The network removes about 30% of the baseline's error. The
climatology baseline is worse than persistence, which is worth saying: in this
city the recent past beats the seasonal average.

## What the model sees

26 features, all from the previous 48 hours:

- PM2.5 at lags 0, 1, 2, 3, 6, 12, 24, 48 hours, rolling means over 6, 24 and 48
  hours, and the 24-hour standard deviation
- temperature, dew point, pressure, cumulative wind speed, snow and rain
- wind direction as four one-hot indicators (NW, SE, NE, calm)
- cyclical hour of day and month

Target: the mean PM2.5 over the following 24 hours. It is a harder target than
the next hour and it is the one a city can act on.

## What runs where

- `prepare.py` builds the feature table from the raw CSV.
- `train.py` trains both models, selects the ridge penalty on 2013, and
  writes `model.json`.
- `export.py` writes `test-predictions.json` and `test-days.json`, the
  files the page reads.
- `app.js` runs the exported network and the ridge model in the browser. No
  server, no API key, no data leaving the page.

Reproduce end to end:

```
curl -sLO 'https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip'
unzip beijing+pm2+5+data.zip -d data   # into data/ next to the scripts
python3 prepare.py && python3 train.py && python3 export.py
```

The training scripts need only numpy and pandas.

## Data and licence

UCI Machine Learning Repository, "Beijing PM2.5" (donated by Song Chen), licensed
CC BY 4.0: https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data

Hourly PM2.5 from the US Embassy in Beijing and meteorological readings from
Beijing Capital International Airport, 2010-2014. 43,824 raw hours, 38,437 usable
after bridging gaps of three hours or less and dropping the rest. The raw CSV is
not committed here; the scripts fetch it.

## Limits

- One city, 2010-2014. It is not a model of any other city and it should not be
  pointed at one without retraining.
- It forecasts a daily mean. That is not a street-level reading and it says
  nothing about indoor air.
- It does not attribute sources; it does not tell you which factory or road
  caused a number.
- Weather is the airport's, not the city's, and the two differ.
- Missing PM2.5 is bridged for up to three hours; longer gaps are dropped, which
  removes about 12% of the hours.

## Provenance

Built with AI assistance: the training scripts, the model, the evaluation and the
page were produced by an AI agent on the account holder's behalf. Every number in
this file was produced by running the shipped code.
