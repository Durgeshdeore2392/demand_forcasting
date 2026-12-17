# Demand Forecasting with Machine Learning

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Forecast daily retail demand 7 days ahead, compare machine learning with simple statistical baselines, quantify uncertainty, and translate forecast accuracy into **inventory savings**.

**Live dashboard:** open `docs/index.html`, or publish it with GitHub Pages (see below).

## What is in the project

| Step | What it does |
|------|--------------|
| Data | Simulated panel of 12 products over 2 years: trend, weekly and yearly seasonality, promotions, and 3 slow, intermittent sellers |
| Models | Seasonal naive, 28-day average, Ridge regression, gradient boosting (one global model across all products) |
| Validation | Time-based split: train, calibration (60 days), test (84 days). Features use lags of 7+ days, so there is no leakage |
| Metrics | WAPE, RMSE, MAE, bias. WAPE is used instead of MAPE because it stays defined when demand is zero |
| Uncertainty | Split-conformal 90% prediction intervals per product, with measured coverage |
| **Inventory what-if** | Converts forecast error into safety stock and holding cost, with adjustable service level, lead time and holding cost |

## Results (seed 42)

| Model | WAPE | RMSE |
|-------|------|------|
| Seasonal naive | 29.1% | 15.69 |
| 28-day average | 25.9% | 13.95 |
| Ridge regression | 21.0% | 10.89 |
| **Gradient boosting** | **19.1%** | **9.80** |

Gradient boosting cuts WAPE by about a third versus the naive baseline, and the 90% intervals cover 89.1% of test days.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/pipeline.py      # trains models, prints metrics, writes docs/data.js
pytest -q                   # unit tests
python -m http.server -d docs 8000   # then open http://localhost:8000
```

## Publish the dashboard

1. Push the repo to GitHub.
2. Go to **Settings > Pages**, choose **Deploy from a branch**, branch `main`, folder `/docs`.
3. Your dashboard appears at `https://<your-username>.github.io/<repo-name>/`.

## Use your own data

Replace `make_data()` in `src/pipeline.py` with a function that returns a DataFrame with columns `date, sku, demand, promo, price`. The M5 (Walmart) dataset on Kaggle fits this shape after a melt. Everything else, including the dashboard, updates automatically.

## Project structure

```
src/pipeline.py     data, features, models, conformal intervals, export
src/metrics.py      WAPE, RMSE, MAE, bias, conformal quantile, safety stock
tests/              unit tests
docs/               static dashboard (index.html) and generated data.js
.github/workflows/  CI: tests plus a full pipeline run
```

## Limitations

- Data is simulated, so absolute numbers say nothing about a real business. The method comparison is what carries over.
- Safety stock assumes independent daily errors and uses average price as unit cost.
- Intervals assume the calibration window resembles the future (exchangeability).

## License

MIT
