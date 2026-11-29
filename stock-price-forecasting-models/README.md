# Stock Price Forecasting Models

A notebook based prototype comparing seasonal ARIMA and K-nearest-neighbors regression on historical daily OHLCV data.

## Project overview

The notebooks load a historical stock CSV, prepare closing-price and date-derived features, fit forecasting models, and visualize predictions. This is a course-scale prototype, not a production trading system.

## Repository contents

- `arima-stock-forecast.ipynb`: seasonal ARIMA forecasting workflow.
- `knn-stock-forecast.ipynb`: KNN regression and feature workflow.
- `environment-setup.ipynb`: package installation/setup notebook.
- `data.csv`: the historical OHLCV data file located with the project.
- `requirements.txt`: Python dependencies.
- `.gitignore`: excluded local and generated files.
- This `README.md`: project description and limitations.

## Not included / known gaps

- No separate experimental report or presentation was found.
- No source attribution or exchange information was recorded for `data.csv`.
- Dependency versions were not pinned in the original project.
- Results in the original notebooks have not been independently rerun. The recorded ARIMA RMSE is 87.9031; the KNN score is 224.5823, but its metric context and comparability need review.
- This repository does not include a production service or a trading strategy/backtest.

## Technical architecture

1. Load OHLCV data using pandas.
2. Prepare closing prices and date-based features.
3. Fit a seasonal ARIMA model or KNN regressor.
4. Compare recorded predictions and visualize the series.

## Tech stack

Python, Jupyter, pandas, NumPy, Matplotlib, pmdarima, scikit-learn, and a fastai tabular date-feature utility.

## Installation and usage

Use Python 3.10 or later in a clean environment:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Open either analysis notebook in Jupyter. Both expect `data.csv` in the repository root.

## Reproducibility notes

Notebook output cells were cleared in the uploaded copies to remove machine-specific paths and stale state. The original local files were left unchanged. Document the CSV source and review the evaluation methodology before broader redistribution or using the metrics as a model comparison.
