# Bitcoin Volatility with GARCH(1,1)

Conditional volatility modeling of daily Bitcoin returns (BTC-USD, 2022-01-02 to 2025-12-02, 1,431 observations)
with a **GARCH(1,1)** model and volatility forecasting.

## Pipeline
1. `datos.py` downloads real prices from Yahoo Finance (`yfinance`) and computes log returns.
2. `apli.py` fits GARCH(1,1) with the `arch` library, plots conditional volatility and forecasts it.

## Findings
- Mean daily return 0.045%, standard deviation 2.72%, kurtosis 4.43 → **heavy tails**, as expected for crypto assets.
- Conditional volatility and forecasts in `garch_volatilidad_condicional.csv`, `garch_pronosticos.csv` and `garch_*.png`.

## Run
```bash
pip install -r requirements.txt
python datos.py   # optional: re-download data
python apli.py
```
Interactive version: [arch-garch-dashboard](https://github.com/roberthgm/arch-garch-dashboard).

## Stack
Python · arch · statsmodels · pandas · yfinance · matplotlib

---
*Code comments, notebooks and reports are in Spanish. Spanish documentation: [README.es.md](README.es.md).*
