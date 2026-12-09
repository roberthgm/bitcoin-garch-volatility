# Volatilidad de Bitcoin con GARCH(1,1)

Modelado de la volatilidad condicional de los retornos diarios de Bitcoin (BTC-USD, 2022-01-02 a 2025-12-02,
1 431 observaciones) con un modelo GARCH(1,1) y pronóstico de volatilidad.

## Flujo
1. `datos.py`: descarga los precios reales desde Yahoo Finance (`yfinance`) y calcula los retornos logarítmicos.
2. `apli.py`: ajusta GARCH(1,1) con la librería `arch`, grafica la volatilidad condicional y pronostica.

## Resultados principales
- Retorno diario medio 0.045 %, desviación estándar 2.72 %, curtosis 4.43: **colas pesadas**, como se espera en criptoactivos.
- Volatilidad condicional y pronóstico en `garch_volatilidad_condicional.csv`, `garch_pronosticos.csv` y las figuras `garch_*.png`.
- Informe de avance: `avance2.pdf`. Tablas listas para LaTeX: `resultados_latex.txt`.

## Ejecutar
```bash
pip install -r requirements.txt
python datos.py     # opcional: vuelve a descargar los datos
python apli.py
```

Hay una versión interactiva (dashboard web ARCH/GARCH) en
[`03-apps-de-datos/dashboard-arch-garch`](../../03-apps-de-datos/dashboard-arch-garch).

**Stack:** Python · arch · statsmodels · pandas · yfinance · matplotlib
