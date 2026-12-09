"""
Script SIMPLE para descargar datos REALES de Bitcoin
Autor: Tu análisis GARCH
Fecha: Diciembre 2025
"""

import yfinance as yf
import pandas as pd
import numpy as np

# ========================================
# 1. DESCARGAR DATOS REALES
# ========================================
print("="*60)
print("DESCARGANDO DATOS REALES DE BITCOIN")
print("="*60)

# Descargar Bitcoin desde Yahoo Finance
btc = yf.download('BTC-USD', start='2022-01-01', end='2025-12-03', progress=True)

# Asegurarnos de que es un DataFrame
if isinstance(btc, pd.Series):
    btc = btc.to_frame()

# Si las columnas tienen múltiples niveles, aplanarlas
if isinstance(btc.columns, pd.MultiIndex):
    btc.columns = btc.columns.get_level_values(0)

print(f"\n✓ Descargados {len(btc)} días de datos")
print(f"✓ Período: {btc.index[0].date()} a {btc.index[-1].date()}")

# Acceder al precio de cierre de forma segura
precio_inicial = float(btc['Close'].iloc[0])
precio_final = float(btc['Close'].iloc[-1])

print(f"✓ Precio inicial: ${precio_inicial:,.2f}")
print(f"✓ Precio final: ${precio_final:,.2f}")
print(f"✓ Cambio total: {((precio_final/precio_inicial - 1) * 100):,.2f}%")

# ========================================
# 2. CALCULAR RETORNOS
# ========================================
print("\n" + "="*60)
print("CALCULANDO RETORNOS LOGARÍTMICOS")
print("="*60)

btc['Returns'] = 100 * np.log(btc['Close'] / btc['Close'].shift(1))
btc = btc.dropna()

print(f"✓ {len(btc)} retornos calculados")

# ========================================
# 3. ESTADÍSTICAS DESCRIPTIVAS
# ========================================
returns = btc['Returns']

stats = {
    'Media': float(returns.mean()),
    'Desv_Estandar': float(returns.std()),
    'Minimo': float(returns.min()),
    'Maximo': float(returns.max()),
    'Mediana': float(returns.median()),
    'Asimetria': float(returns.skew()),
    'Curtosis': float(returns.kurtosis()),
    'Q1': float(returns.quantile(0.25)),
    'Q3': float(returns.quantile(0.75))
}

print("\n" + "="*60)
print("ESTADÍSTICAS DESCRIPTIVAS (DATOS REALES)")
print("="*60)
for key, value in stats.items():
    print(f"{key:20s}: {value:12.4f}")

# ========================================
# 4. ANÁLISIS ADICIONAL
# ========================================
print("\n" + "="*60)
print("ANÁLISIS DE VOLATILIDAD")
print("="*60)

# Encontrar días con mayores caídas y subidas
top_caidas = returns.nsmallest(5)
top_subidas = returns.nlargest(5)

print("\n🔴 Mayores caídas diarias:")
for i, (fecha, valor) in enumerate(top_caidas.items(), 1):
    print(f"  {i}. {fecha.date()}: {valor:.2f}%")

print("\n🟢 Mayores subidas diarias:")
for i, (fecha, valor) in enumerate(top_subidas.items(), 1):
    print(f"  {i}. {fecha.date()}: {valor:.2f}%")

# Volatilidad rodante
volatilidad_30d = returns.rolling(window=30).std()
vol_actual = float(volatilidad_30d.iloc[-1])
vol_promedio = float(volatilidad_30d.mean())
vol_maxima = float(volatilidad_30d.max())

print(f"\nVolatilidad (30 días rodante):")
print(f"  Actual: {vol_actual:.4f}%")
print(f"  Promedio: {vol_promedio:.4f}%")
print(f"  Máxima: {vol_maxima:.4f}%")

# ========================================
# 5. GUARDAR DATOS EN CSV
# ========================================
print("\n" + "="*60)
print("GUARDANDO DATOS")
print("="*60)

# Guardar datos completos
btc.to_csv('bitcoin_datos_completos_2022_2025.csv')
print("✓ Guardado: bitcoin_datos_completos_2022_2025.csv")

# Guardar solo retornos
btc[['Close', 'Returns']].to_csv('bitcoin_retornos_2022_2025.csv')
print("✓ Guardado: bitcoin_retornos_2022_2025.csv")

# Crear resumen estadístico
resumen_df = pd.DataFrame([stats]).T
resumen_df.columns = ['Valor']
resumen_df.to_csv('bitcoin_estadisticas_resumen.csv')
print("✓ Guardado: bitcoin_estadisticas_resumen.csv")

# ========================================
# 6. RESUMEN LATEX
# ========================================
print("\n" + "="*60)
print("CÓDIGO LATEX PARA TU INFORME")
print("="*60)

latex_code = f"""
% DATOS REALES DESCARGADOS - Copia esto en tu documento LaTeX

\\subsection{{Datos utilizados}}

\\textbf{{Información del conjunto de datos}}:
\\begin{{itemize}}
    \\item \\textbf{{Fuente}}: Yahoo Finance (BTC-USD)
    \\item \\textbf{{Período}}: {btc.index[0].date()} a {btc.index[-1].date()}
    \\item \\textbf{{Observaciones}}: {len(btc)} días de trading
    \\item \\textbf{{Precio inicial}}: \\${precio_inicial:,.2f}
    \\item \\textbf{{Precio final}}: \\${precio_final:,.2f}
    \\item \\textbf{{Cambio total}}: {((precio_final/precio_inicial - 1) * 100):+.2f}\\%
\\end{{itemize}}

\\subsection{{Estadísticas descriptivas de retornos (\\%)}}

\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{lr}}
\\toprule
\\textbf{{Estadístico}} & \\textbf{{Valor}} \\\\
\\midrule
Media & {stats['Media']:.4f} \\\\
Desv. Estándar & {stats['Desv_Estandar']:.4f} \\\\
Mínimo & {stats['Minimo']:.4f} \\\\
Máximo & {stats['Maximo']:.4f} \\\\
Mediana & {stats['Mediana']:.4f} \\\\
Q1 (25\\%) & {stats['Q1']:.4f} \\\\
Q3 (75\\%) & {stats['Q3']:.4f} \\\\
Asimetría & {stats['Asimetria']:.4f} \\\\
Curtosis & {stats['Curtosis']:.4f} \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Estadísticas de retornos diarios Bitcoin (datos reales)}}
\\label{{tab:stats}}
\\end{{table}}

\\textbf{{Observaciones}}:
\\begin{{itemize}}
    \\item Alta volatilidad ({stats['Desv_Estandar']:.2f}\\% diaria)
    \\item Curtosis elevada ({stats['Curtosis']:.2f}) indica colas pesadas
    \\item Asimetría negativa ({stats['Asimetria']:.2f}) sugiere caídas más bruscas que subidas
    \\item Mayor caída: {stats['Minimo']:.2f}\\% en un día
    \\item Mayor subida: {stats['Maximo']:.2f}\\% en un día
\\end{{itemize}}

% Eventos extremos
\\textbf{{Mayores movimientos diarios}}:

Caídas más pronunciadas:
\\begin{{enumerate}}
"""

# Agregar top caídas
for i, (fecha, valor) in enumerate(top_caidas.items(), 1):
    latex_code += f"    \\item {fecha.date()}: {valor:.2f}\\%\n"

latex_code += """\\end{enumerate}

Subidas más pronunciadas:
\\begin{enumerate}
"""

# Agregar top subidas
for i, (fecha, valor) in enumerate(top_subidas.items(), 1):
    latex_code += f"    \\item {fecha.date()}: {valor:.2f}\\%\n"

latex_code += f"""\\end{{enumerate}}

\\textbf{{Análisis de volatilidad}}:
\\begin{{itemize}}
    \\item Volatilidad actual (30d): {vol_actual:.4f}\\%
    \\item Volatilidad promedio: {vol_promedio:.4f}\\%
    \\item Volatilidad máxima: {vol_maxima:.4f}\\%
    \\item Relación actual/promedio: {vol_actual/vol_promedio:.2f}x
\\end{{itemize}}
"""

print(latex_code)

# Guardar LaTeX
with open('resultados_latex.txt', 'w', encoding='utf-8') as f:
    f.write(latex_code)
print("\n✓ Guardado: resultados_latex.txt")

# ========================================
# 7. INFORMACIÓN PARA MODELO GARCH
# ========================================
print("\n" + "="*60)
print("SIGUIENTE PASO: MODELO GARCH")
print("="*60)

print(f"\n📊 Resumen de datos preparados:")
print(f"   • {len(btc)} observaciones listas")
print(f"   • Retornos en columna 'Returns'")
print(f"   • Volatilidad actual: {vol_actual:.4f}%")
print(f"   • Datos guardados en CSV")

print(f"\n🔬 Para estimar GARCH(1,1):")
print(f"   1. Instala: pip install arch")
print(f"   2. Los datos están listos en los CSV")
print(f"   3. Alta volatilidad confirma necesidad de GARCH")
print(f"   4. Curtosis alta ({stats['Curtosis']:.2f}) sugiere colas pesadas")

print("\n" + "="*60)
print("✅ ¡DESCARGA COMPLETADA EXITOSAMENTE!")
print("="*60)
print("\n📁 Archivos generados:")
print("   1. bitcoin_datos_completos_2022_2025.csv")
print("   2. bitcoin_retornos_2022_2025.csv")
print("   3. bitcoin_estadisticas_resumen.csv")
print("   4. resultados_latex.txt")
print("\n✨ Ahora tienes DATOS REALES para tu análisis GARCH.")
print("   Puedes copiar el contenido de 'resultados_latex.txt'")
print("   directamente en tu documento LaTeX.")
print("="*60)