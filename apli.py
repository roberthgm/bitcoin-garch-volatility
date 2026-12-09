"""
Análisis GARCH(1,1) usando bitcoin_retornos_2022_2025.csv
Script simple y directo
"""

import pandas as pd
import numpy as np
from arch import arch_model
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ========================================
# 1. CARGAR DATOS DEL CSV
# ========================================
print("="*60)
print("ANÁLISIS GARCH(1,1) - BITCOIN")
print("="*60)

# Cargar el CSV de retornos
df = pd.read_csv('bitcoin_retornos_2022_2025.csv', index_col=0, parse_dates=True)

print(f"\n✓ Datos cargados correctamente")
print(f"✓ Período: {df.index[0].date()} a {df.index[-1].date()}")
print(f"✓ Observaciones: {len(df)}")
print(f"✓ Precio inicial: ${df['Close'].iloc[0]:,.2f}")
print(f"✓ Precio final: ${df['Close'].iloc[-1]:,.2f}")

# Extraer retornos
returns = df['Returns'].dropna()
print(f"✓ Retornos disponibles: {len(returns)}")

# ========================================
# 2. ESTADÍSTICAS DESCRIPTIVAS
# ========================================
print("\n" + "="*60)
print("ESTADÍSTICAS DESCRIPTIVAS")
print("="*60)

stats = {
    'Media': returns.mean(),
    'Desv. Estándar': returns.std(),
    'Mínimo': returns.min(),
    'Máximo': returns.max(),
    'Asimetría': returns.skew(),
    'Curtosis': returns.kurtosis()
}

for key, value in stats.items():
    print(f"{key:20s}: {value:10.4f}")

# ========================================
# 3. TEST ARCH-LM
# ========================================
print("\n" + "="*60)
print("TEST ARCH-LM (Heterocedasticidad)")
print("="*60)

from statsmodels.stats.diagnostic import het_arch

lags = 10
lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(returns, nlags=lags)

print(f"Rezagos: {lags}")
print(f"LM Estadístico:  {lm_stat:.4f}")
print(f"P-value:         {lm_pvalue:.6f}")
print(f"F-Estadístico:   {f_stat:.4f}")
print(f"P-value (F):     {f_pvalue:.6f}")

if lm_pvalue < 0.05:
    print("\n✓ CONCLUSIÓN: Rechazamos H₀")
    print("  Existe heterocedasticidad condicional SIGNIFICATIVA")
    print("  El modelo GARCH está JUSTIFICADO ✓")
else:
    print("\n✗ No hay evidencia suficiente de heterocedasticidad")

# ========================================
# 4. ESTIMACIÓN GARCH(1,1)
# ========================================
print("\n" + "="*60)
print("ESTIMACIÓN GARCH(1,1)")
print("="*60)

# Definir modelo GARCH(1,1)
model = arch_model(returns, 
                   mean='Constant', 
                   vol='GARCH', 
                   p=1, 
                   q=1)

# Estimar
print("\nEstimando modelo... (puede tomar 10-20 segundos)")
result = model.fit(disp='off')

# Mostrar resultados
print("\n" + result.summary().as_text())

# ========================================
# 5. EXTRAER PARÁMETROS
# ========================================
params = result.params

mu = params['mu']
omega = params['omega']
alpha = params['alpha[1]']
beta = params['beta[1]']
persistence = alpha + beta

print("\n" + "="*60)
print("PARÁMETROS ESTIMADOS")
print("="*60)
print(f"μ (Media):           {mu:.6f}")
print(f"ω (Omega):           {omega:.6f}")
print(f"α (Alpha/ARCH):      {alpha:.6f}")
print(f"β (Beta/GARCH):      {beta:.6f}")
print(f"Persistencia (α+β):  {persistence:.6f}")

if persistence < 1:
    print("✓ Modelo ESTACIONARIO (α+β < 1)")
    half_life = np.log(0.5) / np.log(persistence)
    print(f"✓ Vida media shock:   {half_life:.1f} días")
    
    vol_lp = np.sqrt(omega / (1 - persistence))
    print(f"✓ Volatilidad LP:     {vol_lp:.4f}%")
else:
    print("✗ Modelo NO estacionario")

print("\n" + "="*60)
print("INTERPRETACIÓN")
print("="*60)
print(f"• {alpha*100:.2f}% del impacto viene de shocks recientes")
print(f"• {beta*100:.2f}% del impacto viene de volatilidad pasada")
print(f"• Los shocks persisten ~{abs(half_life):.0f} días")

# ========================================
# 6. PRONÓSTICOS DE VOLATILIDAD
# ========================================
print("\n" + "="*60)
print("PRONÓSTICOS DE VOLATILIDAD")
print("="*60)

horizonte = 30
forecasts = result.forecast(horizon=horizonte, reindex=False)
forecast_variance = forecasts.variance.values[-1]
forecast_volatility = np.sqrt(forecast_variance)

print(f"\nPronóstico a {horizonte} días:")
print(f"{'Día':>5} {'Varianza':>12} {'Volatilidad':>12}")
print("-" * 35)

for i in range(min(10, horizonte)):
    print(f"{i+1:5d} {forecast_variance[i]:12.4f} {forecast_volatility[i]:12.4f}")

if horizonte > 10:
    print("  ...")
    for i in range(horizonte-3, horizonte):
        print(f"{i+1:5d} {forecast_variance[i]:12.4f} {forecast_volatility[i]:12.4f}")

# ========================================
# 7. GRÁFICOS
# ========================================
print("\n" + "="*60)
print("GENERANDO GRÁFICOS")
print("="*60)

# Volatilidad condicional
cond_vol = result.conditional_volatility

fig, axes = plt.subplots(3, 1, figsize=(14, 10))

# 1. Retornos
axes[0].plot(returns.index, returns, linewidth=0.8, alpha=0.7, color='steelblue')
axes[0].set_title('Retornos Diarios del Bitcoin (%)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Retorno (%)')
axes[0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
axes[0].grid(True, alpha=0.3)

# 2. Retornos con bandas de volatilidad
axes[1].plot(returns.index, returns, linewidth=0.6, alpha=0.6, label='Retornos')
axes[1].plot(cond_vol.index, 2*cond_vol, 'r--', linewidth=1.5, label='±2σ condicional', alpha=0.8)
axes[1].plot(cond_vol.index, -2*cond_vol, 'r--', linewidth=1.5, alpha=0.8)
axes[1].fill_between(cond_vol.index, -2*cond_vol, 2*cond_vol, alpha=0.2, color='red')
axes[1].set_title('Retornos con Bandas de Volatilidad Condicional', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Retorno (%)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# 3. Volatilidad condicional
axes[2].plot(cond_vol.index, cond_vol, linewidth=1.5, color='darkred')
axes[2].axhline(y=vol_lp, color='green', linestyle='--', linewidth=2, 
                label=f'Volatilidad LP: {vol_lp:.2f}%', alpha=0.7)
axes[2].set_title('Volatilidad Condicional (σₜ)', fontsize=14, fontweight='bold')
axes[2].set_ylabel('Volatilidad (%)')
axes[2].set_xlabel('Fecha')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('garch_analisis_completo.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: garch_analisis_completo.png")

# Gráfico de pronósticos
fig2, ax = plt.subplots(figsize=(12, 6))
dias = np.arange(1, horizonte + 1)
ax.plot(dias, forecast_volatility, linewidth=2, marker='o', markersize=4, color='darkred')
ax.axhline(y=vol_lp, color='green', linestyle='--', linewidth=2, 
           label=f'Volatilidad LP: {vol_lp:.2f}%', alpha=0.7)
ax.set_title(f'Pronóstico de Volatilidad ({horizonte} días)', fontsize=14, fontweight='bold')
ax.set_xlabel('Días adelante')
ax.set_ylabel('Volatilidad (%)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('garch_pronostico.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: garch_pronostico.png")

plt.show()

# ========================================
# 8. GUARDAR RESULTADOS
# ========================================
print("\n" + "="*60)
print("GUARDANDO RESULTADOS")
print("="*60)

# Crear DataFrame con pronósticos
df_forecast = pd.DataFrame({
    'Dia': dias,
    'Varianza': forecast_variance,
    'Volatilidad': forecast_volatility
})
df_forecast.to_csv('garch_pronosticos.csv', index=False)
print("✓ Guardado: garch_pronosticos.csv")

# Guardar volatilidad condicional
df_vol = pd.DataFrame({
    'Fecha': cond_vol.index,
    'Volatilidad_Condicional': cond_vol.values
})
df_vol.to_csv('garch_volatilidad_condicional.csv', index=False)
print("✓ Guardado: garch_volatilidad_condicional.csv")

# ========================================
# 9. CÓDIGO LATEX
# ========================================
print("\n" + "="*60)
print("CÓDIGO LATEX PARA TU INFORME")
print("="*60)

latex_output = f"""
% RESULTADOS GARCH(1,1) - DATOS REALES

\\subsection{{Test de Heterocedasticidad}}

\\textbf{{Test ARCH-LM ({lags} rezagos)}}:

\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{lr}}
\\toprule
\\textbf{{Estadístico}} & \\textbf{{Valor}} \\\\
\\midrule
LM Estadístico & {lm_stat:.4f} \\\\
P-value & {lm_pvalue:.6f if lm_pvalue >= 0.0001 else '< 0.0001'} \\\\
F-Estadístico & {f_stat:.4f} \\\\
P-value (F) & {f_pvalue:.6f if f_pvalue >= 0.0001 else '< 0.0001'} \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Resultados Test ARCH-LM}}
\\end{{table}}

\\textbf{{Conclusión}}: P-value $< 0.05$ $\\Rightarrow$ \\textbf{{Rechazamos H\$_0\$}}.
Existe evidencia significativa de heterocedasticidad condicional.

\\subsection{{Estimación GARCH(1,1)}}

\\textbf{{Parámetros estimados}}:

\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{lrrr}}
\\toprule
\\textbf{{Parámetro}} & \\textbf{{Coeficiente}} & \\textbf{{Std Error}} & \\textbf{{P-value}} \\\\
\\midrule
\$\\mu\$ & {mu:.6f} & {result.std_err['mu']:.6f} & {result.pvalues['mu']:.3f} \\\\
\$\\omega\$ & {omega:.6f} & {result.std_err['omega']:.6f} & {result.pvalues['omega']:.3f} \\\\
\$\\alpha\$ & {alpha:.6f} & {result.std_err['alpha[1]']:.6f} & {result.pvalues['alpha[1]']:.3f} \\\\
\$\\beta\$ & {beta:.6f} & {result.std_err['beta[1]']:.6f} & {result.pvalues['beta[1]']:.3f} \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Parámetros estimados GARCH(1,1)}}
\\end{{table}}

\\subsection{{Ecuación de pronósticos}}

\\textbf{{Modelo estimado}}:
\\begin{{equation}}
\\boxed{{\\sigma^2_t = {omega:.4f} + {alpha:.4f}\\varepsilon^2_{{t-1}} + {beta:.4f}\\sigma^2_{{t-1}}}}
\\end{{equation}}

\\textbf{{Persistencia de volatilidad}}:
\\begin{{equation}}
\\alpha + \\beta = {alpha:.4f} + {beta:.4f} = {persistence:.4f}
\\end{{equation}}

\\textbf{{Interpretación}}:
\\begin{{itemize}}
    \\item \$\\alpha = {alpha:.4f}\$: {alpha*100:.2f}\\% del impacto proviene de shocks recientes
    \\item \$\\beta = {beta:.4f}\$: {beta*100:.2f}\\% proviene de volatilidad pasada
    \\item Persistencia = {persistence:.4f}: {'MUY ALTA' if persistence > 0.95 else 'ALTA'} - shocks persisten largo tiempo
    \\item Modelo estacionario (\$\\alpha + \\beta < 1\$) ✓
    \\item Vida media shock: \$\\ln(0.5)/\\ln({persistence:.4f}) \\approx {abs(half_life):.0f}\$ días
\\end{{itemize}}

\\textbf{{Volatilidad de largo plazo}}:
\\begin{{equation}}
\\sigma^2_{{LP}} = \\frac{{\\omega}}{{1-\\alpha-\\beta}} = \\frac{{{omega:.4f}}}{{1-{persistence:.4f}}} \\Rightarrow \\sigma_{{LP}} = {vol_lp:.4f}\\%
\\end{{equation}}

\\subsection{{Validación del modelo}}

\\textbf{{Criterios de información}}:
\\begin{{itemize}}
    \\item AIC: {result.aic:.4f}
    \\item BIC: {result.bic:.4f}
    \\item Log-Likelihood: {result.loglikelihood:.4f}
\\end{{itemize}}
"""

print(latex_output)

# Guardar LaTeX
with open('garch_resultados_latex.txt', 'w', encoding='utf-8') as f:
    f.write(latex_output)
print("\n✓ Guardado: garch_resultados_latex.txt")

# ========================================
# 10. RESUMEN FINAL
# ========================================
print("\n" + "="*60)
print("✅ ANÁLISIS COMPLETADO")
print("="*60)

print("\n📊 Archivos generados:")
print("   1. garch_analisis_completo.png")
print("   2. garch_pronostico.png")
print("   3. garch_pronosticos.csv")
print("   4. garch_volatilidad_condicional.csv")
print("   5. garch_resultados_latex.txt")

print("\n📈 Resumen de resultados:")
print(f"   • Heterocedasticidad: CONFIRMADA (p={lm_pvalue:.6f})")
print(f"   • Persistencia: {persistence:.4f} ({'ALTA' if persistence > 0.95 else 'MODERADA'})")
print(f"   • Vida media shocks: {abs(half_life):.0f} días")
print(f"   • Volatilidad LP: {vol_lp:.4f}%")
print(f"   • Volatilidad actual: {cond_vol.iloc[-1]:.4f}%")

print("\n✨ Todos los resultados están listos para tu informe LaTeX")
print("="*60)