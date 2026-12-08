
import sqlite3
import time
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.inspection import PartialDependenceDisplay
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss


inicio = time.perf_counter()

salida = Path("U3_XAI")
salida.mkdir(exist_ok=True)

print("=" * 70)
print("INSTACART | INTERPRETABILIDAD Y XAI")
print("=" * 70)

# =====================================================
# 1. RECUPERACION DEL MODELO Y DATOS
# =====================================================

modelo = joblib.load("modelo_lightgbm_optimizado.joblib")

with sqlite3.connect("instacart.db") as conexion:
    datos = pd.read_sql_query(
        "SELECT * FROM transformado_test",
        conexion
    )

variables = modelo.booster_.feature_name()

X = datos[variables].astype(np.float32)
y = datos["recompra"].astype(np.int8)

identificadores = datos[["user_id", "product_id"]].copy()

del datos

assert len(variables) == 11
assert len(X) == len(y)
assert not X.isna().any().any()

print("\n01 - DATOS Y MODELO")
print("Modelo: LightGBM optimizado")
print(f"Registros de prueba: {len(X):,}")
print(f"Predictores: {len(variables)}")
print(f"Tasa de recompra: {y.mean():.4%}")

# =====================================================
# 2. IMPORTANCIA GLOBAL
# =====================================================

for archivo in [
    "importancia_variables.csv",
    "importancia_variables.png"
]:
    shutil.copy2(archivo, salida / archivo)

importancia = pd.read_csv("importancia_variables.csv")

print("\n02 - IMPORTANCIA GLOBAL")
print(importancia[
    ["Variable", "Importancia_pct"]
].round(4).to_string(index=False))

# =====================================================
# 3. PROBABILIDADES PREDICHAS
# =====================================================

print("\n03 - CALCULO DE PROBABILIDADES")

probabilidades = modelo.predict_proba(X)[:, 1]

assert np.isfinite(probabilidades).all()
assert np.all((probabilidades >= 0) & (probabilidades <= 1))

print(f"Probabilidad minima: {probabilidades.min():.6f}")
print(f"Probabilidad media: {probabilidades.mean():.6f}")
print(f"Probabilidad maxima: {probabilidades.max():.6f}")

# =====================================================
# 4. SHAP LOCAL
# =====================================================

print("\n04 - EXPLICACIONES SHAP LOCALES")

# Seleccion de casos cercanos a los percentiles 10 y 90.
# Evita depender exclusivamente de valores extremos.

casos = {
    "riesgo_bajo": int(np.argmin(
        np.abs(probabilidades - np.quantile(probabilidades, 0.10))
    )),
    "riesgo_alto": int(np.argmin(
        np.abs(probabilidades - np.quantile(probabilidades, 0.90))
    ))
}

resultados_casos = []
resultados_shap = []

for nombre, indice in casos.items():

    observacion = X.iloc[[indice]]

    # LightGBM permite obtener contribuciones SHAP
    # directamente mediante pred_contrib.

    contribuciones = modelo.booster_.predict(
        observacion,
        pred_contrib=True
    )

    valores_shap = np.asarray(contribuciones)[0, :-1]
    valor_base = float(np.asarray(contribuciones)[0, -1])

    salida_raw = float(
        modelo.booster_.predict(
            observacion,
            raw_score=True
        )[0]
    )

    reconstruccion = valor_base + valores_shap.sum()

    assert np.isclose(
        reconstruccion,
        salida_raw,
        atol=1e-5
    )

    explicacion = shap.Explanation(
        values=valores_shap,
        base_values=valor_base,
        data=observacion.iloc[0].to_numpy(),
        feature_names=[
            v.replace("numericas__", "")
             .replace("categoricas__", "")
            for v in variables
        ]
    )

    shap.plots.waterfall(
        explicacion,
        max_display=11,
        show=False
    )

    plt.title(f"SHAP local - {nombre.replace('_', ' ')}")
    plt.tight_layout()

    plt.savefig(
        salida / f"shap_{nombre}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    tabla_shap = pd.DataFrame({
        "Caso": nombre,
        "Variable": variables,
        "Valor_transformado": observacion.iloc[0].to_numpy(),
        "SHAP": valores_shap
    })

    tabla_shap["SHAP_absoluto"] = tabla_shap["SHAP"].abs()

    tabla_shap = tabla_shap.sort_values(
        "SHAP_absoluto",
        ascending=False
    )

    resultados_shap.append(tabla_shap)

    resultados_casos.append({
        "Caso": nombre,
        "user_id": identificadores.iloc[indice]["user_id"],
        "product_id": identificadores.iloc[indice]["product_id"],
        "Clase_real": int(y.iloc[indice]),
        "Clase_predicha": int(probabilidades[indice] >= 0.5),
        "Probabilidad": probabilidades[indice],
        "Valor_base_SHAP": valor_base,
        "Suma_SHAP": valores_shap.sum(),
        "Salida_raw": salida_raw,
        "Error_reconstruccion": abs(reconstruccion - salida_raw)
    })

    print(f"\nCaso: {nombre}")
    print(f"Probabilidad: {probabilidades[indice]:.6f}")
    print(f"Clase real: {y.iloc[indice]}")
    print(tabla_shap.head(5).round(5).to_string(index=False))

pd.DataFrame(resultados_casos).to_csv(
    salida / "casos_shap.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.concat(resultados_shap).to_csv(
    salida / "contribuciones_shap.csv",
    index=False,
    encoding="utf-8-sig"
)

# =====================================================
# 5. ANALISIS PDP E ICE
# =====================================================

print("\n05 - ANALISIS PDP E ICE")

variable = "numericas__frecuencia_compra_producto"

muestra = X.sample(
    n=min(1000, len(X)),
    random_state=42
).astype(np.float64)

fig, ax = plt.subplots(figsize=(10, 6))

PartialDependenceDisplay.from_estimator(
    modelo,
    muestra,
    features=[variable],
    kind="both",
    method="brute",
    response_method="predict_proba",
    grid_resolution=30,
    subsample=50,
    random_state=42,
    n_jobs=1,
    ice_lines_kw={
        "alpha": 0.15,
        "color": "#7396B5"
    },
    pd_line_kw={
        "color": "#173B5E",
        "linewidth": 3
    },
    ax=ax
)

fig.axes[0].set_xlabel(
    "Frecuencia de compra del producto (transformada)"
)

fig.axes[0].set_ylabel(
    "Probabilidad predicha de recompra"
)

fig.suptitle("Sensibilidad del modelo - PDP e ICE")

fig.tight_layout()

fig.savefig(
    salida / "pdp_ice_frecuencia.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Variable analizada: {variable}")
print(f"Muestra PDP: {len(muestra)} observaciones")
print("Curvas ICE: 50")
print("Grafico PDP e ICE generado")

# =====================================================
# 6. EVALUACION DE CALIBRACION
# =====================================================

print("\n06 - EVALUACION DE CALIBRACION")

frecuencia_real, probabilidad_media = calibration_curve(
    y,
    probabilidades,
    n_bins=10,
    strategy="uniform"
)

brier = brier_score_loss(y, probabilidades)

tabla_calibracion = pd.DataFrame({
    "Probabilidad_media": probabilidad_media,
    "Frecuencia_observada": frecuencia_real
})

tabla_calibracion["Diferencia"] = (
    tabla_calibracion["Probabilidad_media"]
    - tabla_calibracion["Frecuencia_observada"]
)

tabla_calibracion.to_csv(
    salida / "resultados_calibracion.csv",
    index=False,
    encoding="utf-8-sig"
)

fig, ax = plt.subplots(figsize=(8, 7))

ax.plot(
    [0, 1],
    [0, 1],
    "--",
    color="gray",
    label="Calibracion ideal"
)

ax.plot(
    probabilidad_media,
    frecuencia_real,
    marker="o",
    linewidth=2,
    color="#365D82",
    label="LightGBM optimizado"
)

ax.set_xlabel("Probabilidad predicha")
ax.set_ylabel("Frecuencia observada")

ax.set_title(
    f"Curva de calibracion - Test\nBrier score: {brier:.4f}"
)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

fig.savefig(
    salida / "curva_calibracion.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(tabla_calibracion.round(6).to_string(index=False))
print(f"\nBrier score: {brier:.6f}")

# =====================================================
# 7. RESUMEN Y RESPALDO
# =====================================================

pd.DataFrame([{
    "Modelo": "LightGBM optimizado",
    "Registros_test": len(X),
    "Predictores": len(variables),
    "Tasa_recompra": float(y.mean()),
    "Probabilidad_media": float(probabilidades.mean()),
    "Brier_score": brier,
    "Muestra_PDP": len(muestra),
    "Curvas_ICE": 50,
    "Semilla": 42
}]).to_csv(
    salida / "resumen_xai.csv",
    index=False,
    encoding="utf-8-sig"
)

shutil.copy2("analisis_xai.py", salida / "analisis_xai.py")

print("\n07 - ARCHIVOS GENERADOS")

for archivo in sorted(salida.iterdir()):
    print(archivo.name)

print(f"\nTiempo total: {time.perf_counter() - inicio:.2f} segundos")
print("ANALISIS XAI COMPLETADO")

