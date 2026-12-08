import joblib
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 75)
print("INSTACART | IMPORTANCIA DE VARIABLES")
print("=" * 75)

# 1. Recuperacion del modelo optimizado
modelo = joblib.load(
    "modelo_lightgbm_optimizado.joblib"
)

booster = modelo.booster_

# 2. Extraccion de importancia
variables = booster.feature_name()

ganancia = booster.feature_importance(
    importance_type="gain"
)

divisiones = booster.feature_importance(
    importance_type="split"
)

# 3. Construccion de tabla
resultados = pd.DataFrame({
    "Variable": variables,
    "Gain": ganancia,
    "Split": divisiones
})

resultados["Importancia_pct"] = (
    resultados["Gain"]
    / resultados["Gain"].sum() * 100
)

resultados = resultados.sort_values(
    "Importancia_pct",
    ascending=False
).reset_index(drop=True)

resultados["Importancia_acumulada_pct"] = (
    resultados["Importancia_pct"].cumsum()
)

resultados.insert(
    0, "Posicion", range(1, len(resultados) + 1)
)

# 4. Presentacion de resultados
print("\n01 - IMPORTANCIA DE VARIABLES")

print(
    resultados.round(4).to_string(index=False)
)

print("\n02 - TRES PRINCIPALES PREDICTORES")

for _, fila in resultados.head(3).iterrows():
    print(
        f"{fila['Posicion']}. {fila['Variable']}: "
        f"{fila['Importancia_pct']:.2f}%"
    )

importancia_top3 = (
    resultados.head(3)["Importancia_pct"].sum()
)

print(
    f"\nImportancia acumulada Top 3: "
    f"{importancia_top3:.2f}%"
)

# 5. Validaciones
assert len(resultados) == 11

assert abs(
    resultados["Importancia_pct"].sum() - 100
) < 0.000001

print("\n03 - VALIDACIONES")
print(f"Predictores evaluados: {len(resultados)}")
print("Importancia relativa total: 100%")
print("Modelo utilizado: LightGBM optimizado")

# 6. Exportacion de resultados
resultados.to_csv(
    "importancia_variables.csv",
    index=False,
    encoding="utf-8-sig"
)

# 7. Preparacion del grafico
grafico = resultados.sort_values(
    "Importancia_pct"
).copy()

grafico["Etiqueta"] = (
    grafico["Variable"]
    .str.replace("numericas__", "", regex=False)
    .str.replace("categoricas__", "", regex=False)
    .str.replace("_", " ", regex=False)
)

fig, ax = plt.subplots(figsize=(12, 7))

barras = ax.barh(
    grafico["Etiqueta"],
    grafico["Importancia_pct"],
    color="#365D82"
)

ax.set_title(
    "Importancia de variables - LightGBM optimizado"
)

ax.set_xlabel("Importancia relativa (%)")
ax.set_ylabel("")

ax.set_xlim(
    0, grafico["Importancia_pct"].max() * 1.20
)

ax.bar_label(
    barras,
    fmt="%.2f%%",
    padding=5
)

ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)

plt.tight_layout()

fig.savefig(
    "importancia_variables.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\n04 - ARCHIVOS GENERADOS")
print("importancia_variables.csv")
print("importancia_variables.png")

print("\nANALISIS DE IMPORTANCIA COMPLETADO")
