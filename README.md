# InstacartXAI

## Interpretabilidad y XAI

**Diplomado en Inteligencia Artificial Aplicada a Entornos Industriales y Logísticos — INACAP**

Módulo 2 | Unidad 3 | Evaluación formativa

## Objetivo

Analizar la interpretabilidad, sensibilidad y calibración de un modelo LightGBM optimizado para predecir la recompra de productos utilizando el dataset Instacart Market Basket Analysis.

El modelo se recuperó del desarrollo realizado en la Unidad 2, sin modificar el repositorio original ni efectuar nuevos entrenamientos.

## Metodología

1. Importancia global de variables mediante Gain.
2. Explicaciones locales mediante SHAP y gráficos Waterfall.
3. Análisis de sensibilidad mediante PDP e ICE.
4. Evaluación de calibración sobre el conjunto de prueba completo.

## Resultados principales

| Indicador | Resultado |
|---|---:|
| Registros de prueba | 1.876.848 |
| Predictores | 11 |
| Importancia de frecuencia de compra | 88,52 % |
| Importancia acumulada Top 3 | 96,14 % |
| Probabilidad media predicha | 39,57 % |
| Tasa real de recompra | 10,04 % |
| Brier score | 0,180841 |
| Intervalos con sobreestimación | 10/10 |
| Observaciones utilizadas en PDP | 1.000 |
| Curvas ICE | 50 |

## Limitaciones

El modelo sobreestima sistemáticamente las probabilidades de recompra en los intervalos evaluados. La importancia de variables y las explicaciones SHAP representan relaciones predictivas, no causales.

## Reproducción

Instalar las dependencias:

```
python -m pip install -r requirements.txt
```

Ejecutar el análisis:

```
python analisis_xai.py
```

La ejecución requiere disponer de los siguientes archivos en la carpeta principal:

- instacart.db
- modelo_lightgbm_optimizado.joblib

Estos recursos se mantienen localmente y están excluidos del repositorio Git.

Los resultados y visualizaciones se almacenan en la carpeta `U3_XAI/`.

## Proyecto de origen

https://github.com/NewtonCDT/InstacartPredictiveModeling
