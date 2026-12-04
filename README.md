# StreamFlix Recommender

Prototipo funcional de un sistema de recomendación personalizado para una plataforma de streaming con
15 millones de suscriptores. Analiza el historial de visualización, descubre patrones de consumo, entrena
seis modelos de IA y recomienda películas con un enfoque híbrido que combina usuarios similares,
características del catálogo, factores latentes, árboles de decisión y funciones recursivas.

El proyecto genera sus propios datos sintéticos reproducibles, ejecuta todo el pipeline con un comando y
produce un informe HTML autocontenido con las evidencias.

**Demo:** https://streamflix-recommender.vercel.app/ · **Código:** https://github.com/jinmyangel00-max/streamflix-recommender

## Resultados principales

Dataset de demostración: **5.000 usuarios, 1.200 películas y 297.999 interacciones** (semilla 42).

| Modelo | NDCG@10 | Recall@10 | Cobertura | ms/usuario |
|---|---:|---:|---:|---:|
| **Híbrido (contenido + colaborativo + árbol)** | **0,0303** | **0,0379** | 45,9% | 21,8 |
| Colaborativo (usuarios similares) | 0,0270 | 0,0336 | 61,6% | 8,6 |
| SVD (factores latentes) | 0,0243 | 0,0338 | 22,8% | 4,4 |
| Árbol de decisión (CART) | 0,0236 | 0,0356 | 44,8% | 7,7 |
| Actual (popularidad + género) | 0,0202 | 0,0276 | 18,4% | 2,0 |
| Contenido (TF-IDF + coseno) | 0,0170 | 0,0248 | 67,8% | 1,9 |

- **+50,1% en NDCG@10** frente al sistema actual (bootstrap pareado: Δ = 0,0101; IC 95% [0,0014; 0,0190]; p = 0,023).
- **Satisfacción simulada: 2,85 → 3,54 / 5 (+24,3%)**; **tiempo de visualización: 452 → 676 minutos por sesión (+49,6%)**.
- **Validación cruzada del árbol (5-fold):** accuracy 0,705 ± 0,003; F1 0,514 ± 0,016; ROC-AUC 0,726 ± 0,003.
- **SVD (5-fold):** RMSE 0,723 ± 0,001; MAE 0,589 ± 0,001.
- **Recuperación de segmentos latentes:** ARI 0,53 con 12 clusters (KMeans sobre afinidad observada).

> El A/B es una simulación contrafactual declarada sobre datos ficticios; no sustituye una prueba real.
> Las cifras de costos son estimaciones paramétricas.

## Demo web interactiva

La carpeta `site/` contiene una aplicación estática que reutiliza el catálogo y el motor entrenados:

- Califica películas con estrellas y observa cómo cambian las filas, el porcentaje de afinidad y las explicaciones.
- Cambia entre tu perfil local, el modo incógnito (sin persistencia) y 13 perfiles del dataset.
- Explora el catálogo, busca por título, género o director, guarda una lista y abre el árbol recursivo de cada recomendación.
- Todo el cálculo ocurre en el navegador; las valoraciones se guardan en `localStorage`.

> **Corte de prueba actual:** la app publicada usa un subconjunto reproducible de **100 películas**, cada una
> con su foto principal en `site/assets/posters/`. Los informes y las métricas siguen describiendo el
> experimento completo de 1.200 películas.

Para reconstruir ese corte y descargar una portada por película:

```powershell
python scripts/make_demo_slice.py --movies 100
```

El script parte de `artifacts/site_data_full/` (copia del catálogo completo), elige películas que cubren a
los 13 perfiles, recalcula el onboarding y las valoraciones, y guarda las fotos desde Picsum (Unsplash) en
`site/assets/posters/`. Si no hay red, genera un degradado de respaldo para que ninguna tarjeta quede vacía.

Para regenerar los JSON que consume la app desde el bundle entrenado:

```powershell
python -m streamflix all            # entrena y genera artifacts/streamflix_bundle.joblib
python scripts/export_web_data.py   # escribe site/data/catalog.json y site/data/engine.json
```

Para verla en local:

```powershell
python -m http.server 8765 --directory site
# http://localhost:8765/
```

`site/propuesta.html` y `site/informe.html` documentan los 11 puntos y las evidencias.

### Despliegue

El repositorio incluye `vercel.json` con `outputDirectory: site`. Para publicar:

```powershell
npx vercel --prod
```

Demo: **https://streamflix-recommender.vercel.app/**

El proyecto está conectado al repositorio de GitHub, por lo que cada `push` a `main` vuelve a desplegar la app.

## Inicio rápido

Requiere Python 3.10+ (probado con 3.11).

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# Pipeline completo: datos, EDA, modelos, validación, A/B e informe
python -m streamflix all

# Recomendaciones explicadas para un usuario
python -m streamflix recommend --user 42 --k 10
```

El informe queda en `reports/informe.html` y las métricas en `reports/metrics.json`.

Para una corrida rápida sin validación cruzada:

```powershell
python -m streamflix all --no-cv
```

Para una demo con menos datos:

```powershell
python -m streamflix all --config configs/smoke.yaml --no-cv
```

## Comandos

| Comando | Qué hace |
|---|---|
| `python -m streamflix all` | Genera datos, entrena, evalúa, simula y crea el informe |
| `python -m streamflix generate` | Genera y guarda el dataset sintético |
| `python -m streamflix eda` | Análisis exploratorio y figuras |
| `python -m streamflix evaluate` | Entrena y compara los modelos |
| `python -m streamflix simulate` | Simulación A/B de satisfacción y tiempo |
| `python -m streamflix recommend --user 42` | Recomendaciones con explicación recursiva |
| `python -m pytest` | Pruebas unitarias |

También puede ejecutarse `python scripts/run_all.py`.

## Estructura

```
streamflix/
├── data/            # generador sintético, loader de MovieLens, esquema, splits
├── features/        # TF-IDF del catálogo, perfiles de usuario, features por par
├── eda/             # patrones, correlaciones, segmentos
├── models/          # baseline, contenido, KNN, SVD, árbol CART, híbrido
├── ranking/         # árbol de recomendación y funciones recursivas
├── evaluation/      # métricas, validación cruzada, bootstrap y Wilcoxon
├── simulation/      # A/B contrafactual y encuestas simuladas
├── reporting/       # figuras e informe HTML autocontenido
├── pipeline.py      # orquestador reproducible
└── cli.py           # interfaz de línea de comandos
configs/             # configuración por YAML (default y smoke)
docs/                # propuesta, arquitectura, costos, encuestas y datos
reports/             # salidas generadas (informe, métricas, figuras, CSV)
tests/               # pytest
```

## Datos

- **Sintéticos por defecto:** 5.000 usuarios, 1.200 películas, ~298.000 interacciones con fecha, rating,
  finalización y minutos vistos. Los gustos latentes (afinidad por género, sensibilidad a la calidad y sesgo
  popular) se guardan aparte y **nunca se usan para entrenar**: validan el EDA y alimentan la simulación.
- **MovieLens opcional:** descarga `ml-latest-small` en `data/external/ml-latest-small/` y ejecuta
  `python -m streamflix all --dataset movielens`. El esquema se adapta automáticamente.
- **Privacidad:** no se usan datos personales reales; todo es ficticio y reproducible con semilla fija.

## Cómo se cubre la propuesta

| Requisito | Implementación | Evidencia |
|---|---|---|
| Tipos de datos | `docs/DATOS.md`, `streamflix/data/schema.py` | Diccionario y validaciones |
| Patrones y correlaciones | `streamflix/eda/analysis.py` | 7 figuras + hallazgos en el informe |
| Preferencias con IA | Perfiles, KMeans, TF-IDF | ARI 0,53; segmentos recuperados |
| Usuarios similares | KNN usuario-usuario | NDCG@10 0,0270 |
| Características de películas | TF-IDF + género/década/idioma | Modelo de contenido y ablación |
| Árboles de decisión | CART + importancia de variables | Accuracy 0,705; F1 0,514 |
| Recursividad | `streamflix/ranking/recursive.py` | Tests + explicación en la demo |
| Cross-validation | KFold sobre interacciones | 5 folds, media ± desviación |
| Modelos y rendimiento | 6 modelos comparados | Tabla anterior y `reports/` |
| Comparación con el actual | Simulación A/B pareada | +24,3% satisfacción, +49,6% minutos |
| Casos de éxito | Netflix, YouTube, Amazon, Spotify, Disney+ | `docs/PROPUESTA.md` con fuentes |
| Infraestructura y costos | Arquitectura y estimaciones | `docs/ARQUITECTURA.md`, `docs/INFRAESTRUCTURA_COSTOS.md` |

## Pruebas

```powershell
python -m pytest -q
```

Cubren funciones recursivas (poda, top-k, explicación), métricas de ranking, particiones temporales sin
fuga de datos y el generador/feature store.

## Limitaciones

- Los datos son ficticios: sirven para demostrar metodología, no para extrapolar métricas exactas.
- El A/B es una simulación con supuestos explícitos; un despliegue real requiere experimentación en línea.
- Los costos son órdenes de magnitud, no cotizaciones.
- El prototipo prioriza claridad y reproducibilidad sobre optimización de latencia a gran escala.

## Documentación

- [Propuesta completa](docs/PROPUESTA.md) — los 11 puntos y sus evidencias.
- [Datos](docs/DATOS.md) — diccionario, generación y validación.
- [Arquitectura](docs/ARQUITECTURA.md) — diseño para 15M de suscriptores.
- [Infraestructura y costos](docs/INFRAESTRUCTURA_COSTOS.md) — supuestos y estimaciones.
- [Encuestas](docs/ENCUESTAS.md) — instrumentos de satisfacción y plan de medición.
- [Informe generado](reports/informe.html) — resultados de la última corrida.
