# Propuesta de solución: sistema de recomendación personalizado para StreamFlix

## 1. Problema y objetivos

StreamFlix supera los 15 millones de suscriptores. Su sistema actual ordena el catálogo por popularidad y
géneros generales: todos los usuarios con gustos parecidos ven prácticamente lo mismo, el catálogo largo queda
desaprovechado y la plataforma no aprende del comportamiento individual.

**Objetivo general:** diseñar e implementar un sistema que analice el historial de visualización, las
preferencias y el comportamiento previo para recomendar películas relevantes y explicables.

**Objetivos específicos:**

1. Describir y generar los datos necesarios.
2. Identificar patrones y correlaciones de consumo.
3. Analizar preferencias con técnicas de IA.
4. Recomendar a partir de usuarios similares.
5. Incorporar características de las películas.
6. Usar árboles de decisión para decidir qué recomendar.
7. Aplicar recursividad sobre la estructura de recomendaciones.
8. Validar los modelos con cross-validation.
9. Comparar el rendimiento y el impacto de negocio frente al sistema actual.
10. Documentar casos de éxito, infraestructura y costos.

## 2. Solución propuesta

Un recomendador **híbrido** en tres capas:

1. **Generación de candidatos:** contenido (TF-IDF de género, década e idioma), colaborativo (usuarios
   similares) y SVD (factores latentes), normalizados y combinados.
2. **Re-ranking:** un árbol de decisión CART puntúa cada par usuario-película con 10 características y decide
   si la probabilidad de que guste es alta.
3. **Selección y explicación:** un árbol recursivo usuario → género → década → película poda candidatos, aplica
   top-k con divide y vencerás y devuelve el camino que justifica cada recomendación.

El prototipo está implementado en Python y se reproduce con `python -m streamflix all`. Genera un informe HTML
con todas las evidencias en `reports/informe.html`.

## 3. Cumplimiento punto por punto

### 3.1 Descripción de los tipos de datos disponibles

Se usan **datos ficticios para todos los ítems**, generados con semilla fija, más un loader opcional de
MovieLens. El detalle está en [`docs/DATOS.md`](DATOS.md).

| Tabla | Campos principales | Tipo |
|---|---|---|
| Usuarios | id, país, plan, alta, edad, actividad | Tabular, categórico y temporal |
| Películas | id, título, año, géneros, director, reparto, duración, idioma, calidad, popularidad | Tabular y texto corto |
| Interacciones | usuario, película, fecha, rating 1-5, % visto, minutos, dispositivo | Numérico, temporal y categórico |
| Encuestas | Likert 1-5, CSAT, NPS, SUS | Numérico ordinal |

Volumen de la demo: 5.000 usuarios, 1.200 películas, 297.999 interacciones y densidad del 4,97%.

**Evidencia:** `docs/DATOS.md`, `streamflix/data/schema.py`, informe §2.

### 3.2 Identificación de patrones y correlaciones

El EDA encontró:

- **Cola larga:** Gini de actividad 0,17; el 10% más activo concentra el 16% del consumo.
- **Rating ↔ finalización:** r = 0,57. Quien disfruta, termina la película.
- **Rating ↔ minutos vistos:** r = 0,54.
- **Calidad ↔ rating:** r = 0,25; la popularidad por sí sola correlaciona poco (r = 0,10), lo que justifica
  personalizar en lugar de ordenar por éxitos.
- **Nichos:** Drama es el género mejor valorado (3,36 de media) y hay diferencias estables por género.
- **Segmentos:** KMeans sobre la afinidad observada recupera los 12 segmentos latentes con **ARI = 0,53**.

**Evidencia:** 7 figuras en `reports/figures/01…07` y sección 3 del informe.

### 3.3 Análisis de preferencias mediante IA

Para cada usuario se construye un **perfil de gusto** con:

- rating centrado por género y por director (afinidad positiva o negativa);
- distribución de décadas y duración media consumida;
- vector TF-IDF ponderado por las películas valoradas por encima de 2,5;
- nivel de actividad y rating medio.

KMeans sobre estos perfiles descubre segmentos coherentes con los gustos reales del generador (ARI 0,53;
silueta 0,11). Esto demuestra que el historial contiene señal suficiente para personalizar sin conocer los
gustos declarados.

**Evidencia:** `streamflix/features/`, figura `07_segmentos.png`.

### 3.4 Algoritmo basado en usuarios similares

Se implementa **KNN usuario-usuario**:

1. Matriz de ratings con media centrada por usuario.
2. Similitud coseno entre usuarios sobre desvíos.
3. Selección de los 40 vecinos más similares.
4. Predicción: media del usuario + desvío ponderado de los vecinos.

Rendimiento: **NDCG@10 = 0,0270**, recall@10 = 0,0336, cobertura 61,6%. Es el segundo mejor modelo
individual y aporta diversidad al híbrido.

**Evidencia:** `streamflix/models/collaborative.py`, tabla comparativa del informe.

### 3.5 Uso de las características de las películas

El modelo de contenido vectoriza cada película con **género, década e idioma** (TF-IDF) y calcula similitud
coseno contra el perfil del usuario. Se probó incluir director, pero los tokens únicos por director añadían
ruido y reducían el recall; la decisión quedó documentada en el código.

Rendimiento: NDCG@10 = 0,0170, pero **cobertura del 67,8%**, la más alta de todos los modelos. Aporta
descubrimiento de catálogo y resuelve cold-start de películas nuevas.

**Evidencia:** `streamflix/features/movie_features.py`, `streamflix/models/content_based.py`.

### 3.6 Árboles de decisión

Se entrena un **CART** que clasifica si una película gustará (rating ≥ 4). Variables por par usuario-película:

1. afinidad de género, 2. coincidencia con los 3 géneros favoritos, 3. rating medio de la película,
4. log del número de ratings, 5. popularidad, 6. distancia de año, 7. distancia de duración,
8. afinidad de director, 9. rating medio del usuario, 10. log de ratings del usuario.

Resultados:

- **Accuracy 0,705 ± 0,003**, **F1 0,514 ± 0,016**, **ROC-AUC 0,726 ± 0,003** (5-fold).
- Profundidad aprendida 6, 17 hojas, poda `ccp_alpha = 0,0005`.
- Importancia: afinidad de género 63,1%, rating medio de la película 25,2%, coincidencia de géneros 9,9%.

El árbol se usa como **re-ranker** de los 150 mejores candidatos del híbrido, no como único generador: así
combina interpretabilidad con cobertura.

**Evidencia:** `streamflix/models/decision_tree.py`, figuras `09` y `10`, sección 5 del informe.

### 3.7 Funciones recursivas

La estructura de recomendación es un árbol **usuario → género → década → película**. Se implementan y prueban:

| Función | Propósito |
|---|---|
| `build_recommendation_tree` | Construye las ramas de gusto y candidatos |
| `prune_tree` | Poda recursiva por score y profundidad |
| `flatten_recursive` | Extrae las hojas recursivamente |
| `top_k_recursive` | Top-k con divide y vencerás |
| `explain_recursive` | Devuelve el camino de explicación |
| `count_nodes`, `tree_depth`, `tree_to_text` | Métricas y visualización |

La demo muestra la explicación: `Usuario 42 > Documental > 2010s > Película 0461`. Los tests cubren poda,
duplicados, profundidad y caminos inexistentes.

**Evidencia:** `streamflix/ranking/recursive.py`, `tests/test_recursive.py`, sección 6 del informe.

### 3.8 Métodos de validación (cross-validation)

- **Split temporal por usuario:** 80% pasado para entrenar, 20% futuro para test (238.409 / 59.590).
- **KFold de 5 folds sobre interacciones** para el árbol y para SVD. Cada fold deja fuera las interacciones
  de validación, de modo que las features del par no contienen su propia etiqueta.
- **Bootstrap pareado** (2.000 remuestreos) y **Wilcoxon** para comparar modelos usuario a usuario.

Resultados: árbol accuracy 0,705 ± 0,003, F1 0,514 ± 0,016; SVD RMSE 0,723 ± 0,001, MAE 0,589 ± 0,001.

**Evidencia:** `streamflix/evaluation/`, `reports/cv_arbol.csv`, `reports/cv_svd.csv`.

### 3.9 Modelos construidos y rendimiento

| Modelo | NDCG@10 | Recall@10 | Hit rate@10 | Cobertura | Diversidad |
|---|---:|---:|---:|---:|---:|
| **Híbrido** | **0,0303** | **0,0379** | **15,2%** | 45,9% | 0,66 |
| KNN usuarios | 0,0270 | 0,0336 | 13,4% | 61,6% | 0,70 |
| SVD | 0,0243 | 0,0338 | 14,2% | 22,8% | 0,73 |
| Árbol CART | 0,0236 | 0,0356 | 13,0% | 44,8% | 0,50 |
| Actual | 0,0202 | 0,0276 | 11,8% | 18,4% | 0,70 |
| Contenido | 0,0170 | 0,0248 | 9,8% | 67,8% | 0,50 |

El híbrido mejora el NDCG@10 un **+50,1%** frente al sistema actual (Δ = 0,0101; IC 95% [0,0014; 0,0190];
p = 0,023). También mejora el hit rate (15,2% vs 11,8%) y multiplica por 2,5 la cobertura.

**Predicción de ratings:** SVD RMSE 0,721 y KNN RMSE 0,725, frente a 0,728 de la media global.

**Evidencia:** `reports/comparacion_modelos.csv`, `reports/prediccion_ratings.csv`, informe §4.

### 3.10 Comparación con el sistema actual: satisfacción y tiempo

Simulación A/B pareada con 400 usuarios, usando la relevancia latente conocida (contrafactual) y supuestos
declarados: finalización = 0,10 + 0,80 × relevancia; satisfacción = 1 + 4 × (0,80 × relevancia + 0,20 ×
diversidad); minutos = duración × finalización.

| Métrica | Actual | Nuevo | Uplift | IC 95% |
|---|---:|---:|---:|---|
| Satisfacción (1-5) | 2,85 | 3,54 | **+24,3%** | [0,652; 0,729] |
| Minutos por sesión | 451,6 | 675,5 | **+49,6%** | [211,7; 235,1] |
| Tasa de finalización | 0,432 | 0,640 | **+48,1%** | [0,197; 0,219] |
| Rating esperado (1-5) | 2,66 | 3,70 | **+39,1%** | [0,983; 1,093] |

Encuestas simuladas (mismas 400 sesiones):

| Sistema | CSAT (1-5) | NPS (0-10) | SUS (0-100) |
|---|---:|---:|---:|
| Actual | 2,84 | 4,58 | 46,0 |
| Nuevo | 3,56 | 6,38 | 63,3 |

**Evidencia:** `reports/comparacion_ab.csv`, `reports/encuestas_simuladas.csv`, informe §7.

> Importante: es una simulación, no un experimento de campo. En producción se debe validar con un A/B real
> midiendo retención, sesiones, tiempo y encuestas. El plan de medición está en `docs/ENCUESTAS.md`.

### 3.11 Casos de éxito en otras plataformas

| Plataforma | Resultado documentado | Fuente |
|---|---|---|
| **Netflix** | ≈80% de las horas vistas son influidas por recomendaciones; el sistema ahorra >US$1.000M/año | Gomez-Uribe & Hunt, *The Netflix Recommender System*, ACM TMIS (2015). https://dl.acm.org/doi/10.1145/2843948 |
| **YouTube** | ≈70% del tiempo de visualización proviene de recomendaciones | Neal Mohan (CPO), CES 2018, reportado por Quartz. https://qz.com/1178125/ |
| **Amazon** | ≈35% de las compras se originan en recomendaciones | McKinsey & Company (2013). https://www.mckinsey.com/industries/retail/our-insights/how-retailers-can-keep-up-with-consumers |
| **Spotify** | Discover Weekly: 40M de oyentes y 5.000M de reproducciones en 2016; >100.000M de reproducciones y >56M de nuevos descubrimientos de artistas por semana en 2025 | The Verge (2016) y Spotify Newsroom (2025). https://newsroom.spotify.com/2025-06-30/discover-weekly-turns-10-celebrating-100-billion-tracks-streamed-and-a-decade-of-personalized-discovery/ |
| **Disney+** | Personalización de filas y recomendaciones por perfil para reducir la fricción de descubrimiento; sin cifra pública verificable | Casos de industria / Disney |

El patrón común: menos búsqueda manual, más descubrimiento, mayor retención y mejor uso del catálogo.

## 4. Evidencias de factibilidad

### 4.1 Pruebas de rendimiento con datos de muestra

- **Entrenamiento** (5.000 usuarios × 1.200 películas × 298.000 interacciones): SVD 0,48 s; KNN 0,21 s;
  árbol 1,82 s; híbrido completo 1,49 s. Todo cabe en un equipo de desarrollo.
- **Inferencia por lotes** (200 usuarios): actual 0,04 ms/usuario; contenido 0,13; KNN 0,59; SVD 0,01;
  árbol 1,92; híbrido 3,75. La recomendación end-to-end con explicación recursiva promedia 21,8 ms/usuario.
- **Memoria:** matrices densas de 5.000 × 1.200 y similitudes de 5.000 × 5.000; en producción se usan
  representaciones dispersas y procesamiento distribuido.

### 4.2 Formatos para medir satisfacción

Se entregan encuestas Likert de 5 puntos, CSAT (1-5), NPS (0-10) y SUS (0-100), con plan de muestreo,
frecuencia y análisis. Ver [`docs/ENCUESTAS.md`](ENCUESTAS.md). El archivo
`reports/encuestas_simuladas.csv` muestra el formato exacto para recolectar respuestas reales.

### 4.3 Infraestructura tecnológica

Diseño desacoplado para 15M de suscriptores: ingesta de eventos, lago de datos, warehouse, feature store,
entrenamiento batch, serving en Kubernetes, caché y monitoreo. Ver
[`docs/ARQUITECTURA.md`](ARQUITECTURA.md).

### 4.4 Costos estimados

| Concepto | Rango |
|---|---|
| Infraestructura cloud | US$ 15.000 – 30.500 / mes |
| Equipo (4-6 FTE) | US$ 40.000 – 80.000 / mes |
| **Operación total** | **US$ 55.000 – 110.500 / mes** |
| **Implementación inicial** | **US$ 350.000 – 650.000 (una vez)** |

Supuestos y desglose en [`docs/INFRAESTRUCTURA_COSTOS.md`](INFRAESTRUCTURA_COSTOS.md). Son estimaciones
paramétricas, no cotizaciones.

## 5. Limitaciones y próximos pasos

1. Los datos son ficticios: las métricas demuestran metodología, no el resultado exacto en producción.
2. El A/B es una simulación contrafactual; el siguiente paso es un experimento real con grupos de control.
3. El prototipo prioriza reproducibilidad; para producción se requiere serving distribuido, caché y
   reentrenamiento incremental.
4. Hay que incorporar feedback explícito, filtros de diversidad, privacidad y explicabilidad regulatoria.
5. La validación con MovieLens es opcional y recomendable antes de invertir en infraestructura.

## 6. Conclusión

El prototipo demuestra factibilidad técnica y de negocio: los patrones son recuperables, el híbrido supera al
sistema actual en ranking y en métricas simuladas de satisfacción y consumo, el árbol aporta interpretabilidad
y la recursividad estructura y explica las recomendaciones. La propuesta es implementable por fases, con un
retorno medible mediante experimentación en línea.

## Anexo: reproducción

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m streamflix all
```

Salidas: `reports/informe.html`, `reports/metrics.json`, `reports/figures/`, `reports/*.csv`.
