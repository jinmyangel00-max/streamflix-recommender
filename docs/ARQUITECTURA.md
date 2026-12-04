# Arquitectura tecnológica para 15 millones de suscriptores

> Este documento describe cómo llevar el prototipo a producción. El prototipo corre en un solo equipo con
> 5.000 usuarios y 1.200 películas; aquí se dimensiona el mismo diseño para **15M de suscriptores**.
> Las cifras de infraestructura son **estimaciones paramétricas** con supuestos declarados, no cotizaciones.

## 1. Principios de diseño

1. **Desacoplar ingesta, entrenamiento y serving.** Un pico de tráfico no debe detener el reentrenamiento, y
   un job de entrenamiento no debe degradar la latencia de recomendación.
2. **Features online y offline consistentes.** El feature store calcula una vez y sirve a ambos caminos para
   evitar *training-serving skew*.
3. **Recomendar en dos fases.** Generación de candidatos barata y amplia + re-ranking costoso y preciso sobre
   un conjunto pequeño (150 candidatos en el prototipo).
4. **Todo experimento es medible.** Cada cambio pasa por A/B con métricas de negocio y de modelo.
5. **Explicabilidad y privacidad desde el diseño.** Cada recomendación puede devolver su camino
   (usuario → género → década → película) y solo se usan datos seudonimizados.

## 2. Vista de componentes

```mermaid
flowchart LR
    subgraph Cliente
        APP[Apps TV / móvil / web]
        PLAY[Reproductor]
    end

    subgraph Ingesta
        SDK[SDK de eventos]
        KAFKA[(Kafka / MSK)]
    end

    subgraph Datos
        S3[(Data lake S3)]
        WH[(Warehouse BigQuery)]
        FS[(Feature store Redis + offline)]
    end

    subgraph ML
        TRAIN[Entrenamiento batch<br/>Spark + scikit-learn]
        REG[(Model registry)]
        RANK[Servicio de ranking<br/>FastAPI + ONNX]
        REC[Orquestador de recomendación]
    end

    subgraph Observabilidad
        MON[Métricas y drift]
        EXP[Plataforma A/B]
    end

    APP --> SDK --> KAFKA
    PLAY --> SDK
    KAFKA --> S3 --> WH
    KAFKA --> FS
    WH --> TRAIN --> REG --> RANK
    FS --> RANK
    APP --> REC --> RANK
    REC --> APP
    RANK --> MON
    REC --> EXP
    MON --> TRAIN
    EXP --> TRAIN
```

| Capa | Tecnología propuesta | Función |
|---|---|---|
| Ingesta | Kafka / Amazon MSK, SDK de eventos | Reproducciones, clics, búsquedas, valoraciones, impresiones |
| Lago de datos | S3 + Parquet, particionado por fecha | Histórico crudo, inmutable y barato |
| Warehouse | BigQuery o Snowflake | SQL analítico, agregados, entrenamiento |
| Feature store | Feast + Redis (online), Parquet (offline) | Afinidades, historial, features de par usuario-película |
| Entrenamiento | Spark para agregaciones + Python/scikit-learn para modelos | Reentrenamiento batch semanal y ajuste de re-ranker |
| Model registry | MLflow | Versionado, linaje y promoción de modelos |
| Serving | Kubernetes + FastAPI + ONNX Runtime | API de recomendación con p99 < 150 ms |
| Caché | Redis | Recomendaciones precalculadas y features calientes |
| Experimentación | GrowthBook / LaunchDarkly + warehouse | Asignación de grupos y análisis de A/B |
| Observabilidad | Prometheus, Grafana, OpenTelemetry, Evidently | Latencia, errores, drift, cobertura y novedad |

## 3. Flujo de una recomendación

1. La app envía `user_id`, contexto (dispositivo, hora, idioma) y un `request_id`.
2. El orquestador consulta el feature store online (historial reciente, afinidades, segmento).
3. El generador de candidatos produce ~1.000 títulos con tres señales: contenido, KNN y SVD.
4. El re-ranker CART puntúa los 150 mejores candidatos con las 10 features del par.
5. El árbol recursivo poda, aplica top-k y construye la explicación.
6. Se aplican reglas de negocio: derechos por país, madurez, exclusión de vistos, diversidad mínima.
7. Se devuelve la lista con `score`, `reason` y `model_version`, y se registra la impresión para el A/B.

En el prototipo este flujo es una llamada Python (`HybridRecommender.recommend`). En producción, los pasos
1-4 se ejecutan en el servicio y los pasos 5-6 pueden precalcularse por lote para usuarios inactivos.

## 4. Dimensionamiento

### 4.1 Supuestos de carga

| Variable | Supuesto | Cálculo |
|---|---|---|
| Suscriptores | 15.000.000 | Dato del caso |
| Usuarios activos diarios (DAU) | 35% = 5.250.000 | Hábito de streaming |
| Sesiones por DAU | 1,5 | ~7,9M sesiones/día |
| Solicitudes de recomendación por sesión | 20 | Home, filas, detalle, autoplay |
| Solicitudes/día | ~157M | 7,9M × 20 |
| Promedio | ~1.800 req/s | 157M / 86.400 s |
| Pico (×5) | ~9.000 req/s | Horario prime-time |
| Impresiones registradas/día | ~1.500M | 10 tarjetas × 157M / 1.000 |
| Eventos de reproducción/día | ~300M | Play, pausa, seek, fin |

### 4.2 Almacenamiento

| Dato | Tamaño estimado |
|---|---|
| Interacciones históricas (3.000M filas, ~300 B) | ~0,9 TB comprimido en Parquet |
| Eventos crudos (12 meses, ~110.000M eventos) | 20-40 TB con compresión y TTL |
| Features offline (15M usuarios × 500 features) | ~30 GB |
| Features online (usuarios activos + catálogo) | 20-40 GB en Redis |
| Matriz de similitud usuario-usuario | No se materializa completa: ANN (FAISS/HNSW) |
| Índice vectorial de catálogo (50.000 títulos × 64 dims) | < 1 GB |

**Decisión clave:** no se construye una matriz densa de 15M × 15M. El KNN del prototipo se reemplaza por
búsqueda aproximada de vecinos (FAISS/HNSW) o por factorización + ANN, y el top-k se calcula por lotes.

### 4.3 Cómputo

| Carga | Recurso | Frecuencia |
|---|---|---|
| Agregaciones de features | Spark, 20-40 nodos | Diaria |
| Entrenamiento SVD/ALS | 8-16 nodos CPU o 1 GPU | Semanal |
| Entrenamiento del árbol | 1 nodo, minutos | Semanal |
| Reentrenamiento completo | 4-6 h de ventana | Semanal |
| Serving | 12-20 pods (2 vCPU, 4 GB) con HPA | Continuo |
| Caché | Redis cluster 3 nodos, 64 GB | Continuo |

## 5. SLAs y confiabilidad

| Métrica | Objetivo |
|---|---|
| Latencia p50 / p95 / p99 | 25 ms / 80 ms / 150 ms |
| Disponibilidad del servicio | 99,95% mensual |
| Tasa de error | < 0,1% |
| Frescura de features online | < 5 minutos |
| Frescura del modelo | Reentrenamiento semanal, hot-swap sin downtime |
| Recuperación ante fallo | Fallback a popularidad + género (el baseline del prototipo) |

**Degradación elegante:** si el feature store o el re-ranker fallan, el servicio devuelve el ranking del
baseline. El sistema nunca deja la pantalla vacía. Si el modelo nuevo falla una validación automática
(NDCG@10 cae más de 3% o la cobertura cae más de 10%), el despliegue se revierte.

## 6. MLOps

```mermaid
flowchart LR
    A[Datos crudos] --> B[Validación<br/>Great Expectations]
    B --> C[Features]
    C --> D[Entrenamiento]
    D --> E[Evaluación offline<br/>NDCG, recall, cobertura]
    E -->|supera al campeón| F[Registro de modelo]
    F --> G[Canary 5%]
    G -->|sin regresión| H[A/B 50/50]
    H -->|uplift significativo| I[100%]
    E -->|no supera| J[Se descarta]
    G -->|regresión| J
```

- **Versionado:** código (Git), datos (snapshots con fecha y hash), features (definiciones en Feast) y
  modelos (MLflow). Cada recomendación registra `model_version` y `feature_version`.
- **Pruebas:** unitarias del prototipo + pruebas de contrato del API + validación de datos + pruebas de
  integridad de features.
- **Monitoreo:** latencia, errores, distribución de scores, cobertura de catálogo, novedad, diversidad,
  porcentaje de usuarios sin recomendación y drift de features (PSI/KL).
- **Reentrenamiento:** semanal batch; exploración de modelos incrementales (ALS, embeddings) para reducir la
  ventana.
- **Gobierno:** aprobación para cambios de modelo, registro de experimentos y revisión de sesgos por segmento
  (país, plan, edad).

## 7. Seguridad, privacidad y cumplimiento

- Seudonimización de `user_id`; el identificador real nunca llega al modelo.
- Cifrado en tránsito (TLS) y en reposo (KMS).
- Control de acceso por rol (IAM) y mínimo privilegio.
- Retención configurable de eventos crudos (12-24 meses) y agregados anonimizados.
- Consentimiento y opt-out de personalización; el sistema debe poder recomendar sin historial (cold-start).
- Explicabilidad: la API devuelve el motivo de la recomendación, útil para auditoría y para el usuario.
- Evaluación de sesgo: métricas de calidad por segmento, no solo globales.

## 8. Fases de implementación

| Fase | Duración | Entregable |
|---|---|---|
| 0. Descubrimiento | 3-4 semanas | Requisitos, métricas, línea base y accesos |
| 1. Datos y features | 6-8 semanas | Ingesta, lago, feature store y calidad |
| 2. Modelos offline | 6-8 semanas | Híbrido, árbol, validación y evaluación |
| 3. Serving y A/B | 6-8 semanas | API, caché, experimentación y monitoreo |
| 4. Escala y optimización | 4-6 semanas | ANN, reentrenamiento incremental, costo |

Total estimado: **6-9 meses** con un equipo de 4-6 personas (ML, datos, SRE, producto).

## 9. Qué cambia respecto del prototipo

| Prototipo | Producción |
|---|---|
| pandas en memoria | Spark / warehouse distribuido |
| Matriz densa de similitud 5.000 × 5.000 | ANN sobre embeddings (FAISS/HNSW) |
| Job único `python -m streamflix all` | Orquestación (Airflow/Dagster) con tareas independientes |
| Modelo en joblib | Model registry + ONNX + hot-swap |
| A/B simulado | A/B real con asignación y análisis en warehouse |
| Un equipo de desarrollo | Kubernetes, autoscaling, multi-AZ |

## 10. Riesgos técnicos y mitigaciones

| Riesgo | Mitigación |
|---|---|
| Training-serving skew | Feature store único y pruebas de consistencia |
| Latencia en pico | Caché, precomputo y degradación al baseline |
| Drift de preferencias | Monitoreo semanal y reentrenamiento |
| Sesgo hacia lo popular | Métricas de cobertura/novedad y cuotas de diversidad |
| Costo cloud | Autoscaling, almacenamiento por capas y presupuesto con alertas |
| Privacidad | Seudonimización, retención y opt-out |

Ver costos y supuestos en [`INFRAESTRUCTURA_COSTOS.md`](INFRAESTRUCTURA_COSTOS.md).
