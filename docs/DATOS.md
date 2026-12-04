# Datos del caso StreamFlix

## 1. Enfoque

El prototipo usa **datos ficticios reproducibles** para todos los ítems (usuarios, películas, interacciones y
encuestas). Esto permite demostrar el sistema sin depender de descargas ni de información personal, y además
hace posible una validación poco habitual: el generador conoce los gustos reales de cada usuario y podemos
comprobar si el EDA y los modelos los recuperan.

También se incluye un loader opcional de **MovieLens ml-latest-small** para validar con datos reales.

## 2. Volumen de la demostración

| Entidad | Registros | Detalle |
|---|---:|---|
| Usuarios | 5.000 | País, plan, alta, edad, actividad |
| Películas | 1.200 | 12 géneros, año, director, reparto, duración, idioma, calidad |
| Interacciones | ~298.000 | Fecha, rating 1-5, % visto, minutos, dispositivo |
| Encuestas simuladas | 2 × usuarios del A/B | Likert, CSAT, NPS, SUS |

Densidad de la matriz usuario-película: ~5%. Es una matriz dispersa, como en un sistema real.

## 3. Diccionario de datos

### `users.csv`

| Campo | Tipo | Rango / valores | Uso |
|---|---|---|---|
| `user_id` | entero | 1..5.000 | Clave |
| `country` | texto | 8 países | Segmentación geográfica |
| `plan` | texto | Básico, Estándar, Premium | Segmentación comercial |
| `signup_date` | fecha | 2024-2026 | Antigüedad |
| `age` | entero | 16-78 | Segmentación demográfica |
| `activity_level` | texto | Baja, Media, Alta | Proxy de actividad |

### `movies.csv`

| Campo | Tipo | Rango / valores | Uso |
|---|---|---|---|
| `movie_id` | entero | 1..1.200 | Clave |
| `title` | texto | — | Presentación |
| `year` | entero | 1980-2025 | Década, distancia temporal |
| `genres` | texto | 1-3 géneros separados por `\|` | Contenido y diversidad |
| `director` | texto | 120 directores | Afinidad de director |
| `main_cast` | texto | — | Metadato |
| `duration_min` | entero | 72-195 | Tiempo esperado |
| `language` | texto | Español, Inglés, Portugués, Francés | Contenido |
| `maturity` | texto | Todo público a 18+ | Filtrado |
| `quality` | float | 0-1 | Calidad latente (solo evaluación) |
| `popularity` | float | 0-1 | Popularidad latente (solo evaluación) |

> `quality` y `popularity` existen en el CSV para reproducir el catálogo, pero los modelos solo usan
> estadísticas observadas en entrenamiento (`rating` medio y número de ratings), nunca estos valores latentes.

### `interactions.csv`

| Campo | Tipo | Rango | Uso |
|---|---|---|---|
| `user_id` | entero | — | Clave foránea |
| `movie_id` | entero | — | Clave foránea |
| `timestamp` | fecha | 2024-06 a 2026-12 | Split temporal |
| `rating` | entero | 1-5 | Señal explícita |
| `completion_pct` | float | 0-1 | Señal implícita |
| `minutes_watched` | float | 0-195 | Consumo |
| `device` | texto | TV, Móvil, Tablet, Computadora | Contexto |

### Encuestas

`reports/encuestas_simuladas.csv` contiene `p1_relevancia` … `p5_recomendaria` (Likert 1-5), `csat_1_5`,
`nps_0_10` y `sus_0_100`. El instrumento real está en `docs/ENCUESTAS.md`.

## 4. Cómo se generan los datos

1. **Catálogo.** Se muestrean géneros con una distribución realista (acción, drama y comedia más frecuentes),
   se combinan 1-3 géneros por película, se asigna calidad con una beta y popularidad con una distribución de
   cola larga.
2. **Usuarios.** Cada usuario pertenece a uno de 12 segmentos de gusto (acción, ciencia ficción, familiar,
   romance, cine de autor, terror, thriller, comedia, documental, aventura, drama social, mixto). Su afinidad
   final combina el segmento (78%) con ruido (22%), más sensibilidad a la calidad y sesgo hacia lo popular.
3. **Exposición.** Cada usuario ve entre 30 y 100 películas muestreadas con probabilidad proporcional a
   popularidad y afinidad de género. Así se reproduce el sesgo hacia los éxitos y la cola larga.
4. **Rating.** Se calcula con una función latente:
   `2,90 + 1,90·match + 0,80·sensibilidad·(calidad-0,5)·2 + 0,35·sesgo·(popularidad-0,5)·2 + ruido`.
   Se redondea y se recorta a 1-5.
5. **Finalización y minutos.** La probabilidad de terminar crece con el match y la calidad; los minutos son
   duración × finalización. Esto introduce la correlación positiva entre rating, finalización y tiempo visto.
6. **Ground truth.** `latent_factors.npz` y `users_ground_truth.csv` guardan los parámetros reales. Solo se usan
   para (a) validar que el EDA recupera los segmentos (ARI), (b) calcular relevancia contrafactual en la
   simulación A/B. **Nunca entran al entrenamiento.**

## 5. Validaciones de calidad

`StreamFlixData.validate()` comprueba:

- ausencia de nulos en las tres tablas;
- unicidad de `user_id` y `movie_id`;
- ratings en 1-5 y finalización en 0-1;
- integridad referencial de las interacciones;
- ausencia de pares usuario-película duplicados.

Además, el split temporal garantiza que el test de cada usuario son sus últimas interacciones, y la validación
cruzada se calcula sin la etiqueta del par evaluado.

## 6. Datos reales opcionales

MovieLens `ml-latest-small` (GrupoLens) tiene ~100.000 ratings de ~600 usuarios y ~9.000 películas. Para usarlo:

```powershell
# Descargar ml-latest-small en data/external/ml-latest-small/
python -m streamflix all --dataset movielens
```

El loader adapta títulos, año, géneros y ratings al mismo esquema. Sin factores latentes, la simulación A/B no
está disponible y el sistema reporta solo métricas observadas.

## 7. Escalabilidad a 15 millones de suscriptores

El esquema no cambia; cambian el volumen y el procesamiento:

- 15M usuarios × ~200 interacciones históricas ≈ 3.000M de filas.
- Eventos de reproducción: ~300M/día (≈3.500/s promedio, picos de 15.000/s).
- Almacenamiento estimado: 50-100 TB/año con réplicas y compactación.
- Entrenamiento semanal por muestreo estratificado; features online en Redis.
- El prototipo cabe en memoria porque usa 5.000 × 1.200; en producción se usan matrices dispersas
  distribuidas (Spark) y factorización incremental.

Ver `docs/ARQUITECTURA.md` para el diseño completo.
