# Medición de satisfacción: encuestas y experimentación

> El prototipo **genera respuestas simuladas** para demostrar el formato y el flujo de análisis. En producción
> estas respuestas se recolectan de usuarios reales con consentimiento. Este documento define los instrumentos,
> el muestreo, el análisis y la interpretación.

## 1. Qué se mide y por qué

La comparación con el sistema actual no puede depender solo de métricas offline (NDCG, recall). Se necesitan
métricas centradas en el usuario:

| Dimensión | Instrumento | Pregunta de negocio |
|---|---|---|
| Relevancia percibida | Likert 1-5 | ¿Las recomendaciones me muestran cosas que me interesan? |
| Variedad | Likert 1-5 | ¿Siento que siempre me recomiendan lo mismo? |
| Facilidad de descubrimiento | Likert 1-5 | ¿Es fácil encontrar algo para ver? |
| Intención de uso | Likert 1-5 | ¿Seguiré usando las recomendaciones? |
| Satisfacción | CSAT 1-5 | ¿Qué tan satisfecho estás con la experiencia? |
| Lealtad | NPS 0-10 | ¿Recomendarías StreamFlix a un amigo? |
| Usabilidad | SUS 0-100 | ¿El sistema es fácil de usar? |

## 2. Instrumento A: encuesta en la app (Likert + CSAT + NPS)

Se muestra a una muestra aleatoria de usuarios después de una sesión con recomendaciones. Máximo 5 preguntas
Likert para no interrumpir la reproducción.

### 2.1 Preguntas Likert (1 = totalmente en desacuerdo, 5 = totalmente de acuerdo)

| Código | Enunciado | Columna |
|---|---|---|
| P1 | Las recomendaciones que vi eran relevantes para mis gustos. | `p1_relevancia` |
| P2 | Las recomendaciones me mostraron variedad de opciones. | `p2_variedad` |
| P3 | Fue fácil encontrar algo que quisiera ver. | `p3_facilidad` |
| P4 | Volvería a usar las recomendaciones en mi próxima visita. | `p4_intencion_uso` |
| P5 | Recomendaría StreamFlix a un amigo o familiar. | `p5_recomendaria` |

Escala: 1 = totalmente en desacuerdo, 2 = en desacuerdo, 3 = neutral, 4 = de acuerdo, 5 = totalmente de acuerdo.

### 2.2 CSAT

> "En general, ¿qué tan satisfecho estás con las recomendaciones de hoy?"
> 1 = muy insatisfecho … 5 = muy satisfecho → columna `csat_1_5`.

### 2.3 NPS

> "¿Qué probabilidad hay de que recomiendes StreamFlix a un amigo o colega?"
> Escala 0-10 → columna `nps_0_10`.

Cálculo: `NPS = %promotores (9-10) − %detractores (0-6)`. Rango −100 a +100. Los pasivos (7-8) no cuentan.

## 3. Instrumento B: SUS (System Usability Scale)

Se aplica en una encuesta trimestral o a una submuestra, no en cada sesión. Diez afirmaciones con escala
1 (totalmente en desacuerdo) a 5 (totalmente de acuerdo), alternando positiva y negativa:

1. Creo que me gustaría usar este sistema con frecuencia.
2. Encontré el sistema innecesariamente complejo.
3. Pensé que el sistema era fácil de usar.
4. Creo que necesitaría ayuda técnica para usar este sistema.
5. Encontré las funciones del sistema bien integradas.
6. Pensé que había demasiada inconsistencia en el sistema.
7. Imagino que la mayoría de la gente aprendería a usar este sistema rápidamente.
8. Encontré el sistema muy difícil de usar.
9. Me sentí muy seguro usando el sistema.
10. Necesité aprender muchas cosas antes de poder usar el sistema.

Puntuación: ítems impares → `respuesta − 1`; pares → `5 − respuesta`. Suma, multiplica por 2,5 → 0-100.
Se reporta como `sus_0_100`. Interpretación orientativa: < 51 pobre, 51-67 aceptable, 68-80 bueno, > 80 excelente.

## 4. Diseño de muestreo

| Parámetro | Recomendación |
|---|---|
| Unidad de aleatorización | Usuario (no sesión), para evitar contaminación |
| Asignación | 50/50 entre sistema actual y nuevo, estratificada por país y plan |
| Duración mínima | 2 semanas (cubre día de semana y fin de semana) |
| Washout | 1 semana antes de medir para reducir efecto novedad |
| Muestra por brazo | 250-400 usuarios para efectos medios (d de Cohen ≈ 0,25, α = 0,05, poder 80%) |
| Muestra para efectos pequeños (d ≈ 0,1) | ~1.600 por brazo |
| Encuesta en app | 5-10% de la muestra por semana, rotativa |
| SUS | Submuestra de 100-200 por brazo, trimestral |

Fórmula usada para el cálculo: `n por brazo ≈ 2 · (z_α/2 + z_β)² / d²`. Con α = 0,05 y poder 80%,
`2 · (1,96 + 0,84)² / d²`.

## 5. Análisis

1. **Descriptivo:** media, mediana, desviación estándar y distribución por ítem y por sistema.
2. **Comparación:** prueba t o Mann-Whitney para CSAT/SUS/NPS; bootstrap de la diferencia de medias para
   reportar intervalos de confianza al 95%.
3. **Tamaño del efecto:** diferencia absoluta y relativa (uplift %). No reportar solo el p-valor.
4. **Segmentos:** país, plan, antigüedad y nivel de actividad. Sirve para detectar regresiones ocultas.
5. **Guardrails:** tasa de respuesta, abandono de sesión, quejas, latencia y errores. Un uplift de satisfacción
   no compensa un aumento de latencia o de churn.
6. **Múltiples comparaciones:** corregir con Holm-Bonferroni si se prueban muchas métricas.

## 6. Resultados de la simulación del prototipo

El prototipo simula 400 usuarios por sistema (800 respuestas) a partir de la satisfacción contrafactual, con
ruido declarado. Estos son los resultados de la corrida con semilla 42:

| Ítem | Sistema actual | Sistema nuevo | Cambio |
|---|---:|---:|---:|
| P1 Relevancia | 2,82 | 3,52 | +0,70 |
| P2 Variedad | 2,84 | 3,55 | +0,71 |
| P3 Facilidad | 2,88 | 3,50 | +0,62 |
| P4 Intención de uso | 2,89 | 3,48 | +0,59 |
| P5 Recomendaría | 2,86 | 3,52 | +0,66 |
| **CSAT (1-5)** | **2,84** | **3,56** | **+0,72** |
| **NPS (0-10)** | **4,58** | **6,38** | **+1,80** |
| **SUS (0-100)** | **46,0** | **63,3** | **+17,3** |

Lectura: el SUS pasa de "pobre" a "aceptable/bueno"; el CSAT sube 0,72 puntos; el NPS sigue siendo bajo en
términos absolutos (los NPS de streaming suelen ser moderados), pero la mejora es consistente. En el A/B, la
satisfacción sube **+24,3%** con IC 95% [0,652; 0,729] y p < 0,001 (bootstrap pareado, 2.000 remuestreos).

> Estas cifras provienen de una simulación, no de usuarios reales. Sirven para validar el instrumento, el
> pipeline de análisis y la dirección esperada del efecto.

## 7. Operación de la medición

| Frecuencia | Actividad |
|---|---|
| Continua | Telemetría de sesión, finalización, tiempo visto y clics |
| Semanal | Revisión de guardrails y de métricas de modelo |
| Quincenal | Encuesta en app a la muestra rotativa |
| Mensual | Informe de satisfacción por segmento |
| Trimestral | SUS y encuesta abierta de descubrimiento |
| Por experimento | Análisis de A/B con IC y corrección por múltiples pruebas |

## 8. Sesgos y cuidados

- **Sesgo de no respuesta:** quien responde puede ser más activo. Ponderar por actividad o comparar con
  telemetría.
- **Efecto novedad:** el sistema nuevo puede gustar solo por ser distinto. Medir después del washout y durante
  varias semanas.
- **Deseabilidad social:** formular preguntas neutras y garantizar anonimato.
- **Fatiga de encuestas:** limitar frecuencia y longitud; no interrumpir la reproducción.
- **Privacidad:** consentimiento explícito, datos agregados y posibilidad de opt-out.
- **Métricas que suben juntas:** satisfacción y minutos pueden mejorar por más consumo, no por mejor bienestar.
  Vigilar también cancelaciones y quejas.

## 9. Cómo reproducir la simulación

```powershell
python -m streamflix all
# genera reports/encuestas_simuladas.csv con 800 respuestas simuladas
```

El archivo tiene una fila por usuario y sistema, con las columnas exactas que usaría un formulario real. Para
un experimento real, basta reemplazar ese CSV por las respuestas recolectadas y reutilizar el mismo análisis.

Ver también [`PROPUESTA.md`](PROPUESTA.md) §3.10 y el informe HTML §7.
