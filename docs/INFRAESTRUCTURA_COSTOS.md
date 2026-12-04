# Infraestructura y costos estimados

> **Aviso:** todas las cifras son **estimaciones paramétricas** en USD para evaluar orden de magnitud.
> No son cotizaciones ni compromisos de proveedor. Los precios cloud cambian por región, contrato y
> descuentos por compromiso. Los supuestos están declarados para que cualquier cifra pueda recalcularse.

## 1. Supuestos de dimensionamiento

| Supuesto | Valor | Comentario |
|---|---|---|
| Suscriptores | 15.000.000 | Dato del caso |
| Usuarios activos diarios | 5.250.000 (35%) | Patrón típico de streaming |
| Sesiones/día | 7.900.000 | 1,5 sesiones por DAU |
| Solicitudes de recomendación/día | ~157.000.000 | 20 por sesión |
| Pico de solicitudes | ~9.000 req/s | ×5 sobre el promedio |
| Catálogo | 50.000 títulos | Incluye series y películas |
| Histórico | 3.000M interacciones, 100 TB | Con réplicas y eventos crudos |
| Región | EE. UU. / UE, multi-AZ | Precios on-demand de referencia |
| Equipo | 5 FTE | 2 ML, 1 data, 1 SRE, 1 producto |
| Tipo de cambio | 1 USD = 1 USD | Sin conversión |

No se incluye el costo de **CDN de video ni licencias de contenido**, que dominan el gasto de una plataforma
de streaming y no forman parte del sistema de recomendación.

## 2. Costo mensual de infraestructura

| Componente | Servicio de referencia | USD/mes mínimo | USD/mes máximo | Supuesto |
|---|---|---:|---:|---|
| Ingesta de eventos | Kafka / Amazon MSK | 1.500 | 3.000 | 3 brokers, ~110.000M eventos/mes |
| Data lake | S3 + Parquet | 2.000 | 4.000 | 40-80 TB con ciclo de vida |
| Warehouse | BigQuery / Snowflake | 4.000 | 8.000 | 100-200 TB escaneados/mes |
| Feature store | Feast + Redis | 1.500 | 2.500 | Cluster 3 nodos, 64 GB |
| Entrenamiento | Batch CPU/GPU | 2.000 | 5.000 | 4 reentrenamientos/mes |
| Serving | Kubernetes + balanceador | 3.000 | 6.000 | 12-20 pods con autoscaling |
| Observabilidad | Prometheus, Grafana, logs | 1.000 | 2.000 | 30-60 días de retención |
| **Subtotal infraestructura** | | **15.000** | **30.500** | |

## 3. Costo mensual del equipo

| Rol | FTE | USD/mes fully-loaded por FTE | USD/mes |
|---|---:|---:|---:|
| ML engineer | 2 | 9.000-15.000 | 18.000-30.000 |
| Data engineer | 1 | 8.000-13.000 | 8.000-13.000 |
| SRE / platform | 1 | 8.000-13.000 | 8.000-13.000 |
| Producto / analítica | 1 | 6.000-12.000 | 6.000-12.000 |
| **Subtotal equipo (5 FTE)** | **5** | | **40.000-68.000** |
| Contingencia de contratación | — | | 0-12.000 |
| **Total equipo** | **5** | | **40.000-80.000** |

Los valores son **fully-loaded** (salario, cargas sociales y overhead). La contingencia cubre diferencias de
seniority y de mercado. El rango agregado coincide con el usado en el informe ejecutivo.

## 4. Costo total de operación

| Concepto | USD/mes mínimo | USD/mes máximo |
|---|---:|---:|
| Infraestructura | 15.000 | 30.500 |
| Equipo (4-6 FTE) | 40.000 | 80.000 |
| **Total operación** | **55.000** | **110.500** |

Costo por suscriptor: **US$ 0,0037 – 0,0074 por mes** (55.000-110.500 / 15M). Es un costo marginal bajo
frente al ARPU típico de una suscripción, y el objetivo del sistema es mejorar retención y consumo.

## 5. Implementación inicial (una vez)

| Fase / entregable | USD mínimo | USD máximo | Duración |
|---|---:|---:|---|
| Descubrimiento, arquitectura y métricas | 20.000 | 50.000 | 3-4 semanas |
| Ingesta y lago de datos | 70.000 | 120.000 | 6-8 semanas |
| Feature store y pipelines | 60.000 | 100.000 | 6-8 semanas |
| Modelos, evaluación y validación | 70.000 | 120.000 | 6-8 semanas |
| Serving, caché y API | 50.000 | 90.000 | 6-8 semanas |
| Experimentación y monitoreo | 30.000 | 50.000 | 4-6 semanas |
| Seguridad, privacidad y cumplimiento | 20.000 | 40.000 | Transversal |
| Contingencia (10-15%) | 30.000 | 80.000 | — |
| **Total implementación** | **350.000** | **650.000** | **6-9 meses** |

## 6. Sensibilidad y manejo de costos

| Palanca | Ahorro potencial | Riesgo / condición |
|---|---|---|
| Reserved instances / savings plans (1-3 años) | 25-40% de cómputo | Compromiso de capacidad |
| Almacenamiento por capas (S3 IA / Glacier) | 30-50% del lago | Mayor latencia de recuperación |
| Autoscaling agresivo en serving | 20-30% | Requiere métricas confiables |
| Reentrenamiento incremental en lugar de completo | 20-40% de entrenamiento | Complejidad de implementación |
| Precomputo de recomendaciones para inactivos | 10-20% de serving | Menor frescura para esos usuarios |
| Warehouse con particiones y clustering | 20-40% de consultas | Disciplina de modelado |

Un recorte agresivo de equipo o de observabilidad suele salir más caro: sin monitoreo, el riesgo de drift y
de regresión de calidad aumenta, y sin equipo dedicado el sistema se degrada en semanas.

## 7. Comparación con el valor esperado

El caso de negocio no depende de que el sistema "se pague solo" con publicidad, sino de retención y consumo.
Como referencia de industria (no como promesa para StreamFlix):

- Netflix reporta que personalización y recomendaciones ahorran **>US$ 1.000M/año** (Gomez-Uribe & Hunt,
  2015) y que ~80% de las horas vistas se influyen por recomendaciones.
- YouTube reporta que ~70% del tiempo de visualización proviene de recomendaciones (Neal Mohan, CES 2018).
- Amazon reporta que ~35% de las compras se originan en recomendaciones (McKinsey, 2013).

Para StreamFlix, la métrica de decisión debe ser el **uplift de retención y de horas vistas** medido en un
A/B real. El prototipo muestra la dirección esperada (+24,3% de satisfacción y +49,6% de minutos simulados),
pero esas cifras son una simulación contrafactual y **no deben usarse como pronóstico financiero**.

## 8. Qué se puede recortar para un piloto

| Piloto (3 meses) | Costo aproximado |
|---|---|
| 1 ML engineer + 1 data engineer | US$ 25.000-40.000/mes |
| Infraestructura reducida (1/5 de la escala) | US$ 3.000-6.000/mes |
| Herramientas gestionadas | US$ 1.000-2.000/mes |
| **Total piloto** | **US$ 29.000-48.000/mes** |

El piloto permite validar el uplift con una cohorte real antes de invertir en la plataforma completa.

## 9. Resumen ejecutivo

| Concepto | Rango |
|---|---|
| Infraestructura | US$ 15.000-30.500/mes |
| Equipo | US$ 40.000-80.000/mes |
| **Operación total** | **US$ 55.000-110.500/mes** |
| **Implementación inicial** | **US$ 350.000-650.000** |
| **Piloto** | **US$ 29.000-48.000/mes** |

Ver el diseño técnico en [`ARQUITECTURA.md`](ARQUITECTURA.md) y la justificación del caso en
[`PROPUESTA.md`](PROPUESTA.md).
