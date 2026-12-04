"""Genera un informe HTML autocontenido con todas las evidencias."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

from streamflix.reporting.figures import image_to_base64


def _table(frame: pd.DataFrame, index: bool = False) -> str:
    return frame.to_html(
        index=index,
        classes="table",
        border=0,
        escape=True,
        float_format=lambda value: f"{value:,.4f}",
    )


def _image(path: str | Path, caption: str) -> str:
    data = image_to_base64(path)
    return (
        f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(caption)}">'
        f"<figcaption>{html.escape(caption)}</figcaption></figure>"
    )


def _card(label: str, value: str, detail: str = "") -> str:
    return (
        f'<div class="card"><div class="card-label">{html.escape(label)}</div>'
        f'<div class="card-value">{html.escape(value)}</div>'
        f'<div class="card-detail">{html.escape(detail)}</div></div>'
    )


def _pct(value: float, decimals: int = 1) -> str:
    return f"{value:.{decimals}f}%"


def render_report(results: dict, output_path: str | Path, figures_dir: str | Path) -> Path:
    output_path = Path(output_path)
    figures_dir = Path(figures_dir)
    summary = results["data_summary"]
    models = results["models_table"].copy()
    rating_table = results["rating_table"].copy()
    ab = results["ab"]["comparison"]
    survey = results["ab"]["survey"]
    tree_info = results["tree_info"]
    recursive = results["recursive_example"]
    example = results["example_recommendations"]
    ranking = results["ranking_uplift"]["bootstrap"]
    cv_tree = results.get("cv_tree")
    cv_rating = results.get("cv_rating")

    baseline_name = "Actual (popularidad + genero)"
    hybrid_name = "Hibrido (contenido + colaborativo + arbol)"
    baseline_ndcg = float(models.loc[models["modelo"] == baseline_name, "ndcg@10"].iloc[0])
    hybrid_ndcg = float(models.loc[models["modelo"] == hybrid_name, "ndcg@10"].iloc[0])

    model_display = models.rename(
        columns={
            "modelo": "Modelo",
            "precision@5": "Precision@5",
            "recall@10": "Recall@10",
            "ndcg@10": "NDCG@10",
            "map@10": "MAP@10",
            "hit_rate@10": "Hit rate@10",
            "cobertura": "Cobertura",
            "novedad": "Novedad",
            "diversidad": "Diversidad",
            "ms_por_usuario": "ms/usuario",
        }
    )

    rating_display = rating_table.rename(columns={"modelo": "Modelo", "rmse": "RMSE", "mae": "MAE"})

    benchmark_rows = []
    for model_name, values in results["benchmarks"].items():
        benchmark_rows.append(
            {
                "Modelo": model_name,
                "ms por usuario": round(values["ms_por_usuario"], 2),
                "usuarios por lote": values["usuarios_por_lote"],
            }
        )
    benchmark_display = pd.DataFrame(benchmark_rows)

    ab_display = pd.DataFrame(
        [
            {
                "Métrica": label,
                "Sistema actual": ab[key]["actual_medio"],
                "Sistema nuevo": ab[key]["nuevo_medio"],
                "Uplift": ab[key]["uplift_pct"],
                "IC 95%": f"[{ab[key]['bootstrap']['ic_bajo']:.3f}, {ab[key]['bootstrap']['ic_alto']:.3f}]",
                "p-valor": ab[key]["bootstrap"]["p_valor"],
            }
            for key, label in [
                ("satisfaccion", "Satisfacción (1-5)"),
                ("minutos", "Minutos por sesión"),
                ("finalizacion", "Tasa de finalización"),
                ("rating_esperado", "Rating esperado (1-5)"),
            ]
        ]
    )
    ab_display["Uplift"] = ab_display["Uplift"].map(lambda value: f"{value:+.1f}%")

    survey_summary = (
        survey.groupby("sistema")[["csat_1_5", "nps_0_10", "sus_0_100"]]
        .mean()
        .reset_index()
        .rename(
            columns={
                "sistema": "Sistema",
                "csat_1_5": "CSAT (1-5)",
                "nps_0_10": "NPS (0-10)",
                "sus_0_100": "SUS (0-100)",
            }
        )
    )

    importance = pd.DataFrame(
        [{"Variable": key, "Importancia": value} for key, value in tree_info["importance"].items()]
    ).sort_values("Importancia", ascending=False)

    cv_cards = ""
    if cv_tree:
        cv_cards = "".join(
            [
                _card(
                    "Accuracy del árbol (5-fold)",
                    f"{cv_tree['accuracy_mean']:.3f} ± {cv_tree['accuracy_std']:.3f}",
                    "KFold sobre interacciones",
                ),
                _card(
                    "F1 del árbol (5-fold)",
                    f"{cv_tree['f1_mean']:.3f} ± {cv_tree['f1_std']:.3f}",
                    "Clasificación gusta / no gusta",
                ),
                _card(
                    "ROC-AUC del árbol (5-fold)",
                    f"{cv_tree['roc_auc_mean']:.3f} ± {cv_tree['roc_auc_std']:.3f}",
                    "Capacidad de discriminación",
                ),
            ]
        )
    if cv_rating:
        cv_cards += _card(
            "RMSE de SVD (5-fold)",
            f"{cv_rating['rmse_mean']:.3f} ± {cv_rating['rmse_std']:.3f}",
            "Predicción de ratings",
        )

    cv_folds_html = ""
    if cv_tree:
        cv_folds_html = _table(
            pd.DataFrame(cv_tree["folds"]).rename(
                columns={
                    "fold": "Fold",
                    "interacciones_validacion": "Interacciones validación",
                    "accuracy": "Accuracy",
                    "precision": "Precision",
                    "recall": "Recall",
                    "f1": "F1",
                    "roc_auc": "ROC-AUC",
                }
            )
        )
    cv_rating_html = ""
    if cv_rating:
        cv_rating_html = _table(
            pd.DataFrame(cv_rating["folds"]).rename(
                columns={"fold": "Fold", "rmse": "RMSE", "mae": "MAE", "n_validacion": "Validación"}
            )
        )

    eda_figures = results["eda"]["figures"]
    figure_captions = {
        "ratings": "Distribución de ratings y porcentaje de película vista.",
        "genres": "Rating medio por género; los nichos mejor valorados son una señal de personalización.",
        "correlations": "Correlaciones entre rating, finalización, tiempo visto y atributos de la película.",
        "activity": "Cola larga de actividad y concentración del consumo (Gini).",
        "cooccurrence": "Co-ocurrencia de géneros en el catálogo.",
        "trend": "Evolución mensual del consumo y de la satisfacción.",
        "segments": "Clusters descubiertos por IA frente a los segmentos latentes reales.",
    }
    eda_html = "".join(
        _image(path, figure_captions.get(key, key)) for key, path in eda_figures.items() if Path(path).exists()
    )

    model_html = _image(results["figures"]["models"], "Comparación de modelos por NDCG@10 y Recall@10.")
    importance_html = _image(results["figures"]["importance"], "Importancia relativa de las variables del árbol.")
    tree_html = _image(results["figures"]["tree"], "Primeros niveles del árbol de decisión entrenado.")
    ab_html = _image(results["figures"]["ab"], "Comparación del sistema actual frente al sistema nuevo.")

    example_hybrid = example[example["sistema"] == hybrid_name].drop(columns=["sistema", "movie_id"])
    example_hybrid = example_hybrid.rename(
        columns={
            "orden": "#",
            "pelicula": "Película",
            "generos": "Géneros",
            "anio": "Año",
            "score": "Score",
            "explicacion": "Camino de explicación",
        }
    )

    me = results["data_summary"]
    split = results["split"]
    recursive_pre = html.escape(recursive["tree_text"])
    explanation_text = " > ".join(recursive["explanation"]) if recursive["explanation"] else "No disponible"

    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>StreamFlix · Informe del sistema de recomendación</title>
<style>
:root {{ --red:#E50914; --dark:#141414; --gray:#6b6b6b; --line:#e6e6e6; --soft:#fafafa; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       color:#1f1f1f; background:#fff; line-height:1.65; }}
.hero {{ background: radial-gradient(circle at 20% 20%, #2a0a0c 0%, #141414 55%, #000 100%);
         color:#fff; padding:64px 8vw 52px; }}
.hero .tag {{ display:inline-block; border:1px solid rgba(255,255,255,.35); border-radius:999px;
              padding:4px 12px; font-size:12px; letter-spacing:.08em; text-transform:uppercase; color:#f3c6c8; }}
.hero h1 {{ font-size:44px; line-height:1.1; margin:18px 0 10px; max-width:900px; }}
.hero h1 span {{ color:var(--red); }}
.hero p {{ max-width:820px; color:#d7d7d7; font-size:17px; }}
.hero .meta {{ margin-top:26px; display:flex; flex-wrap:wrap; gap:26px; font-size:13px; color:#bfbfbf; }}
.container {{ max-width:1180px; margin:0 auto; padding:0 32px 80px; }}
section {{ margin-top:56px; }}
h2 {{ font-size:27px; margin:0 0 8px; border-left:6px solid var(--red); padding-left:14px; }}
h3 {{ font-size:19px; margin:28px 0 8px; }}
p {{ margin:10px 0; }}
.lead {{ font-size:17px; color:#3a3a3a; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:16px; margin:22px 0; }}
.card {{ background:var(--soft); border:1px solid var(--line); border-radius:12px; padding:18px 20px; }}
.card-label {{ font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--gray); }}
.card-value {{ font-size:27px; font-weight:750; margin:6px 0 2px; color:var(--dark); }}
.card-detail {{ font-size:12px; color:var(--gray); }}
.table {{ width:100%; border-collapse:collapse; font-size:13.5px; margin:16px 0 8px; }}
.table th {{ background:#f2f2f2; text-align:left; padding:9px 10px; border-bottom:2px solid #ddd; }}
.table td {{ padding:8px 10px; border-bottom:1px solid var(--line); vertical-align:top; }}
.table tr:nth-child(even) td {{ background:#fbfbfb; }}
.note {{ background:#fff5f5; border:1px solid #ffd5d7; border-left:5px solid var(--red);
         padding:14px 18px; border-radius:8px; margin:18px 0; font-size:14px; }}
.callout {{ background:#f7f9fc; border:1px solid #dce6f2; padding:14px 18px; border-radius:8px; font-size:14px; }}
figure {{ margin:22px 0; }}
figure img {{ width:100%; height:auto; border:1px solid var(--line); border-radius:10px; }}
figcaption {{ font-size:12.5px; color:var(--gray); margin-top:6px; }}
.gallery {{ display:grid; grid-template-columns:1fr 1fr; gap:8px 22px; }}
@media (max-width: 860px) {{ .gallery {{ grid-template-columns:1fr; }} .hero h1 {{ font-size:32px; }} }}
pre.tree {{ background:#101010; color:#d7ffd7; padding:18px; border-radius:10px; overflow:auto;
           font-size:12px; line-height:1.45; max-height:430px; }}
ul.tight li {{ margin:5px 0; }}
.pill {{ display:inline-block; background:#ffe8e9; color:#a1070f; border-radius:999px;
         padding:2px 10px; font-size:12px; font-weight:600; margin-right:6px; }}
.two-col {{ display:grid; grid-template-columns:1fr 1fr; gap:26px; }}
@media (max-width: 860px) {{ .two-col {{ grid-template-columns:1fr; }} }}
a {{ color:#b00710; }}
footer {{ border-top:1px solid var(--line); margin-top:50px; padding-top:18px; font-size:12px; color:var(--gray); }}
</style>
</head>
<body>
<div class="hero">
  <span class="tag">Propuesta técnica · Prototipo funcional</span>
  <h1>StreamFlix: recomendaciones <span>personalizadas</span> con IA, árboles de decisión y recursividad</h1>
  <p>Informe de resultados del sistema que analiza el historial de visualización, descubre patrones de consumo
  y recomienda películas con un modelo híbrido validado sobre un conjunto de datos reproducible de
  {me['usuarios']:,} usuarios y {me['peliculas']:,} películas.</p>
  <div class="meta">
    <span><strong>Dataset:</strong> sintético reproducible (seed {results['config'].seed})</span>
    <span><strong>Interacciones:</strong> {me['interacciones']:,}</span>
    <span><strong>Modelos:</strong> 6 comparados</span>
    <span><strong>Objetivo:</strong> {_pct(100 * (hybrid_ndcg / baseline_ndcg - 1), 1)} más NDCG@10</span>
  </div>
</div>

<div class="container">

<section>
  <h2>1. Resumen ejecutivo</h2>
  <p class="lead">StreamFlix supera los 15 millones de suscriptores y su sistema actual —géneros populares y rankings
  generales— no distingue entre usuarios con gustos distintos. Este prototipo demuestra que un enfoque híbrido,
  entrenado con el comportamiento pasado, mejora la relevancia de las recomendaciones, la satisfacción esperada y el
  tiempo de visualización.</p>
  <div class="grid">
    {_card("Usuarios simulados", f"{me['usuarios']:,}", "Base de demostración")}
    {_card("Películas en catálogo", f"{me['peliculas']:,}", f"{me['generos']} géneros")}
    {_card("Interacciones", f"{me['interacciones']:,}", f"Densidad {me['densidad_pct']:.2f}%")}
    {_card("NDCG@10 híbrido", f"{hybrid_ndcg:.3f}", f"Actual: {baseline_ndcg:.3f}")}
    {_card("Mejora NDCG@10", f"{_pct(100 * (hybrid_ndcg / baseline_ndcg - 1), 1)}", f"Δ NDCG IC 95%: [{ranking['ic_bajo']:.4f}, {ranking['ic_alto']:.4f}]")}
    {_card("Satisfacción simulada", f"{ab['satisfaccion']['nuevo_medio']:.2f} / 5", f"Actual: {ab['satisfaccion']['actual_medio']:.2f}")}
    {_card("Minutos por sesión", f"{ab['minutos']['nuevo_medio']:.0f}", f"{ab['minutos']['uplift_pct']:+.1f}% vs actual")}
    {_card("Cobertura de catálogo", f"{_pct(100 * float(models.loc[models['modelo'] == hybrid_name, 'cobertura'].iloc[0]))}", "Películas distintas recomendadas")}
  </div>
  <p>El sistema combina cuatro señales complementarias: similitud entre usuarios, características de las películas,
  factores latentes y un árbol de decisión CART que decide si una película gustará. La selección final se realiza
  sobre un árbol de recomendación recorrido con funciones recursivas, lo que además permite explicar cada sugerencia.</p>
  <div class="callout"><strong>Alcance:</strong> los datos son ficticios y el A/B es una simulación contrafactual
  declarada. Los resultados demuestran factibilidad técnica y metodológica; no sustituyen una prueba real en producción.</div>
</section>

<section>
  <h2>2. Descripción de los datos disponibles</h2>
  <p>El dataset se genera con una semilla fija y contiene cuatro tablas. Todos los ítems son ficticios, pero la
  estructura imita un sistema real de streaming. El generador conserva los <em>factores latentes</em> (gusto real por
  género, sensibilidad a la calidad y sesgo hacia lo popular) en un archivo aparte que <strong>nunca se usa para
  entrenar</strong>: solo valida que los modelos recuperan los patrones y alimenta la simulación A/B.</p>
  <h3>Diccionario de datos</h3>
  {_table(pd.DataFrame([
      {"Tabla": "usuarios", "Campo": "user_id, country, plan, signup_date, age, activity_level", "Tipo": "entero, texto, fecha", "Uso": "Segmentación y cold-start"},
      {"Tabla": "películas", "Campo": "movie_id, title, year, genres, director, main_cast, duration_min, language, maturity, quality, popularity", "Tipo": "entero, texto, numérico", "Uso": "Características de contenido"},
      {"Tabla": "interacciones", "Campo": "user_id, movie_id, timestamp, rating (1-5), completion_pct, minutes_watched, device", "Tipo": "entero, fecha, float", "Uso": "Entrenamiento y evaluación"},
      {"Tabla": "encuestas", "Campo": "p1..p5 Likert, csat_1_5, nps_0_10, sus_0_100", "Tipo": "entero, float", "Uso": "Medición de satisfacción"},
  ]))}
  <div class="grid">
    {_card("Registros de interacción", f"{me['interacciones']:,}", f"{split['train']:,} train / {split['test']:,} test")}
    {_card("Rating medio", f"{me['rating_medio']:.2f}", f"Desviación {me['rating_std']:.2f}")}
    {_card("Finalización media", f"{_pct(100 * me['completion_media'])}", "Porcentaje visto")}
    {_card("Periodo", f"{me['fecha_inicio']} a {me['fecha_fin']}", "Datos históricos")}
  </div>
  <p><strong>Tipos de datos:</strong> tabulares estructurados (CSV), numéricos continuos (rating, duración, minutos),
  categóricos (género, plan, país, dispositivo), temporales (timestamp, fecha de alta) y de texto corto (título,
  director, reparto). No se requieren imágenes ni audio. La carga de <strong>MovieLens ml-latest-small</strong> queda
  disponible como validación externa opcional (10M ratings reales), sin cambiar el esquema.</p>
  <p><strong>Escalabilidad a 15M de suscriptores:</strong> el mismo esquema se mantiene; cambian el volumen
  (miles de millones de interacciones), el procesamiento (batch + streaming) y la infraestructura, dimensionada en la
  sección 9 y en <code>docs/ARQUITECTURA.md</code>.</p>
</section>

<section>
  <h2>3. Patrones y correlaciones en el comportamiento</h2>
  <p>El EDA confirma que el consumo no es aleatorio: hay nichos, concentración de audiencia y correlaciones
  explotables por un recomendador.</p>
  <div class="grid">
    {_card("Gini de actividad", f"{results['eda']['findings']['concentracion']['gini_actividad']:.2f}", f"Top 10% concentra {_pct(100 * results['eda']['findings']['concentracion']['top_10_pct_consumo'])}")}
    {_card("Rating vs finalización", f"r = {results['eda']['findings']['correlaciones']['rating_completion']:.2f}", "Quien disfruta, termina la película")}
    {_card("Género mejor valorado", str(results['eda']['findings']['genero_mejor_valorado']['genero']), f"Media {results['eda']['findings']['genero_mejor_valorado']['rating_medio']:.2f}")}
    {_card("Segmentos recuperados", f"ARI {results['eda']['findings']['segmentos']['ari']:.2f}", f"{results['eda']['findings']['segmentos']['n_clusters']} clusters, silueta {results['eda']['findings']['segmentos']['silhouette']:.2f}")}
  </div>
  <p>Los hallazgos principales son: (a) la audiencia sigue una <strong>cola larga</strong>, con un pequeño grupo de
  usuarios muy activos; (b) el rating correlaciona con la finalización y con el tiempo visto, por lo que la
  satisfacción y el consumo son señales coherentes; (c) existen <strong>nichos de género</strong> con valoraciones
  distintas; y (d) KMeans sobre la afinidad observada recupera los segmentos latentes con un ARI de
  {results['eda']['findings']['segmentos']['ari']:.2f}, evidencia de que el historial contiene señal suficiente para
  personalizar sin conocer los gustos reales.</p>
  <div class="gallery">{eda_html}</div>
</section>

<section>
  <h2>4. Análisis de preferencias y modelos de IA</h2>
  <p>Se construyen seis modelos sobre la misma partición temporal. El perfil de cada usuario combina su rating
  centrado por género y director, su actividad y un vector TF-IDF ponderado de las películas que ha valorado.</p>
  <ul class="tight">
    <li><strong>Actual (línea base):</strong> popularidad global más género más visto, equivalente al sistema vigente.</li>
    <li><strong>Contenido:</strong> similitud coseno entre el perfil TF-IDF del usuario y los atributos de cada película (género, década, director, idioma).</li>
    <li><strong>Colaborativo:</strong> KNN usuario-usuario sobre ratings centrados, con vecinos ponderados por similitud coseno.</li>
    <li><strong>SVD:</strong> factorización de matrices para estimar ratings y capturar gustos latentes.</li>
    <li><strong>Árbol CART:</strong> clasifica si una película gustará (rating ≥ 4) a partir de 10 características del par usuario-película.</li>
    <li><strong>Híbrido:</strong> mezcla normalizada de contenido, colaborativo y SVD, reordenada por el árbol y seleccionada con el recorrido recursivo.</li>
  </ul>
  <h3>Rendimiento en predicción de películas</h3>
  {_table(model_display)}
  <p>El NDCG@10 mide si lo relevante aparece arriba; el recall, cuánto del interés real se recupera; cobertura, novedad
  y diversidad controlan que el modelo no se limite a repetir éxitos populares.</p>
  {model_html}
  <h3>Predicción de ratings</h3>
  {_table(rating_display)}
  <h3>Validación cruzada</h3>
  <div class="grid">{cv_cards}</div>
  <div class="two-col">
    <div>
      <h3>Árbol: KFold sobre interacciones</h3>
      {cv_folds_html}
    </div>
    <div>
      <h3>SVD: KFold sobre interacciones</h3>
      {cv_rating_html}
      <p class="callout">Cada fold deja fuera las interacciones de validación, por lo que las features del par
      no contienen su propia etiqueta. El árbol se entrena además con un tramo temporal anterior a sus etiquetas.
      Así se evita fuga de información y se mide generalización sobre interacciones no vistas.</p>
    </div>
  </div>
  <h3>Tiempo de inferencia</h3>
  {_table(benchmark_display)}
</section>

<section>
  <h2>5. Árbol de decisión: ¿qué película recomendar?</h2>
  <p>El árbol CART se entrena con {tree_info['training_rows']:,} pares usuario-película y una tasa de positivos de
  {_pct(100 * tree_info['positive_rate'])}. Alcanzó una profundidad de {tree_info['learned_depth']} niveles y
  {tree_info['leaves']} hojas, con poda por <code>ccp_alpha</code> para controlar el sobreajuste.</p>
  <div class="grid">
    {_card("Variables", "10", "Afinidad, calidad, popularidad, año, duración...")}
    {_card("Profundidad aprendida", str(tree_info['learned_depth']), f"Límite configurado: {tree_info['max_depth_param']}")}
    {_card("Hojas", str(tree_info['leaves']), "Reglas interpretables")}
    {_card("Uso en producción", "Re-ranking", "Puntúa los 150 mejores candidatos")}
  </div>
  <div class="two-col">
    <div>{tree_html}</div>
    <div>{importance_html}</div>
  </div>
  <h3>Variables más influyentes</h3>
  {_table(importance)}
</section>

<section>
  <h2>6. Funciones recursivas sobre la estructura de recomendaciones</h2>
  <p>La recomendación se organiza como un árbol <strong>usuario → género → década → película</strong>. La recursividad
  no es un adorno: se usa para construir, podar, recorrer, combinar y explicar la estructura.</p>
  <ul class="tight">
    <li><code>build_recommendation_tree</code>: construye las ramas de gusto y candidatos.</li>
    <li><code>prune_tree</code>: elimina recursivamente ramas por debajo del umbral de score.</li>
    <li><code>flatten_recursive</code>: extrae las hojas (películas) recorriendo el árbol.</li>
    <li><code>top_k_recursive</code>: top-k con divide y vencerás sobre las hojas.</li>
    <li><code>explain_recursive</code>: devuelve el camino que justifica la recomendación.</li>
    <li><code>count_nodes</code>, <code>tree_depth</code>, <code>tree_to_text</code>: métricas y visualización recursivas.</li>
  </ul>
  <div class="grid">
    {_card("Nodos del ejemplo", str(recursive['nodes']), f"Profundidad {recursive['depth']}")}
    {_card("Usuario demostración", str(recursive['user_id']), "Recomendación explicada")}
    {_card("Camino de explicación", "Disponible", explanation_text[:70])}
  </div>
  <h3>Árbol generado para el usuario {recursive['user_id']}</h3>
  <pre class="tree">{recursive_pre}</pre>
  <h3>Top-5 seleccionado recursivamente</h3>
  {_table(pd.DataFrame(recursive['top']).rename(columns={'title': 'Película', 'score': 'Score'}))}
</section>

<section>
  <h2>7. Comparación con el sistema actual</h2>
  <p>Se simulan {results['ab']['n_usuarios']} usuarios y una sesión de recomendación por usuario con cada sistema.
  La relevancia se calcula con los factores latentes del generador (contrafactual conocido) y se traduce a
  satisfacción y minutos vistos con fórmulas declaradas. Es una simulación, no un experimento de campo.</p>
  {_table(ab_display)}
  {ab_html}
  <h3>Satisfacción medida con encuestas</h3>
  <p>El prototipo genera respuestas simuladas de encuesta (Likert de 5 puntos, CSAT, NPS y SUS) y deja los
  instrumentos listos para recolectar datos reales. En el escenario simulado, el sistema nuevo mejora la satisfacción
  en <strong>{ab['satisfaccion']['uplift_pct']:+.1f}%</strong> y el tiempo de visualización en
  <strong>{ab['minutos']['uplift_pct']:+.1f}%</strong>.</p>
  {_table(survey_summary)}
  <div class="note"><strong>Supuestos de la simulación:</strong> la finalización depende de la relevancia
  (0,10 + 0,80 × relevancia); la satisfacción combina 80% relevancia y 20% diversidad; los minutos son duración ×
  finalización. El test estadístico es bootstrap pareado con {results['config'].bootstrap_samples:,} remuestreos.
  Los intervalos de confianza y el p-valor se reportan para no sobreinterpretar una única corrida.</div>
</section>

<section>
  <h2>8. Casos de éxito en otras plataformas</h2>
  <p>La recomendación personalizada es una palanca probada en la industria. Estas cifras provienen de fuentes
  públicas y se citan textualmente en la documentación.</p>
  {_table(pd.DataFrame([
      {"Plataforma": "Netflix", "Resultado": "≈80% de las horas vistas se influyen por recomendaciones; valor estimado >US$1.000M/año", "Fuente": "Gomez-Uribe & Hunt, ACM TMIS (2015)"},
      {"Plataforma": "YouTube", "Resultado": "≈70% del tiempo de visualización proviene de recomendaciones", "Fuente": "Neal Mohan, CES 2018 (Quartz)"},
      {"Plataforma": "Amazon", "Resultado": "≈35% de las compras se originan en recomendaciones", "Fuente": "McKinsey & Company (2013)"},
      {"Plataforma": "Spotify", "Resultado": "Discover Weekly superó 100.000M de reproducciones en 10 años y genera >56M de nuevos descubrimientos de artistas por semana", "Fuente": "Spotify Newsroom (2025)"},
      {"Plataforma": "Disney+", "Resultado": "Personalización del orden de contenido y recomendaciones por perfil para reducir la fricción de descubrimiento", "Fuente": "Disney / casos de industria"},
  ], columns=["Plataforma", "Resultado", "Fuente"]))}
  <p>El patrón común: menos búsqueda manual, más descubrimiento, mayor retención y mejor uso del catálogo. StreamFlix
  puede capturar la misma palanca con el diseño propuesto.</p>
</section>

<section>
  <h2>9. Infraestructura y costos estimados</h2>
  <p>Para 15M de suscriptores se propone una arquitectura desacoplada: ingesta de eventos → lago de datos →
  feature store → entrenamiento batch → serving de baja latencia → monitoreo y experimentación. El detalle y el
  sizing están en <code>docs/ARQUITECTURA.md</code>.</p>
  {_table(pd.DataFrame([
      {"Componente": "Ingesta de eventos (Kafka/MSK)", "Función": "Historial, clics, reproducción", "USD/mes": "1.500 – 3.000"},
      {"Componente": "Data lake (S3)", "Función": "Interacciones crudas y features", "USD/mes": "2.000 – 4.000"},
      {"Componente": "Warehouse (BigQuery/Snowflake)", "Función": "SQL analítico y entrenamiento", "USD/mes": "4.000 – 8.000"},
      {"Componente": "Feature store (Redis/Feast)", "Función": "Features online/offline", "USD/mes": "1.500 – 2.500"},
      {"Componente": "Entrenamiento (batch/GPU)", "Función": "Reentrenamiento semanal", "USD/mes": "2.000 – 5.000"},
      {"Componente": "Serving (Kubernetes)", "Función": "API de recomendaciones p99 < 150 ms", "USD/mes": "3.000 – 6.000"},
      {"Componente": "Observabilidad", "Función": "Métricas, logs, alertas, drift", "USD/mes": "1.000 – 2.000"},
      {"Componente": "Equipo (4-6 FTE)", "Función": "ML, datos, SRE, producto", "USD/mes": "40.000 – 80.000"},
  ], columns=["Componente", "Función", "USD/mes"]))}
  <div class="grid">
    {_card("Infraestructura", "US$ 15k – 30k / mes", "Cloud, sin CDN de video")}
    {_card("Operación total", "US$ 55k – 110k / mes", "Incluye equipo")}
    {_card("Implementación inicial", "US$ 350k – 650k", "6-9 meses, una vez")}
    {_card("Retorno esperado", "Reducción de churn", "A validar con A/B real")}
  </div>
  <div class="note">Estimaciones paramétricas en USD, con supuestos de 3,5M usuarios activos diarios, 8M sesiones/día,
  ~20 solicitudes de recomendación por sesión, catálogo de 50k títulos y 100 TB de datos históricos. No son una
  cotización: sirven para evaluar orden de magnitud. El detalle y los supuestos están en
  <code>docs/INFRAESTRUCTURA_COSTOS.md</code>.</div>
</section>

<section>
  <h2>10. Reproducibilidad y entregables</h2>
  <p>Todo el informe se regenera con un comando, usando una semilla fija. Los resultados son deterministas salvo
  variaciones menores de paralelismo numérico.</p>
  <pre class="tree">python -m venv .venv
.\\.venv\\Scripts\\activate
pip install -r requirements.txt
python -m streamflix all
python -m streamflix recommend --user {recursive['user_id']}</pre>
  <ul class="tight">
    <li><code>reports/informe.html</code>: este documento autocontenido.</li>
    <li><code>reports/metrics.json</code>: todas las métricas y hallazgos en formato máquina.</li>
    <li><code>reports/comparacion_modelos.csv</code>, <code>comparacion_ab.csv</code>, <code>encuestas_simuladas.csv</code>.</li>
    <li><code>docs/PROPUESTA.md</code>: los 11 puntos de la propuesta y sus evidencias.</li>
    <li><code>docs/DATOS.md</code>, <code>docs/ARQUITECTURA.md</code>, <code>docs/INFRAESTRUCTURA_COSTOS.md</code>, <code>docs/ENCUESTAS.md</code>.</li>
    <li><code>tests/</code>: pruebas de recursividad, métricas y ausencia de fuga de datos.</li>
  </ul>
</section>

<section>
  <h2>11. Conclusiones y próximos pasos</h2>
  <p>El prototipo demuestra factibilidad técnica: los patrones son recuperables, el híbrido supera al sistema actual en
  ranking y en las métricas de negocio simuladas, y el árbol de decisión aporta interpretabilidad. La recursividad
  estructura y explica las recomendaciones sin sacrificar rendimiento.</p>
  <p><strong>Próximos pasos recomendados:</strong> (1) validar con MovieLens y con una muestra real anonimizada;
  (2) ejecutar un A/B test en producción con métricas de retención y tiempo de sesión; (3) incorporar feedback
  explícito (pulgar arriba/abajo) y diversidad controlada; (4) monitorear drift y reentrenar semanalmente;
  (5) revisar privacidad, consentimiento y explicabilidad regulatoria.</p>
</section>

<section>
  <h2>Anexo · Ejemplo de recomendaciones</h2>
  <p>Usuario {recursive['user_id']} con el sistema híbrido. La columna de explicación muestra el camino recursivo
  usuario → género → década → película.</p>
  {_table(example_hybrid)}
</section>

<footer>
  StreamFlix Recommender · Informe generado automáticamente por el prototipo · Datos ficticios con semilla fija ·
  Las cifras de costos son estimaciones y los resultados de A/B son una simulación declarada.
</footer>
</div>
</body>
</html>"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
