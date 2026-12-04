/* ==========================================================================
   StreamFlix Lab — aplicación interactiva
   --------------------------------------------------------------------------
   La app carga el catálogo y el motor exportados desde el prototipo Python.
   El visitante califica películas; el navegador construye su perfil y combina
   contenido, usuarios similares, factores SVD y un árbol CART exportado.
   ========================================================================== */

(function () {
  "use strict";

  /* ======================================================================
     Constantes y estado
     ====================================================================== */

  const STORAGE_KEY = "streamflix.lab.state.v2";
  const SESSION_KEY = "streamflix.lab.onboarded.v1";
  const PAGE_SIZE = 18;

  const FEATURE_LABELS = {
    afinidad_genero: "Afinidad de género",
    coincidencia_generos_top: "Coincidencia con tus géneros",
    rating_medio_pelicula: "Rating medio de la película",
    log_ratings_pelicula: "Volumen de valoraciones",
    popularidad_pelicula: "Popularidad",
    distancia_anio: "Distancia de década",
    distancia_duracion: "Distancia de duración",
    afinidad_director: "Afinidad de director",
    rating_medio_usuario: "Tu rating medio",
    log_ratings_usuario: "Tu actividad",
  };

  const MODEL_SHORT = [
    ["Hibrido", "Híbrido"],
    ["Colaborativo", "Usuarios similares"],
    ["SVD", "SVD"],
    ["Arbol", "Árbol CART"],
    ["Actual", "Sistema actual"],
  ];

  const state = {
    catalog: [],
    byId: new Map(),
    engine: null,
    genreLabel: {},
    personas: new Map(),
    store: {
      active: "me",
      ratings: { me: {}, incognito: {} },
      list: { me: [], incognito: [] },
      seeded: [],
    },
    profile: null,
    personalized: false,
    ratingCount: 0,
    neighbors: [],
    entries: [],
    entryById: new Map(),
    ordered: [],
    scoreRange: { top: 1, low: 0 },
    rows: [],
    tree: null,
    heroId: null,
    currentMovie: null,
    activeGenre: "Todos",
    catalogLimit: PAGE_SIZE,
    searchQuery: "",
    lastLatency: 0,
    playerTimer: null,
    toastTimer: null,
    searchTimer: null,
    lastFocus: null,
  };

  const dom = {
    topbar: document.getElementById("topbar"),
    mainNav: document.getElementById("mainNav"),
    menuBtn: document.getElementById("menuBtn"),
    searchToggle: document.getElementById("searchToggle"),
    searchField: document.getElementById("searchField"),
    searchInput: document.getElementById("searchInput"),
    searchClose: document.getElementById("searchClose"),
    profileBtn: document.getElementById("profileBtn"),
    profileAvatar: document.getElementById("profileAvatar"),
    profileName: document.getElementById("profileName"),
    profileMenu: document.getElementById("profileMenu"),
    scrollProgress: document.getElementById("scrollProgress"),
    heroBackdrop: document.getElementById("heroBackdrop"),
    heroKicker: document.getElementById("heroKicker"),
    heroTitle: document.getElementById("heroTitle"),
    heroMeta: document.getElementById("heroMeta"),
    heroSynopsis: document.getElementById("heroSynopsis"),
    heroReason: document.getElementById("heroReason"),
    heroPlay: document.getElementById("heroPlay"),
    heroInfo: document.getElementById("heroInfo"),
    heroList: document.getElementById("heroList"),
    tasteGenres: document.getElementById("tasteGenres"),
    tasteSummary: document.getElementById("tasteSummary"),
    tasteStats: document.getElementById("tasteStats"),
    calibrateBtn: document.getElementById("calibrateBtn"),
    coldstart: document.getElementById("coldstart"),
    coldstartBtn: document.getElementById("coldstartBtn"),
    rows: document.getElementById("rows"),
    searchSection: document.getElementById("buscar"),
    searchTitle: document.getElementById("searchTitle"),
    searchCount: document.getElementById("searchCount"),
    searchGrid: document.getElementById("searchGrid"),
    genreChips: document.getElementById("genreChips"),
    catalogGrid: document.getElementById("catalogGrid"),
    loadMore: document.getElementById("loadMore"),
    myListGrid: document.getElementById("myListGrid"),
    myListEmpty: document.getElementById("myListEmpty"),
    liveStats: document.getElementById("liveStats"),
    importanceBars: document.getElementById("importanceBars"),
    treePreview: document.getElementById("treePreview"),
    openTree: document.getElementById("openTree"),
    modelBars: document.getElementById("modelBars"),
    cvStats: document.getElementById("cvStats"),
    abStats: document.getElementById("abStats"),
    datasetStats: document.getElementById("datasetStats"),
    movieModal: document.getElementById("movieModal"),
    modalArt: document.getElementById("modalArt"),
    modalKicker: document.getElementById("modalKicker"),
    modalTitle: document.getElementById("modalTitle"),
    modalMeta: document.getElementById("modalMeta"),
    modalSynopsis: document.getElementById("modalSynopsis"),
    modalReason: document.getElementById("modalReason"),
    modalPath: document.getElementById("modalPath"),
    modalScores: document.getElementById("modalScores"),
    modalRatingLabel: document.getElementById("modalRatingLabel"),
    modalStars: document.getElementById("modalStars"),
    modalPlay: document.getElementById("modalPlay"),
    modalList: document.getElementById("modalList"),
    modalTree: document.getElementById("modalTree"),
    modalFoot: document.getElementById("modalFoot"),
    onboarding: document.getElementById("onboarding"),
    onboardingCount: document.getElementById("onboardingCount"),
    onboardingHint: document.getElementById("onboardingHint"),
    onboardingBar: document.getElementById("onboardingBar"),
    onboardingGrid: document.getElementById("onboardingGrid"),
    onboardingDone: document.getElementById("onboardingDone"),
    onboardingSkip: document.getElementById("onboardingSkip"),
    sampleChips: document.getElementById("sampleChips"),
    treeModal: document.getElementById("treeModal"),
    fullTree: document.getElementById("fullTree"),
    treePath: document.getElementById("treePath"),
    player: document.getElementById("player"),
    playerBackdrop: document.getElementById("playerBackdrop"),
    playerTitle: document.getElementById("playerTitle"),
    playerMeta: document.getElementById("playerMeta"),
    playerBar: document.getElementById("playerBar"),
    playerTime: document.getElementById("playerTime"),
    toast: document.getElementById("toast"),
    loading: document.getElementById("loading"),
    year: document.getElementById("year"),
  };

  /* ======================================================================
     Utilidades
     ====================================================================== */

  function esc(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  const numFmt = new Intl.NumberFormat("es-ES");
  const decFmt = new Intl.NumberFormat("es-ES", {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });
  const twoFmt = new Intl.NumberFormat("es-ES", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });

  function fmtInt(value) {
    return numFmt.format(Math.round(Number(value) || 0));
  }

  function fmt(value, digits) {
    const number = Number(value) || 0;
    if (digits === 1) return decFmt.format(number);
    if (digits === 2) return twoFmt.format(number);
    if (digits === 3) {
      return new Intl.NumberFormat("es-ES", {
        minimumFractionDigits: 3,
        maximumFractionDigits: 3,
      }).format(number);
    }
    if (digits === 4) {
      return new Intl.NumberFormat("es-ES", {
        minimumFractionDigits: 4,
        maximumFractionDigits: 4,
      }).format(number);
    }
    return numFmt.format(number);
  }

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
  }

  function slug(text) {
    return String(text || "")
      .toLowerCase()
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "");
  }

  function genreLabel(key) {
    return state.genreLabel[key] || key;
  }

  function decadeOf(year) {
    return Math.floor(Number(year) / 10) * 10;
  }

  function dot(a, b) {
    let total = 0;
    const size = Math.min(a.length, b.length);
    for (let i = 0; i < size; i += 1) total += a[i] * b[i];
    return total;
  }

  function cosine(a, b) {
    let product = 0;
    let na = 0;
    let nb = 0;
    for (const key in a) {
      const av = a[key];
      na += av * av;
      const bv = b[key];
      if (bv) product += av * bv;
    }
    for (const key in b) {
      const bv = b[key];
      nb += bv * bv;
    }
    const denominator = Math.sqrt(na) * Math.sqrt(nb);
    return denominator > 1e-12 ? product / denominator : 0;
  }

  function cap(text) {
    return text ? text.charAt(0).toUpperCase() + text.slice(1) : text;
  }

  /* ======================================================================
     Persistencia
     ====================================================================== */

  function sanitizeRatings(raw) {
    const result = {};
    if (!raw || typeof raw !== "object") return result;
    for (const [key, value] of Object.entries(raw)) {
      const id = Number(key);
      const rating = Number(value);
      if (Number.isFinite(id) && rating >= 1 && rating <= 5) {
        result[id] = Math.round(rating);
      }
    }
    return result;
  }

  function loadStore() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object") return;
      if (typeof parsed.active === "string") state.store.active = parsed.active;
      if (parsed.ratings && typeof parsed.ratings === "object") {
        for (const [key, value] of Object.entries(parsed.ratings)) {
          state.store.ratings[key] = sanitizeRatings(value);
        }
      }
      if (parsed.list && typeof parsed.list === "object") {
        for (const [key, value] of Object.entries(parsed.list)) {
          if (Array.isArray(value)) {
            state.store.list[key] = value.map(Number).filter(Number.isFinite);
          }
        }
      }
      if (Array.isArray(parsed.seeded)) {
        state.store.seeded = parsed.seeded.map(String);
      }
    } catch (error) {
      /* Almacenamiento no disponible o JSON corrupto: se empieza limpio. */
    }
    if (!state.store.ratings.me) state.store.ratings.me = {};
    if (!state.store.list.me) state.store.list.me = [];
    if (!state.store.ratings.incognito) state.store.ratings.incognito = {};
    if (!state.store.list.incognito) state.store.list.incognito = [];
  }

  function saveStore() {
    try {
      const ratings = {};
      const list = {};
      for (const [key, value] of Object.entries(state.store.ratings)) {
        if (key !== "incognito") ratings[key] = value;
      }
      for (const [key, value] of Object.entries(state.store.list)) {
        if (key !== "incognito") list[key] = value;
      }
      const payload = {
        v: 2,
        active: state.store.active === "incognito" ? "me" : state.store.active,
        ratings,
        list,
        seeded: state.store.seeded,
      };
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch (error) {
      /* Sin persistencia: la sesión sigue funcionando en memoria. */
    }
  }

  function activeRatings() {
    const id = state.store.active;
    if (!state.store.ratings[id]) state.store.ratings[id] = {};
    return state.store.ratings[id];
  }

  function activeList() {
    const id = state.store.active;
    if (!Array.isArray(state.store.list[id])) state.store.list[id] = [];
    return state.store.list[id];
  }

  function personaData(id) {
    return state.personas.get(id) || null;
  }

  function ensureProfileStore(id) {
    if (!state.store.ratings[id]) state.store.ratings[id] = {};
    if (!Array.isArray(state.store.list[id])) state.store.list[id] = [];
    const persona = personaData(id);
    if (persona && !state.store.seeded.includes(id)) {
      for (const item of persona.ratings || []) {
        if (state.byId.has(Number(item.movieId))) {
          state.store.ratings[id][Number(item.movieId)] = clamp(
            Math.round(Number(item.rating)),
            1,
            5
          );
        }
      }
      state.store.seeded.push(id);
      saveStore();
    }
  }

  /* ======================================================================
     Carga de datos
     ====================================================================== */

  async function fetchJson(path) {
    const response = await fetch(path, { cache: "no-cache" });
    if (!response.ok) throw new Error(`No se pudo cargar ${path} (${response.status})`);
    return response.json();
  }

  function prepareCatalog() {
    for (const movie of state.catalog) {
      movie.decade = decadeOf(movie.year);
      movie.vector = {};
      for (const genre of movie.genres) movie.vector[`g:${genre}`] = 1;
      movie.vector[`d:${movie.decade}`] = 0.55;
      movie.vector[`l:${movie.language}`] = 0.25;
      movie.vector[`r:${movie.director}`] = 0.4;
      movie.searchText = slug(
        [
          movie.title,
          movie.originalTitle,
          movie.director,
          movie.cast,
          movie.year,
          movie.language,
          movie.maturity,
          ...(movie.genreLabels || []),
          ...(movie.genres || []),
        ].join(" ")
      );
      state.byId.set(Number(movie.id), movie);
    }
  }

  function prepareEngine() {
    for (const genre of state.engine.dataset.genres) {
      state.genreLabel[genre.key] = genre.label;
    }
    for (const persona of state.engine.personas) {
      state.personas.set(persona.id, persona);
    }
  }

  /* ======================================================================
     Perfil del visitante
     ====================================================================== */

  function buildProfile(ratings) {
    const genres = state.engine.dataset.genres.map((genre) => genre.key);
    const rows = [];
    for (const [key, value] of Object.entries(ratings)) {
      const movie = state.byId.get(Number(key));
      if (!movie) continue;
      const rating = clamp(Number(value), 1, 5);
      rows.push({ movie, rating, norm: (rating - 1) / 4 });
    }
    if (!rows.length) return null;

    const genreSum = {};
    const genreCount = {};
    const decadeSum = {};
    const decadeCount = {};
    const languageSum = {};
    const languageCount = {};
    const directorSum = {};
    const directorCount = {};

    let yearSum = 0;
    let durationSum = 0;
    let ratingSum = 0;

    for (const row of rows) {
      const { movie, norm } = row;
      for (const genre of movie.genres) {
        genreSum[genre] = (genreSum[genre] || 0) + norm;
        genreCount[genre] = (genreCount[genre] || 0) + 1;
      }
      decadeSum[movie.decade] = (decadeSum[movie.decade] || 0) + norm;
      decadeCount[movie.decade] = (decadeCount[movie.decade] || 0) + 1;
      languageSum[movie.language] = (languageSum[movie.language] || 0) + norm;
      languageCount[movie.language] = (languageCount[movie.language] || 0) + 1;
      directorSum[movie.director] = (directorSum[movie.director] || 0) + norm;
      directorCount[movie.director] = (directorCount[movie.director] || 0) + 1;
      yearSum += movie.year;
      durationSum += movie.duration;
      ratingSum += row.rating;
    }

    const genreAffinity = {};
    for (const genre of genres) {
      const count = genreCount[genre] || 0;
      // Suavizado bayesiano: las primeras valoraciones no mueven la afinidad
      // al extremo; sin datos, el prior queda en 0,55.
      genreAffinity[genre] = ((genreSum[genre] || 0) + 1.1) / (count + 2);
    }

    const rankedGenres = genres.slice().sort((a, b) => {
      return (
        genreAffinity[b] - genreAffinity[a] ||
        (genreCount[b] || 0) - (genreCount[a] || 0) ||
        a.localeCompare(b)
      );
    });
    const topGenres = rankedGenres.slice(0, 3);

    const decadeWeight = {};
    for (const [key, count] of Object.entries(decadeCount)) {
      const decade = Number(key);
      decadeWeight[decade] =
        (decadeSum[decade] / count) * (0.4 + 0.6 * Math.min(1, count / 3));
    }
    const topDecades = Object.keys(decadeWeight)
      .map(Number)
      .sort((a, b) => decadeWeight[b] - decadeWeight[a])
      .slice(0, 2);

    const directorAffinity = {};
    for (const [director, count] of Object.entries(directorCount)) {
      directorAffinity[director] = (directorSum[director] + 1.1) / (count + 2);
    }

    const contentVector = {};
    for (const genre of genres) {
      contentVector[`g:${genre}`] = Math.max(
        0.02,
        Math.pow(genreAffinity[genre] || 0.5, 3)
      );
    }
    for (const [key, count] of Object.entries(decadeCount)) {
      const decade = Number(key);
      contentVector[`d:${decade}`] =
        0.55 *
        (decadeSum[decade] / count) *
        (0.4 + 0.6 * Math.min(1, count / 3));
    }
    for (const [key, count] of Object.entries(languageCount)) {
      contentVector[`l:${key}`] =
        0.25 * (languageSum[key] / count) * (0.5 + 0.5 * Math.min(1, count / 3));
    }
    for (const [director, count] of Object.entries(directorCount)) {
      contentVector[`r:${director}`] =
        0.4 * directorAffinity[director] * Math.min(1, 0.45 + count / 4);
    }

    const factors = new Array(state.engine.users[0].factors.length).fill(0);
    let weightSum = 0;
    for (const row of rows) {
      let weight = row.rating - 3;
      if (Math.abs(weight) < 0.05) weight = 0.05;
      for (let i = 0; i < factors.length; i += 1) {
        factors[i] += weight * (row.movie.svd[i] || 0);
      }
      weightSum += Math.abs(weight);
    }
    if (weightSum > 0) {
      for (let i = 0; i < factors.length; i += 1) factors[i] /= weightSum;
    }

    return {
      n: rows.length,
      genres,
      genreAffinity,
      genreCount,
      topGenres,
      topDecades,
      decadeWeight,
      directorAffinity,
      contentVector,
      factors,
      meanRating: ratingSum / rows.length,
      avgYear: yearSum / rows.length,
      avgDuration: durationSum / rows.length,
      avgDecade: decadeOf(yearSum / rows.length),
    };
  }

  function findNeighbors(profile) {
    if (!profile) return { list: [], avgSim: 0 };
    const candidates = [];
    for (const user of state.engine.users) {
      const sim = cosine(profile.factors, user.factors);
      candidates.push({ user, sim });
    }
    candidates.sort((a, b) => b.sim - a.sim);
    const limit = state.engine.model.neighbors || 40;
    const list = candidates.slice(0, limit).map((item) => ({
      user: item.user,
      sim: item.sim,
      weight: Math.max(0, item.sim) ** 2,
    }));
    const avgSim = list.length
      ? Math.max(
          0,
          list.reduce((total, item) => total + item.sim, 0) / list.length
        )
      : 0;
    return { list, avgSim };
  }

  /* ======================================================================
     Árbol CART exportado
     ====================================================================== */

  function treeFeatures(movie, profile) {
    const neutral = 0.5;
    const affinities = movie.genres.map((genre) =>
      profile ? profile.genreAffinity[genre] || neutral : neutral
    );
    const affinity = affinities.reduce((total, value) => total + value, 0) /
      Math.max(1, affinities.length);
    const topMatch = profile
      ? movie.genres.filter((genre) => profile.topGenres.includes(genre)).length /
        Math.max(1, profile.topGenres.length)
      : 0;
    const avgYear = profile ? profile.avgYear : 2010;
    const avgDuration = profile ? profile.avgDuration : 110;
    const directorAffinity = profile
      ? profile.directorAffinity[movie.director] || 0.55
      : 0.55;
    const userMean = profile ? profile.meanRating : state.engine.dataset.ratingMean;
    return [
      affinity,
      topMatch,
      movie.rating,
      Math.log1p(movie.votes),
      movie.popularity,
      Math.abs(movie.decade - decadeOf(avgYear)) / 30,
      Math.abs(movie.duration - avgDuration) / 60,
      directorAffinity,
      userMean,
      Math.log1p(profile ? profile.n : 0),
    ];
  }

  function treeProbability(movie, profile) {
    const tree = state.engine.tree;
    const features = treeFeatures(movie, profile);
    let index = 0;
    let guard = 0;
    while (guard < 200) {
      guard += 1;
      const node = tree.nodes[index];
      if (!node || node.l < 0 || node.f < 0) break;
      index = features[node.f] <= node.t ? node.l : node.r;
    }
    const leaf = tree.nodes[index] || tree.nodes[0];
    return leaf ? leaf.p : 0.5;
  }

  /* ======================================================================
     Motor de recomendación
     ====================================================================== */

  function scorePersonalized(profile, neighbors, ratings) {
    const entries = [];
    const useNeighbors = neighbors.length > 0;
    for (const movie of state.catalog) {
      const content = cosine(profile.contentVector, movie.vector);
      const svd = dot(profile.factors, movie.svd);
      let collaborative = svd;
      if (useNeighbors) {
        let sum = 0;
        let weights = 0;
        for (const neighbor of neighbors) {
          const prediction = dot(neighbor.user.factors, movie.svd);
          sum += neighbor.weight * prediction;
          weights += neighbor.weight;
        }
        if (weights > 1e-9) collaborative = sum / weights;
      }
      const treeRaw = treeProbability(movie, profile);
      entries.push({
        movie,
        content,
        collaborative,
        svd,
        treeRaw,
        rated: Boolean(ratings[movie.id]),
        score: 0,
      });
    }
    normalizeComponents(entries, profile);
    return entries;
  }

  function scoreCold() {
    return state.catalog.map((movie) => {
      const popularity = movie.popularity * 0.62 + (movie.rating / 5) * 0.38;
      return {
        movie,
        content: 0,
        collaborative: 0,
        svd: 0,
        treeRaw: 0,
        rated: false,
        score: popularity,
      };
    });
  }

  function normalizeComponents(entries, profile) {
    const names = ["content", "collaborative", "svd", "treeRaw"];
    const ranges = {};
    for (const name of names) {
      let low = Infinity;
      let high = -Infinity;
      for (const entry of entries) {
        const value = entry[name];
        if (value < low) low = value;
        if (value > high) high = value;
      }
      ranges[name] = { low, high };
    }
    const norm = (value, range) =>
      range.high - range.low < 1e-9
        ? 0.5
        : (value - range.low) / (range.high - range.low);

    const weights = state.engine.model.weights;
    const treeWeight = state.engine.model.treeRerankWeight;

    for (const entry of entries) {
      entry.contentN = norm(entry.content, ranges.content);
      entry.collaborativeN = norm(entry.collaborative, ranges.collaborative);
      entry.svdN = norm(entry.svd, ranges.svd);
      entry.treeN = norm(entry.treeRaw, ranges.treeRaw);
      entry.base =
        weights.content * entry.contentN +
        weights.collaborative * entry.collaborativeN +
        weights.svd * entry.svdN;
      entry.score = entry.base * (1 - treeWeight) + entry.treeN * treeWeight;
    }
  }

  function recompute() {
    const started = performance.now();
    const ratings = activeRatings();
    const profile = buildProfile(ratings);
    const personalized = Boolean(profile && profile.n >= 3);
    let neighbors = { list: [], avgSim: 0 };
    let entries;

    if (personalized) {
      neighbors = findNeighbors(profile);
      entries = scorePersonalized(profile, neighbors.list, ratings);
    } else {
      entries = scoreCold();
    }

    const sorted = entries.slice().sort((a, b) => b.score - a.score);
    const ordered = personalized
      ? sorted.filter((entry) => !ratings[entry.movie.id])
      : sorted;

    state.profile = profile;
    state.personalized = personalized;
    state.ratingCount = profile ? profile.n : 0;
    state.neighbors = neighbors.list;
    state.avgSimilarity = neighbors.avgSim;
    state.entries = entries;
    state.entryById = new Map(entries.map((entry) => [entry.movie.id, entry]));
    state.ordered = ordered;
    state.scoreRange = {
      top: ordered[0] ? ordered[0].score : 1,
      low: ordered.length ? ordered[ordered.length - 1].score : 0,
    };
    const rankedAll = entries.slice().sort((a, b) => b.score - a.score);
    state.rankById = new Map(
      rankedAll.map((entry, index) => [entry.movie.id, index])
    );
    state.rankTotal = rankedAll.length;
    state.tree = buildRecommendationTree(
      (personalized ? ordered : sorted).slice(0, 70),
      profile
    );
    state.lastLatency = performance.now() - started;
  }

  function matchFor(entry) {
    const movie = entry.movie;
    if (!state.personalized) {
      return Math.round(68 + movie.popularity * 23 + (movie.rating / 5) * 8);
    }
    // El porcentaje se deriva del puesto en el ranking (no del score crudo):
    // así las tarjetas muestran una afinidad legible y decreciente.
    const rank = state.rankById ? state.rankById.get(movie.id) : null;
    const total = Math.max(2, state.rankTotal || state.entries.length || 2);
    if (rank == null) return 82;
    const ratio =
      1 - Math.log10(1 + rank) / Math.log10(1 + total);
    return Math.round(clamp(70 + 29 * ratio, 70, 99));
  }

  function reasonText(entry, short) {
    const movie = entry.movie;
    if (!state.personalized || !state.profile) {
      return `Destacada por ${fmt(movie.rating, 1)} de rating medio y ${fmtInt(
        movie.votes
      )} valoraciones del dataset. Califica 3 películas para que el motor la compare con tu perfil.`;
    }
    const profile = state.profile;
    const matches = movie.genres.filter((genre) => profile.topGenres.includes(genre));
    const reasons = [];
    if (matches.length) {
      reasons.push(`afinidad con ${matches.map(genreLabel).join(" y ")}`);
    }
    if (profile.topDecades.includes(movie.decade)) {
      reasons.push(`tu preferencia por la década de ${movie.decade}`);
    }
    if ((profile.directorAffinity[movie.director] || 0) >= 0.7) {
      reasons.push(`buenas señales de ${movie.director}`);
    }

    let text = reasons.length
      ? `Coincide por ${reasons.join(", ")}.`
      : "Combina contenido, usuarios similares y factores latentes.";

    if (!short) {
      if (entry.treeRaw >= 0.5) {
        text += ` El árbol CART estima un ${Math.round(
          entry.treeRaw * 100
        )}% de probabilidad de que te guste.`;
      } else {
        text += ` El árbol CART la sostiene por su mezcla de género y calidad.`;
      }
      if (state.neighbors.length) {
        text += ` ${state.neighbors.length} usuarios similares del dataset respaldan la elección.`;
      }
    }
    return text;
  }

  /* ======================================================================
     Árbol recursivo de recomendaciones
     ====================================================================== */

  function buildRecommendationTree(entries, profile) {
    const root = {
      kind: "user",
      label: profile
        ? `Tu perfil · ${profile.n} valoraciones`
        : "Catálogo · punto de partida",
      children: [],
      score: 1,
    };
    const genres =
      profile && profile.topGenres.length
        ? profile.topGenres.slice(0, 3)
        : ["Accion", "Comedia", "Drama"];
    const usedMovies = new Set();

    for (const genre of genres) {
      const genreItems = entries
        .filter(
          (entry) =>
            entry.movie.genres.includes(genre) &&
            !usedMovies.has(entry.movie.id)
        )
        .slice(0, 8);
      if (genreItems.length < 2) continue;

      const decadeMap = new Map();
      for (const entry of genreItems) {
        const decade = entry.movie.decade;
        if (!decadeMap.has(decade)) decadeMap.set(decade, []);
        decadeMap.get(decade).push(entry);
      }

      const decadeNodes = [];
      const decades = Array.from(decadeMap.entries())
        .sort((a, b) => b[1][0].score - a[1][0].score)
        .slice(0, 2);

      for (const [decade, items] of decades) {
        const movies = items
          .filter((entry) => !usedMovies.has(entry.movie.id))
          .slice(0, 2);
        if (!movies.length) continue;
        movies.forEach((entry) => usedMovies.add(entry.movie.id));
        decadeNodes.push({
          kind: "decade",
          label: `${decade}s`,
          score:
            movies.reduce((total, entry) => total + matchFor(entry), 0) /
            movies.length /
            100,
          children: movies.map((entry) => ({
            kind: "movie",
            label: entry.movie.title,
            movieId: entry.movie.id,
            match: matchFor(entry),
            score: matchFor(entry) / 100,
            children: [],
          })),
        });
      }

      if (!decadeNodes.length) continue;
      root.children.push({
        kind: "genre",
        label: genreLabel(genre),
        score:
          decadeNodes.reduce((total, node) => total + node.score, 0) /
          decadeNodes.length,
        children: decadeNodes,
      });
    }

    const pruned = pruneTree(root, 0.55);
    return pruned || root;
  }

  function pruneTree(node, minimum) {
    if (node.kind === "movie") {
      return node.score >= minimum ? node : null;
    }
    node.children = node.children
      .map((child) => pruneTree(child, minimum))
      .filter(Boolean);
    if (node.kind !== "user" && node.children.length === 0) return null;
    return node;
  }

  function countNodes(node) {
    if (!node) return 0;
    let total = 1;
    for (const child of node.children || []) total += countNodes(child);
    return total;
  }

  function flattenRecursive(node, output) {
    const result = output || [];
    if (!node) return result;
    if (node.kind === "movie") result.push(node);
    for (const child of node.children || []) flattenRecursive(child, result);
    return result;
  }

  function findTreePath(node, movieId, path) {
    const trail = (path || []).concat(node);
    if (node.movieId === movieId) return trail;
    for (const child of node.children || []) {
      const found = findTreePath(child, movieId, trail);
      if (found) return found;
    }
    return null;
  }

  function asciiTree(node, prefix, isLast, isRoot) {
    const connector = isRoot ? "" : isLast ? "└─ " : "├─ ";
    const score =
      node.kind === "movie" && node.match ? ` · ${node.match}%` : "";
    let output = `${prefix}${connector}${node.label}${score}\n`;
    const children = node.children || [];
    const nextPrefix = isRoot
      ? ""
      : prefix + (isLast ? "   " : "│  ");
    children.forEach((child, index) => {
      output += asciiTree(child, nextPrefix, index === children.length - 1, false);
    });
    return output;
  }

  function pathForMovie(movieId) {
    if (!state.tree) return [];
    const found = findTreePath(state.tree, movieId, []);
    if (found) return found;
    const movie = state.byId.get(movieId);
    if (!movie) return [];
    return [
      { label: state.personalized ? "Tu perfil" : "Catálogo" },
      { label: genreLabel(movie.genres[0]) },
      { label: `${movie.decade}s` },
      { label: movie.title },
    ];
  }

  /* ======================================================================
     Filas de recomendación
     ====================================================================== */

  function buildRows() {
    const pool = state.personalized
      ? state.ordered
      : state.entries.slice().sort((a, b) => b.score - a.score);
    const used = new Set();
    const rows = [];

    const pick = (items, amount, filter) => {
      const selected = [];
      for (const entry of items) {
        if (selected.length >= amount) break;
        if (used.has(entry.movie.id)) continue;
        if (filter && !filter(entry)) continue;
        selected.push(entry);
        used.add(entry.movie.id);
      }
      return selected;
    };

    const byFavorite = (a, b) =>
      b.movie.popularity * 0.6 +
      (b.movie.rating / 5) * 0.4 -
      (a.movie.popularity * 0.6 + (a.movie.rating / 5) * 0.4);

    if (!state.personalized) {
      rows.push({
        title: "Tendencias ahora",
        subtitle: "Lo más popular del catálogo",
        items: pick(pool.slice().sort(byFavorite), 14),
      });
      rows.push({
        title: "Aclamadas por la crítica",
        subtitle: "Mejor rating medio del dataset",
        items: pick(
          pool.slice().sort((a, b) => b.movie.rating - a.movie.rating),
          14,
          (entry) => entry.movie.votes >= 25
        ),
      });
      rows.push({
        title: "Joyas ocultas",
        subtitle: "Buenas valoraciones, menos conocidas",
        items: pick(
          pool.slice().sort((a, b) => b.movie.rating - a.movie.rating),
          12,
          (entry) => entry.movie.votes < 90 && entry.movie.rating >= 3.8
        ),
      });
      rows.push({
        title: "Todos los favoritos",
        subtitle: "Una mezcla para empezar",
        items: pick(pool.slice().sort(byFavorite), 14),
      });
      for (const genre of ["Accion", "Comedia", "Drama", "Ciencia Ficcion"]) {
        const items = pick(
          pool.slice().sort(byFavorite),
          10,
          (entry) => entry.movie.genres.includes(genre)
        );
        if (items.length >= 5) {
          rows.push({
            title: `Lo mejor de ${genreLabel(genre)}`,
            subtitle: "Explora el catálogo por género",
            items,
          });
        }
      }
      const onboarding = state.engine.onboarding
        .map((id) => state.entryById.get(Number(id)))
        .filter(Boolean);
      const starters = pick(onboarding, 12);
      if (starters.length) {
        rows.push({
          title: "Para empezar",
          subtitle: "Títulos pensados para calibrar tus gustos",
          items: starters,
        });
      }
      return rows.filter((row) => row.items.length);
    }

    rows.push({
      title: "Recomendado para ti",
      subtitle: `Ordenado con ${state.ratingCount} valoraciones`,
      items: pick(pool, 14),
    });

    state.profile.topGenres.slice(0, 3).forEach((genre, index) => {
      const items = pick(pool, 12, (entry) =>
        entry.movie.genres.includes(genre)
      );
      if (items.length >= 4) {
        rows.push({
          title:
            index === 0
              ? `Porque te gustó ${genreLabel(genre)}`
              : `Más de ${genreLabel(genre)}`,
          subtitle:
            index === 0
              ? "Según las valoraciones que ya hiciste"
              : "Otra mirada a uno de tus géneros afines",
          items,
        });
      }
    });

    rows.push({
      title: "Joyas ocultas para ti",
      subtitle: "Alto score con menos popularidad",
      items: pick(
        pool,
        12,
        (entry) => entry.movie.popularity < 0.46 && entry.movie.rating >= 3.7
      ),
    });

    rows.push({
      title: "Todos los favoritos",
      subtitle: "Lo más visto en StreamFlix Lab",
      items: pick(pool.slice().sort(byFavorite), 14),
    });

    rows.push({
      title: "Sigue explorando",
      subtitle: "Opciones fuera de tu zona habitual",
      items: pick(
        pool.slice(12),
        12,
        (entry) =>
          !state.profile.topGenres.some((genre) =>
            entry.movie.genres.includes(genre)
          )
      ),
    });

    return rows.filter((row) => row.items.length);
  }

  /* ======================================================================
     Plantillas de tarjetas y estrellas
     ====================================================================== */

  function posterHTML(movie, match) {
    const poster = movie.poster || {};
    const photo = movie.posterImage
      ? `<img class="poster-photo" src="${esc(
          movie.posterImage
        )}" alt="" loading="lazy" decoding="async" onerror="this.remove()">`
      : "";
    return `<span class="poster-art${photo ? " has-photo" : ""} motif-${Number(poster.motif) || 0}" aria-hidden="true" style="--c1:${
      poster.c1 || "#101018"
    };--c2:${poster.c2 || "#3a0d12"};--accent:${poster.accent || "#ff4d55"};--angle:${
      Number(poster.angle) || 135
    }deg">
      ${photo}
      <span class="poster-brand">StreamFlix Lab</span>
      ${match ? `<span class="poster-match">${match}%</span>` : ""}
      <span class="poster-title">${esc(movie.title)}</span>
    </span>`;
  }

  function starsHTML(movieId, value, small) {
    const rating = Number(value) || 0;
    let buttons = "";
    for (let star = 1; star <= 5; star += 1) {
      buttons += `<button type="button" class="${star <= rating ? "on" : ""}" data-rate="${movieId}" data-value="${star}" aria-label="${star} de 5 estrellas" aria-pressed="${
        star <= rating ? "true" : "false"
      }"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.6l2.9 6 6.6.9-4.8 4.6 1.2 6.5-5.9-3.2-5.9 3.2 1.2-6.5L2.5 9.5l6.6-.9z"/></svg></button>`;
    }
    return `<div class="stars${small ? " stars-sm" : ""}" data-stars-for="${movieId}" role="group" aria-label="Calificar película">${buttons}</div>`;
  }

  function cardHTML(movie, options) {
    const opts = options || {};
    const match = opts.match || null;
    const inList = activeList().includes(movie.id);
    const subtitle = `${movie.year} · ${movie.genreLabels.slice(0, 2).join(" · ")}`;
    return `<article class="card" data-id="${movie.id}">
      <button class="card-open" type="button" data-open="${movie.id}">
        ${posterHTML(movie, match)}
        <span class="card-body">
          <span class="card-title">${esc(movie.title)}</span>
          <span class="card-sub">${esc(subtitle)}</span>
          <span class="card-rating">★ ${fmt(movie.rating, 1)} <span>(${fmtInt(
      movie.votes
    )})</span></span>
        </span>
      </button>
      <button class="card-add${inList ? " is-in" : ""}" type="button" data-add="${
      movie.id
    }" aria-label="${
      inList ? "Quitar de mi lista" : "Añadir a mi lista"
    }" aria-pressed="${inList}">${inList ? "✓" : "+"}</button>
    </article>`;
  }

  function pathChips(path) {
    return (path || [])
      .map((node) => `<span class="path-chip">${esc(node.label)}</span>`)
      .join("");
  }

  /* ======================================================================
     Render principal
     ====================================================================== */

  function renderAll() {
    renderHero();
    renderTaste();
    renderRows();
    renderCatalog();
    renderMyList();
    renderLive();
    renderTreePreview();
    renderSearchResults();
    renderOnboardingProgress();
    renderProfileMenu();
    renderTopbarProfile();
    updateListButtons();
    updateColdstart();
  }

  function renderHero() {
    const fallback = state.entries
      .slice()
      .sort(
        (a, b) =>
          b.movie.popularity * 0.6 +
          (b.movie.rating / 5) * 0.4 -
          (a.movie.popularity * 0.6 + (a.movie.rating / 5) * 0.4)
      )[0];
    const entry = state.personalized
      ? state.ordered[0] || null
      : fallback;
    if (!entry) return;
    const movie = entry.movie;
    const match = matchFor(entry);
    state.heroId = movie.id;

    dom.heroKicker.textContent = state.personalized
      ? "Recomendación #1 para ti"
      : "Destacado del catálogo";
    dom.heroTitle.textContent = movie.title;
    dom.heroMeta.innerHTML = state.personalized
      ? `<span class="match">${match}% para ti</span><span>${movie.year}</span><span>${esc(
          movie.maturity
        )}</span><span>${movie.duration} min</span>`
      : `<span>${movie.year}</span><span>${esc(movie.maturity)}</span><span>${
          movie.duration
        } min</span><span>★ ${fmt(movie.rating, 1)}</span>`;
    dom.heroSynopsis.textContent = movie.synopsis;
    dom.heroReason.textContent = reasonText(entry, true);

    const poster = movie.poster || {};
    const photo = movie.posterImage || "";
    dom.heroBackdrop.style.background = `
      linear-gradient(90deg, rgba(8, 8, 11, 0.96) 0%, rgba(8, 8, 11, 0.82) 42%, rgba(8, 8, 11, 0.38) 100%),
      ${photo ? `url("${photo}") center / cover no-repeat,` : ""}
      radial-gradient(120% 95% at 72% 12%, ${poster.c2 || "#2a0d12"} 0%, transparent 58%),
      linear-gradient(120deg, #0b0b10 0%, ${poster.c1 || "#11111a"} 56%, #08080b 100%)`;
    dom.heroBackdrop.style.setProperty(
      "--hero-glow",
      `${poster.accent || "#ff4d55"}66`
    );

    const inList = activeList().includes(movie.id);
    dom.heroList.textContent = inList ? "✓" : "+";
    dom.heroList.setAttribute(
      "aria-label",
      inList ? "Quitar de mi lista" : "Añadir a mi lista"
    );
    dom.heroPlay.dataset.id = movie.id;
    dom.heroInfo.dataset.id = movie.id;
    dom.heroList.dataset.id = movie.id;
  }

  function renderTaste() {
    const profile = state.profile;
    if (!profile) {
      dom.tasteGenres.innerHTML =
        '<span class="taste-empty">Aún sin valoraciones</span>';
      dom.tasteSummary.textContent =
        "Califica al menos 3 películas para activar la personalización.";
    } else {
      dom.tasteGenres.innerHTML = profile.topGenres
        .map(
          (genre) =>
            `<span class="taste-chip">${esc(genreLabel(genre))}</span>`
        )
        .join("");
      if (state.ratingCount < 3) {
        dom.tasteSummary.textContent = `Vas por buen camino: ${state.ratingCount} de 3 valoraciones. Una más y el ranking se personaliza.`;
      } else {
        dom.tasteSummary.textContent = `Tu perfil combina ${profile.topGenres
          .slice(0, 2)
          .map(genreLabel)
          .join(" y ")} con ${state.ratingCount} valoraciones. El híbrido ya reordena el catálogo.`;
      }
    }

    const neighborCount = state.neighbors.length;
    const similarity = state.avgSimilarity
      ? Math.round(state.avgSimilarity * 100)
      : null;
    dom.tasteStats.innerHTML = `
      <div><strong>${state.ratingCount}</strong><span>valoradas</span></div>
      <div><strong>${neighborCount || "—"}</strong><span>vecinos</span></div>
      <div><strong>${similarity == null ? "—" : similarity + "%"}</strong><span>coincidencia</span></div>`;

    dom.calibrateBtn.textContent = state.ratingCount
      ? "Ajustar mis gustos"
      : "Calibrar mis gustos";
  }

  function updateColdstart() {
    // El aviso deja de ocupar espacio cuando la personalización se activa.
    dom.coldstart.hidden = state.ratingCount >= 3;
  }

  function renderRows() {
    state.rows = buildRows();
    if (!state.rows.length) {
      dom.rows.innerHTML =
        '<p class="small-note">No hay películas disponibles para mostrar.</p>';
      return;
    }
    dom.rows.innerHTML = state.rows
      .map(
        (row, index) => `<section class="row" aria-labelledby="row-title-${index}">
          <div class="row-head">
            <h2 id="row-title-${index}">${esc(row.title)}</h2>
            <p>${esc(row.subtitle || "")}</p>
          </div>
          <div class="row-scroller">
            <button class="row-nav prev" type="button" aria-label="Desplazar a la izquierda" data-scroll="-1">‹</button>
            <div class="row-track" data-track>${row.items
              .map((entry) =>
                cardHTML(entry.movie, { match: matchFor(entry) })
              )
              .join("")}</div>
            <button class="row-nav next" type="button" aria-label="Desplazar a la derecha" data-scroll="1">›</button>
          </div>
        </section>`
      )
      .join("");
  }

  function renderCatalog() {
    const filtered = state.catalog.filter(
      (movie) =>
        state.activeGenre === "Todos" ||
        movie.genres.includes(state.activeGenre)
    );
    filtered.sort((a, b) => {
      const ea = state.entryById.get(a.id);
      const eb = state.entryById.get(b.id);
      return (eb ? eb.score : 0) - (ea ? ea.score : 0);
    });
    const shown = filtered.slice(0, state.catalogLimit);
    dom.catalogGrid.innerHTML = shown
      .map((movie) => {
        const entry = state.entryById.get(movie.id);
        return cardHTML(movie, { match: entry ? matchFor(entry) : null });
      })
      .join("");
    if (!shown.length) {
      dom.catalogGrid.innerHTML =
        '<p class="small-note">No hay títulos en este género.</p>';
    }
    const remaining = filtered.length - shown.length;
    dom.loadMore.hidden = remaining <= 0;
    dom.loadMore.textContent = remaining > 0
      ? `Ver más (${fmtInt(remaining)} restantes)`
      : "Ver más";
  }

  function renderGenreChips() {
    const chips = [
      `<button class="chip${
        state.activeGenre === "Todos" ? " is-active" : ""
      }" type="button" data-genre="Todos">Todos</button>`,
    ];
    for (const genre of state.engine.dataset.genres) {
      chips.push(
        `<button class="chip${
          state.activeGenre === genre.key ? " is-active" : ""
        }" type="button" data-genre="${esc(genre.key)}">${esc(
          genre.label
        )}</button>`
      );
    }
    dom.genreChips.innerHTML = chips.join("");
  }

  function renderMyList() {
    const list = activeList();
    const movies = list
      .map((id) => state.byId.get(Number(id)))
      .filter(Boolean);
    dom.myListGrid.innerHTML = movies
      .map((movie) => {
        const entry = state.entryById.get(movie.id);
        return cardHTML(movie, { match: entry ? matchFor(entry) : null });
      })
      .join("");
    dom.myListEmpty.classList.toggle("is-visible", movies.length === 0);
  }

  function renderLive() {
    const nodes = state.tree ? countNodes(state.tree) : 0;
    const similarity = state.avgSimilarity
      ? Math.round(state.avgSimilarity * 100) + "%"
      : "—";
    dom.liveStats.innerHTML = `
      <div class="live-stat"><strong>${state.ratingCount}</strong><span>valoraciones</span></div>
      <div class="live-stat"><strong>${state.neighbors.length || "—"}</strong><span>usuarios similares</span></div>
      <div class="live-stat"><strong>${similarity}</strong><span>similitud media</span></div>
      <div class="live-stat"><strong>${fmtInt(state.ordered.length)}</strong><span>candidatas</span></div>
      <div class="live-stat"><strong>${nodes}</strong><span>nodos del árbol</span></div>
      <div class="live-stat"><strong>${state.lastLatency.toFixed(
        1
      )} ms</strong><span>cálculo en cliente</span></div>`;
  }

  function renderImportance() {
    const importances = state.engine.model.importances || [];
    const max = Math.max(0.001, ...importances);
    const rows = importances
      .map((value, index) => ({
        name: state.engine.model.features[index],
        value,
      }))
      .sort((a, b) => b.value - a.value)
      .slice(0, 5);
    dom.importanceBars.innerHTML = rows
      .map(
        (row) => `<div class="importance">
          <span class="importance-label">${esc(
            FEATURE_LABELS[row.name] || row.name
          )}</span>
          <span class="importance-track"><i style="--w:${Math.round(
            (row.value / max) * 100
          )}%"></i></span>
          <span class="importance-value">${Math.round(
            row.value * 100
          )}%</span>
        </div>`
      )
      .join("");
  }

  function renderTreePreview() {
    if (!state.tree) {
      dom.treePreview.textContent = "Califica películas para generar tu árbol.";
      return;
    }
    const lines = asciiTree(state.tree, "", true, true)
      .trimEnd()
      .split("\n");
    const preview = lines.slice(0, 26).join("\n");
    dom.treePreview.textContent =
      lines.length > 26 ? `${preview}\n…` : preview;
  }

  function renderEvidence() {
    const models = (state.engine.evidence.models || []).slice();
    models.sort((a, b) => (b["ndcg@10"] || 0) - (a["ndcg@10"] || 0));
    const max = Math.max(0.001, ...models.map((model) => model["ndcg@10"] || 0));
    dom.modelBars.innerHTML = models
      .map((model, index) => {
        let label = model.modelo;
        for (const [needle, replacement] of MODEL_SHORT) {
          if (String(model.modelo).includes(needle)) {
            label = replacement;
            break;
          }
        }
        return `<div class="model-bar${index === 0 ? " is-top" : ""}">
          <span class="model-bar-label">${esc(label)}</span>
          <span class="model-bar-value">${fmt(model["ndcg@10"], 4)}</span>
          <span class="model-bar-track"><i style="--w:${Math.round(
            ((model["ndcg@10"] || 0) / max) * 100
          )}%"></i></span>
        </div>`;
      })
      .join("");

    const metricPair = (label, value) =>
      `<div class="metric-pair"><span>${label}</span><strong>${value}</strong></div>`;

    const cvTree = state.engine.evidence.cvTree || {};
    const cvRating = state.engine.evidence.cvRating || {};
    dom.cvStats.innerHTML = [
      metricPair(
        "Accuracy del árbol",
        `${fmt(cvTree.accuracy_mean, 4)} ± ${fmt(cvTree.accuracy_std, 4)}`
      ),
      metricPair(
        "F1 del árbol",
        `${fmt(cvTree.f1_mean, 4)} ± ${fmt(cvTree.f1_std, 4)}`
      ),
      metricPair(
        "ROC AUC",
        `${fmt(cvTree.roc_auc_mean, 4)} ± ${fmt(cvTree.roc_auc_std, 4)}`
      ),
      metricPair(
        "RMSE de SVD",
        `${fmt(cvRating.rmse_mean, 3)} ± ${fmt(cvRating.rmse_std, 3)}`
      ),
      metricPair("Particiones", "5-fold"),
    ].join("");

    const ab = state.engine.evidence.ab || {};
    const comparison = ab.comparison || {};
    const abRow = (key, label, format) => {
      const item = comparison[key];
      if (!item) return "";
      return metricPair(
        label,
        `${format(item.actual_medio)} → ${format(item.nuevo_medio)} <em>+${fmt(
          item.uplift_pct,
          1
        )}%</em>`
      );
    };
    dom.abStats.innerHTML = [
      abRow("satisfaccion", "Satisfacción (1–5)", (value) => fmt(value, 2)),
      abRow("minutos", "Minutos por usuario", (value) => fmtInt(value)),
      abRow("finalizacion", "Finalización", (value) =>
        Math.round(value * 100) + "%"
      ),
      abRow("rating_esperado", "Rating esperado", (value) => fmt(value, 2)),
      metricPair("Usuarios simulados", fmtInt(ab.n_usuarios || 400)),
    ].join("");
  }

  function renderDataset() {
    const dataset = state.engine.dataset;
    dom.datasetStats.innerHTML = `
      <div class="dataset-stat"><strong>${fmtInt(
        dataset.users
      )}</strong><span>usuarios</span></div>
      <div class="dataset-stat"><strong>${fmtInt(
        dataset.movies
      )}</strong><span>películas</span></div>
      <div class="dataset-stat"><strong>${fmtInt(
        dataset.interactions
      )}</strong><span>interacciones</span></div>
      <div class="dataset-stat"><strong>${fmt(
        dataset.density,
        2
      )}%</strong><span>densidad</span></div>
      <div class="dataset-stat"><strong>${fmt(
        dataset.ratingMean,
        2
      )}</strong><span>rating medio</span></div>`;
  }

  /* ======================================================================
     Onboarding, perfiles y búsqueda
     ====================================================================== */

  function renderOnboardingGrid() {
    const ids = Array.from(new Set(state.engine.onboarding.map(Number)));
    dom.onboardingGrid.innerHTML = ids
      .map((id) => {
        const movie = state.byId.get(id);
        if (!movie) return "";
        const rating = activeRatings()[id] || 0;
        return `<article class="onboard-card">
          ${posterHTML(movie, null)}
          <div class="onboard-info">
            <h3 title="${esc(movie.title)}">${esc(movie.title)}</h3>
            <p>${movie.year} · ${esc(movie.genreLabels.slice(0, 2).join(" · "))}</p>
            ${starsHTML(id, rating, true)}
          </div>
        </article>`;
      })
      .join("");
  }

  function renderOnboardingProgress() {
    const count = state.ratingCount;
    dom.onboardingCount.textContent =
      count >= 3
        ? `${count} valoraciones · personalización activa`
        : `${count} de 3 valoradas`;
    dom.onboardingHint.textContent =
      count >= 3
        ? "Puedes seguir ajustando"
        : count === 0
        ? "Elige las que hayas visto"
        : `${3 - count} más para activar`;
    dom.onboardingBar.style.setProperty(
      "--w",
      `${Math.min(100, (count / 3) * 100)}%`
    );
    dom.onboardingDone.disabled = count < 3;
    dom.onboardingDone.textContent =
      count < 3
        ? `Generar mis recomendaciones (${Math.max(0, 3 - count)} más)`
        : "Ver mis recomendaciones";
  }

  function renderSampleChips() {
    dom.sampleChips.innerHTML = state.engine.personas
      .slice(0, 8)
      .map(
        (persona) => `<button class="sample-chip" type="button" data-sample="${
          persona.id
        }" title="Probar el perfil de ${esc(persona.name)}">
          <span class="avatar" style="--avatar:${esc(
            persona.color
          )}">${esc(persona.initials)}</span>
          ${esc(persona.name)}
        </button>`
      )
      .join("");
  }

  function profileMeta(id) {
    if (id === "incognito") {
      return {
        id,
        name: "Incógnito",
        initials: "I",
        color: "#3d3d4b",
        subtitle: "Sesión temporal",
      };
    }
    if (id === "me") {
      return {
        id,
        name: "Tú",
        initials: "T",
        color: "#e50914",
        subtitle: "Tu perfil local",
      };
    }
    const persona = personaData(id);
    if (persona) {
      return {
        id,
        name: persona.name,
        initials: persona.initials,
        color: persona.color,
        subtitle: persona.topGenres.map(genreLabel).join(" · "),
      };
    }
    return { id: "me", name: "Tú", initials: "T", color: "#e50914", subtitle: "" };
  }

  function renderTopbarProfile() {
    const meta = profileMeta(state.store.active);
    dom.profileAvatar.textContent = meta.initials;
    dom.profileAvatar.style.setProperty("--avatar", meta.color);
    dom.profileName.textContent = meta.name;
  }

  function renderProfileMenu() {
    const active = state.store.active;
    const option = (id) => {
      const meta = profileMeta(id);
      const count = Object.keys(state.store.ratings[id] || {}).length;
      const isActive = active === id;
      return `<button class="profile-option${isActive ? " is-active" : ""}" type="button" data-profile="${id}">
        <span class="avatar" style="--avatar:${esc(meta.color)}">${esc(
        meta.initials
      )}</span>
        <span class="profile-option-text">
          <strong>${esc(meta.name)}</strong>
          <small>${esc(meta.subtitle || `${count} valoraciones`)}</small>
        </span>
        ${isActive ? '<span class="tick" aria-hidden="true">●</span>' : ""}
      </button>`;
    };

    dom.profileMenu.innerHTML = `
      <div class="profile-menu-head">Perfiles</div>
      ${option("me")}
      ${option("incognito")}
      <div class="profile-sep"></div>
      <div class="profile-menu-head">Perfiles del dataset</div>
      ${state.engine.personas.map((persona) => option(persona.id)).join("")}
      <div class="profile-sep"></div>
      <button class="menu-action" type="button" data-reset="1">Reiniciar mis gustos</button>`;
  }

  function selectProfile(id) {
    if (
      id !== "me" &&
      id !== "incognito" &&
      !state.personas.has(id)
    ) {
      return;
    }
    const previous = state.store.active;
    if (previous === "incognito" && id !== "incognito") {
      delete state.store.ratings.incognito;
      delete state.store.list.incognito;
    }
    if (id === "incognito") {
      state.store.ratings.incognito = {};
      state.store.list.incognito = [];
    }
    state.store.active = id;
    ensureProfileStore(id);
    saveStore();
    recompute();
    renderAll();
    closeProfileMenu();
    if (id === "incognito") {
      showToast("Modo incógnito: tus valoraciones no se guardarán.");
    } else {
      const meta = profileMeta(id);
      showToast(
        id === "me"
          ? "Volviste a tu perfil local."
          : `Perfil de ${meta.name} cargado con su historial.`
      );
    }
  }

  function toggleProfileMenu() {
    const open = dom.profileMenu.hidden;
    dom.profileMenu.hidden = !open;
    dom.profileBtn.setAttribute("aria-expanded", String(open));
    if (open) closeSearch();
  }

  function closeProfileMenu() {
    dom.profileMenu.hidden = true;
    dom.profileBtn.setAttribute("aria-expanded", "false");
  }

  function performSearch() {
    const query = state.searchQuery.trim();
    if (query.length < 2) {
      dom.searchSection.hidden = true;
      return;
    }
    const needle = slug(query);
    const results = state.catalog
      .filter((movie) => movie.searchText.includes(needle))
      .slice(0, 60);
    const wasHidden = dom.searchSection.hidden;
    dom.searchSection.hidden = false;
    dom.searchTitle.textContent = `Resultados para “${query}”`;
    dom.searchCount.textContent = `${fmtInt(results.length)} coincidencias en el catálogo. Abre una ficha para calificarla.`;
    dom.searchGrid.innerHTML = results
      .map((movie) => {
        const entry = state.entryById.get(movie.id);
        return cardHTML(movie, { match: entry ? matchFor(entry) : null });
      })
      .join("");
    if (!results.length) {
      dom.searchGrid.innerHTML =
        '<p class="small-note">No encontramos títulos con ese texto. Prueba con un género o un director.</p>';
    }
    if (wasHidden) {
      dom.searchSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function renderSearchResults() {
    if (state.searchQuery.trim().length >= 2) performSearch();
  }

  function openSearch() {
    dom.searchField.classList.add("open");
    dom.searchToggle.setAttribute("aria-expanded", "true");
    closeProfileMenu();
    window.setTimeout(() => dom.searchInput.focus(), 40);
  }

  function closeSearch() {
    dom.searchField.classList.remove("open");
    dom.searchToggle.setAttribute("aria-expanded", "false");
    if (state.searchQuery) {
      state.searchQuery = "";
      dom.searchInput.value = "";
      dom.searchSection.hidden = true;
    }
  }

  /* ======================================================================
     Lista y valoraciones
     ====================================================================== */

  function updateListButtons() {
    const list = activeList();
    document.querySelectorAll("[data-add]").forEach((button) => {
      const id = Number(button.dataset.add);
      const inList = list.includes(id);
      button.classList.toggle("is-in", inList);
      button.textContent = inList ? "✓" : "+";
      button.setAttribute(
        "aria-label",
        inList ? "Quitar de mi lista" : "Añadir a mi lista"
      );
      button.setAttribute("aria-pressed", String(inList));
    });
  }

  function toggleList(movieId) {
    const list = activeList();
    const index = list.indexOf(movieId);
    const movie = state.byId.get(movieId);
    if (!movie) return;
    if (index >= 0) {
      list.splice(index, 1);
      showToast(`“${movie.title}” salió de tu lista.`);
    } else {
      list.push(movieId);
      showToast(`“${movie.title}” se guardó en tu lista.`);
    }
    saveStore();
    renderMyList();
    updateListButtons();
    if (state.heroId === movieId) {
      const inList = list.includes(movieId);
      dom.heroList.textContent = inList ? "✓" : "+";
      dom.heroList.setAttribute(
        "aria-label",
        inList ? "Quitar de mi lista" : "Añadir a mi lista"
      );
    }
    if (state.currentMovie === movieId) renderModalContent(movieId);
  }

  function refreshStars(movieId) {
    const value = Number(activeRatings()[movieId] || 0);
    document
      .querySelectorAll(`[data-stars-for="${movieId}"]`)
      .forEach((group) => {
        group.querySelectorAll("button").forEach((button) => {
          const star = Number(button.dataset.value);
          button.classList.toggle("on", star <= value);
          button.classList.remove("is-preview");
          button.setAttribute("aria-pressed", String(star <= value));
        });
      });
    if (state.currentMovie === movieId) {
      dom.modalRatingLabel.textContent = value
        ? `${value} de 5 · toca la misma estrella para quitar`
        : "Sin calificar · toca una estrella";
    }
  }

  function rate(movieId, value) {
    const ratings = activeRatings();
    const previous = Number(ratings[movieId] || 0);
    const movie = state.byId.get(movieId);
    if (!movie) return;
    const rating = clamp(Math.round(value), 1, 5);
    if (previous === rating) {
      delete ratings[movieId];
      showToast("Calificación retirada. El perfil se actualizó.");
    } else {
      ratings[movieId] = rating;
      showToast(`Guardado: ${rating} de 5 para “${movie.title}”.`);
    }
    saveStore();
    recompute();
    renderAll();
    refreshStars(movieId);
    if (state.currentMovie === movieId) renderModalContent(movieId);
    if (!dom.treeModal.hidden) renderTreeModal(state.currentMovie || state.heroId);
  }

  function resetActiveProfile() {
    const meta = profileMeta(state.store.active);
    const confirmed = window.confirm(
      `¿Reiniciar las valoraciones y la lista de “${meta.name}”? Esta acción no se puede deshacer.`
    );
    if (!confirmed) return;
    state.store.ratings[state.store.active] = {};
    state.store.list[state.store.active] = [];
    saveStore();
    recompute();
    renderAll();
    showToast("Perfil reiniciado. Puedes volver a calibrar tus gustos.");
  }

  /* ======================================================================
     Modales
     ====================================================================== */

  function syncScrollLock() {
    const open =
      !dom.movieModal.hidden ||
      !dom.onboarding.hidden ||
      !dom.treeModal.hidden ||
      !dom.player.hidden;
    document.body.style.overflow = open ? "hidden" : "";
  }

  function openModal(node) {
    state.lastFocus = document.activeElement;
    node.hidden = false;
    syncScrollLock();
    const close = node.querySelector(".modal-close, .player-close");
    if (close) window.setTimeout(() => close.focus(), 30);
  }

  function closeModal(node) {
    node.hidden = true;
    if (node === dom.player) stopPlayer();
    syncScrollLock();
    if (state.lastFocus && typeof state.lastFocus.focus === "function") {
      state.lastFocus.focus();
    }
  }

  function renderModalContent(movieId) {
    const movie = state.byId.get(movieId);
    if (!movie) return;
    const entry = state.entryById.get(movieId);
    const match = entry ? matchFor(entry) : null;
    const rating = Number(activeRatings()[movieId] || 0);
    const inList = activeList().includes(movieId);

    dom.modalArt.innerHTML = posterHTML(movie, match);
    dom.modalKicker.textContent = state.personalized
      ? "Recomendación personalizada"
      : "Película del catálogo";
    dom.modalTitle.textContent = movie.title;
    dom.modalMeta.innerHTML = `${match ? `<span class="match">${match}% para ti</span>` : ""}<span>${
      movie.year
    }</span><span>${esc(movie.maturity)}</span><span>${
      movie.duration
    } min</span><span>★ ${fmt(movie.rating, 1)}</span>`;
    dom.modalSynopsis.textContent = movie.synopsis;
    dom.modalReason.textContent = entry
      ? reasonText(entry, false)
      : "Califica películas para construir tu perfil.";
    dom.modalPath.innerHTML = pathChips(pathForMovie(movieId));
    dom.modalRatingLabel.textContent = rating
      ? `${rating} de 5 · toca la misma estrella para quitar`
      : "Sin calificar · toca una estrella";
    dom.modalStars.innerHTML = starsHTML(movieId, rating, false);

    if (state.personalized && entry) {
      const cells = [
        ["Contenido", entry.contentN],
        ["Similares", entry.collaborativeN],
        ["SVD", entry.svdN],
        ["Árbol CART", entry.treeN],
      ];
      dom.modalScores.innerHTML = cells
        .map(
          ([label, value]) => `<div class="score-cell">
            <span>${label}</span>
            <strong>${Math.round(value * 100)}%</strong>
            <i style="--w:${Math.round(value * 100)}%"></i>
          </div>`
        )
        .join("");
    } else {
      dom.modalScores.innerHTML =
        '<p class="small-note">Califica 3 películas para ver el desglose de contenido, usuarios similares, SVD y árbol.</p>';
    }

    dom.modalList.textContent = inList ? "✓ En mi lista" : "+ Mi lista";
    dom.modalList.classList.toggle("btn-soft", !inList);
    dom.modalList.classList.toggle("btn-ghost", inList);
    dom.modalFoot.innerHTML = `Dirección: ${esc(movie.director)} · Reparto: ${esc(
      movie.cast
    )} · ${fmtInt(movie.votes)} valoraciones · ${Math.round(
      movie.completion * 100
    )}% de finalización media.`;
  }

  function openMovie(movieId) {
    const id = Number(movieId);
    if (!state.byId.has(id)) return;
    state.currentMovie = id;
    renderModalContent(id);
    openModal(dom.movieModal);
  }

  function renderTreeModal(movieId) {
    if (!state.tree) {
      dom.fullTree.textContent = "Califica películas para generar tu árbol.";
      dom.treePath.innerHTML = "";
      return;
    }
    dom.fullTree.textContent = asciiTree(state.tree, "", true, true).trimEnd();
    const path = movieId ? pathForMovie(Number(movieId)) : [];
    dom.treePath.innerHTML = pathChips(path);
  }

  function openTreeModal(movieId) {
    renderTreeModal(movieId);
    openModal(dom.treeModal);
  }

  function openOnboarding() {
    renderOnboardingGrid();
    renderOnboardingProgress();
    openModal(dom.onboarding);
  }

  function closeOnboarding(markSeen) {
    closeModal(dom.onboarding);
    if (markSeen) {
      try {
        window.sessionStorage.setItem(SESSION_KEY, "1");
      } catch (error) {
        /* sessionStorage puede estar bloqueado. */
      }
    }
  }

  function playerTime(seconds) {
    const total = Math.max(0, Math.round(seconds));
    const minutes = String(Math.floor(total / 60)).padStart(2, "0");
    const rest = String(total % 60).padStart(2, "0");
    return `${minutes}:${rest}`;
  }

  function openPlayer(movieId) {
    const movie = state.byId.get(Number(movieId)) || state.byId.get(state.heroId);
    if (!movie) return;
    dom.playerTitle.textContent = movie.title;
    dom.playerMeta.textContent = `${movie.year} · ${movie.genreLabels.join(
      " · "
    )} · ${movie.duration} min`;
    const playerPhoto = movie.posterImage
      ? `url("${movie.posterImage}") center / cover no-repeat, `
      : "";
    dom.playerBackdrop.style.background = `${playerPhoto}radial-gradient(90% 90% at 50% 20%, ${
      (movie.poster && movie.poster.c2) || "#5f0f0f"
    }cc, transparent 62%), #050507`;
    dom.player.classList.remove("is-playing");
    void dom.player.offsetWidth;
    dom.player.classList.add("is-playing");
    const started = Date.now();
    if (state.playerTimer) window.clearInterval(state.playerTimer);
    state.playerTimer = window.setInterval(() => {
      const elapsed = ((Date.now() - started) / 1000) % 16;
      dom.playerBar.style.width = `${(elapsed / 16) * 100}%`;
      dom.playerTime.textContent = `${playerTime(elapsed)} / 00:16`;
    }, 250);
    dom.playerTime.textContent = "00:00 / 00:16";
    openModal(dom.player);
  }

  function stopPlayer() {
    if (state.playerTimer) {
      window.clearInterval(state.playerTimer);
      state.playerTimer = null;
    }
    dom.player.classList.remove("is-playing");
    dom.playerBar.style.width = "0";
  }

  function showToast(message) {
    dom.toast.textContent = message;
    dom.toast.classList.add("show");
    if (state.toastTimer) window.clearTimeout(state.toastTimer);
    state.toastTimer = window.setTimeout(() => {
      dom.toast.classList.remove("show");
    }, 2800);
  }

  /* ======================================================================
     Eventos
     ====================================================================== */

  function bindEvents() {
    dom.menuBtn.addEventListener("click", () => {
      const open = dom.mainNav.classList.toggle("open");
      dom.menuBtn.setAttribute("aria-expanded", String(open));
      dom.menuBtn.setAttribute("aria-label", open ? "Cerrar menú" : "Abrir menú");
    });

    dom.mainNav.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        dom.mainNav.classList.remove("open");
        dom.menuBtn.setAttribute("aria-expanded", "false");
        dom.menuBtn.setAttribute("aria-label", "Abrir menú");
      });
    });

    dom.searchToggle.addEventListener("click", () => {
      if (dom.searchField.classList.contains("open")) {
        closeSearch();
      } else {
        openSearch();
      }
    });

    dom.searchClose.addEventListener("click", closeSearch);

    dom.searchInput.addEventListener("input", () => {
      state.searchQuery = dom.searchInput.value;
      if (state.searchTimer) window.clearTimeout(state.searchTimer);
      state.searchTimer = window.setTimeout(performSearch, 140);
    });

    dom.profileBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      toggleProfileMenu();
    });

    dom.profileMenu.addEventListener("click", (event) => {
      const profile = event.target.closest("[data-profile]");
      if (profile) {
        selectProfile(profile.dataset.profile);
        return;
      }
      if (event.target.closest("[data-reset]")) {
        closeProfileMenu();
        resetActiveProfile();
      }
    });

    document.addEventListener("click", (event) => {
      if (
        !dom.profileMenu.hidden &&
        !dom.profileMenu.contains(event.target) &&
        !dom.profileBtn.contains(event.target)
      ) {
        closeProfileMenu();
      }
    });

    dom.heroPlay.addEventListener("click", () => openPlayer(dom.heroPlay.dataset.id));
    dom.heroInfo.addEventListener("click", () =>
      openMovie(dom.heroInfo.dataset.id)
    );
    dom.heroList.addEventListener("click", () =>
      toggleList(Number(dom.heroList.dataset.id))
    );

    dom.calibrateBtn.addEventListener("click", openOnboarding);
    dom.coldstartBtn.addEventListener("click", openOnboarding);
    dom.onboardingSkip.addEventListener("click", () => closeOnboarding(true));
    dom.onboardingDone.addEventListener("click", () => {
      closeOnboarding(true);
      showToast(
        `Perfil listo con ${state.ratingCount} valoraciones. Tus filas ya están personalizadas.`
      );
      const target = document.getElementById("recomendaciones");
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    });

    dom.sampleChips.addEventListener("click", (event) => {
      const chip = event.target.closest("[data-sample]");
      if (!chip) return;
      closeOnboarding(true);
      selectProfile(chip.dataset.sample);
    });

    dom.genreChips.addEventListener("click", (event) => {
      const chip = event.target.closest("[data-genre]");
      if (!chip) return;
      state.activeGenre = chip.dataset.genre;
      state.catalogLimit = PAGE_SIZE;
      renderGenreChips();
      renderCatalog();
    });

    dom.loadMore.addEventListener("click", () => {
      state.catalogLimit += PAGE_SIZE;
      renderCatalog();
    });

    dom.openTree.addEventListener("click", () =>
      openTreeModal(state.heroId)
    );

    dom.modalPlay.addEventListener("click", () =>
      openPlayer(state.currentMovie)
    );
    dom.modalList.addEventListener("click", () =>
      toggleList(Number(state.currentMovie))
    );
    dom.modalTree.addEventListener("click", () =>
      openTreeModal(state.currentMovie)
    );

    dom.rows.addEventListener("click", (event) => {
      const nav = event.target.closest(".row-nav");
      if (!nav) return;
      const track = nav.parentElement.querySelector("[data-track]");
      if (!track) return;
      track.scrollBy({
        left: Number(nav.dataset.scroll) * track.clientWidth * 0.85,
        behavior: "smooth",
      });
    });

    document.addEventListener("click", (event) => {
      const rateButton = event.target.closest("[data-rate]");
      if (rateButton) {
        event.preventDefault();
        rate(Number(rateButton.dataset.rate), Number(rateButton.dataset.value));
        return;
      }
      const openButton = event.target.closest("[data-open]");
      if (openButton) {
        event.preventDefault();
        openMovie(openButton.dataset.open);
        return;
      }
      const addButton = event.target.closest("[data-add]");
      if (addButton) {
        event.preventDefault();
        toggleList(Number(addButton.dataset.add));
        return;
      }
      const closeButton = event.target.closest("[data-close]");
      if (closeButton) {
        event.preventDefault();
        const kind = closeButton.dataset.close;
        if (kind === "movie") closeModal(dom.movieModal);
        else if (kind === "onboarding") closeOnboarding(true);
        else if (kind === "tree") closeModal(dom.treeModal);
        else if (kind === "player") closeModal(dom.player);
      }
    });

    document.addEventListener("pointerover", (event) => {
      const button = event.target.closest(".stars button");
      if (!button) return;
      const group = button.parentElement;
      const target = Number(button.dataset.value);
      group.querySelectorAll("button").forEach((starButton) => {
        starButton.classList.toggle(
          "is-preview",
          Number(starButton.dataset.value) <= target
        );
      });
    });

    document.addEventListener("pointerout", (event) => {
      const group = event.target.closest(".stars");
      if (!group) return;
      const related = event.relatedTarget;
      if (related && group.contains(related)) return;
      group
        .querySelectorAll("button")
        .forEach((starButton) => starButton.classList.remove("is-preview"));
    });

    document.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      if (!dom.player.hidden) {
        closeModal(dom.player);
      } else if (!dom.treeModal.hidden) {
        closeModal(dom.treeModal);
      } else if (!dom.onboarding.hidden) {
        closeOnboarding(true);
      } else if (!dom.movieModal.hidden) {
        closeModal(dom.movieModal);
      } else if (dom.searchField.classList.contains("open")) {
        closeSearch();
      } else if (!dom.profileMenu.hidden) {
        closeProfileMenu();
      } else {
        dom.mainNav.classList.remove("open");
        dom.menuBtn.setAttribute("aria-expanded", "false");
      }
    });

    dom.onboarding.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && event.target.closest("[data-rate]")) {
        event.preventDefault();
      }
    });

    let searchDebounce = null;
    window.addEventListener("resize", () => {
      if (window.innerWidth > 920) {
        dom.mainNav.classList.remove("open");
        dom.menuBtn.setAttribute("aria-expanded", "false");
      }
      if (searchDebounce) window.clearTimeout(searchDebounce);
      searchDebounce = window.setTimeout(() => {
        if (window.innerWidth > 920) closeSearch();
      }, 180);
    });

    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  function onScroll() {
    const scrollTop = window.scrollY || document.documentElement.scrollTop;
    const height =
      document.documentElement.scrollHeight - window.innerHeight;
    const ratio = height > 0 ? (scrollTop / height) * 100 : 0;
    dom.scrollProgress.style.width = `${Math.min(100, ratio)}%`;
    dom.topbar.classList.toggle("scrolled", scrollTop > 12);
  }

  function bindSectionObserver() {
    if (!("IntersectionObserver" in window)) return;
    const links = Array.from(dom.mainNav.querySelectorAll('a[href^="#"]'));
    const sections = Array.from(document.querySelectorAll("main section[id]"));
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          const id = entry.target.id;
          links.forEach((link) => {
            link.classList.toggle(
              "active",
              link.getAttribute("href") === `#${id}`
            );
          });
        }
      },
      { rootMargin: "-42% 0px -52% 0px", threshold: 0 }
    );
    sections.forEach((section) => observer.observe(section));
  }

  /* ======================================================================
     Arranque
     ====================================================================== */

  async function boot() {
    try {
      const [catalog, engine] = await Promise.all([
        fetchJson("data/catalog.json"),
        fetchJson("data/engine.json"),
      ]);
      state.catalog = catalog;
      state.engine = engine;
      prepareEngine();
      prepareCatalog();
      loadStore();

      if (state.store.active === "incognito") state.store.active = "me";
      if (
        state.store.active !== "me" &&
        !state.personas.has(state.store.active)
      ) {
        state.store.active = "me";
      }
      ensureProfileStore(state.store.active);

      if (dom.year) dom.year.textContent = String(new Date().getFullYear());

      recompute();
      renderGenreChips();
      renderEvidence();
      renderDataset();
      renderImportance();
      renderSampleChips();
      renderAll();
      renderOnboardingGrid();
      bindEvents();
      bindSectionObserver();
      renderTopbarProfile();

      dom.loading.classList.add("is-done");
      window.setTimeout(() => {
        dom.loading.hidden = true;
      }, 350);

      let seen = false;
      try {
        seen = window.sessionStorage.getItem(SESSION_KEY) === "1";
      } catch (error) {
        seen = false;
      }
      if (!seen && state.ratingCount === 0 && window.innerWidth > 760) {
        window.setTimeout(openOnboarding, 850);
      }
    } catch (error) {
      console.error(error);
      dom.loading.classList.add("is-error");
      dom.loading.querySelector("p").textContent =
        "No se pudo cargar el catálogo. Abre la app desde un servidor local (por ejemplo, python -m http.server) o revisa la consola.";
    }
  }

  boot();
})();
