/* ==========================================================================
   StreamFlix Lab · interacciones del sitio
   Sin dependencias: menú móvil, progreso de lectura, animaciones y copiado.
   ========================================================================== */

(function () {
  "use strict";

  /* URL del repositorio publicado. */
  var REPO_URL = "https://github.com/jinmyangel00-max/streamflix-recommender";

  document.querySelectorAll(".repo-link").forEach(function (link) {
    link.href = REPO_URL;
    link.target = "_blank";
    link.rel = "noopener";
  });

  var year = document.getElementById("year");
  if (year) year.textContent = String(new Date().getFullYear());

  /* ------------------------------------------------------------ Menú móvil */

  var menuBtn = document.getElementById("menuBtn");
  var nav = document.getElementById("nav");

  function closeMenu() {
    if (!nav || !menuBtn) return;
    nav.classList.remove("open");
    menuBtn.setAttribute("aria-expanded", "false");
    menuBtn.setAttribute("aria-label", "Abrir menú");
    document.body.style.overflow = "";
  }

  function toggleMenu() {
    if (!nav || !menuBtn) return;
    var open = nav.classList.toggle("open");
    menuBtn.setAttribute("aria-expanded", String(open));
    menuBtn.setAttribute("aria-label", open ? "Cerrar menú" : "Abrir menú");
    document.body.style.overflow = open ? "hidden" : "";
  }

  if (menuBtn) menuBtn.addEventListener("click", toggleMenu);

  if (nav) {
    nav.querySelectorAll("a").forEach(function (link) {
      link.addEventListener("click", closeMenu);
    });
  }

  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") closeMenu();
  });

  window.addEventListener("resize", function () {
    if (window.innerWidth > 900) closeMenu();
  });

  /* ------------------------------------------------- Progreso y cabecera */

  var header = document.querySelector(".site-header");
  var progress = document.getElementById("progress");

  function onScroll() {
    var scrollTop = window.scrollY || document.documentElement.scrollTop;
    var height = document.documentElement.scrollHeight - window.innerHeight;
    var ratio = height > 0 ? (scrollTop / height) * 100 : 0;

    if (progress) progress.style.width = Math.min(100, ratio) + "%";
    if (header) header.classList.toggle("scrolled", scrollTop > 12);
  }

  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  /* --------------------------------------------------- Reveal al hacer scroll */

  var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var revealItems = Array.prototype.slice.call(document.querySelectorAll(".reveal"));

  if (reducedMotion || !("IntersectionObserver" in window)) {
    revealItems.forEach(function (item) {
      item.classList.add("visible");
    });
  } else {
    var revealObserver = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (!entry.isIntersecting) return;
          entry.target.classList.add("visible");
          revealObserver.unobserve(entry.target);
        });
      },
      { rootMargin: "0px 0px -8% 0px", threshold: 0.08 }
    );

    revealItems.forEach(function (item) {
      revealObserver.observe(item);
    });
  }

  /* ------------------------------------------------------ Navegación activa */

  var sections = Array.prototype.slice.call(document.querySelectorAll("main section[id]"));
  var navLinks = Array.prototype.slice.call(document.querySelectorAll('.nav a[href^="#"]'));

  if ("IntersectionObserver" in window && sections.length) {
    var sectionObserver = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (!entry.isIntersecting) return;
          var id = entry.target.getAttribute("id");
          navLinks.forEach(function (link) {
            var active = link.getAttribute("href") === "#" + id;
            link.style.color = active ? "#ffffff" : "";
            link.style.background = active && !link.classList.contains("nav-cta")
              ? "rgba(255,255,255,0.06)"
              : "";
          });
        });
      },
      { rootMargin: "-45% 0px -50% 0px", threshold: 0 }
    );

    sections.forEach(function (section) {
      sectionObserver.observe(section);
    });
  }

  /* --------------------------------------------------------- Copiar comandos */

  var copyBtn = document.getElementById("copyBtn");
  var commands = document.getElementById("commands");

  if (copyBtn && commands) {
    copyBtn.addEventListener("click", function () {
      var text = commands.textContent || "";
      var done = function () {
        copyBtn.textContent = "Copiado";
        copyBtn.classList.add("copied");
        window.setTimeout(function () {
          copyBtn.textContent = "Copiar";
          copyBtn.classList.remove("copied");
        }, 1800);
      };

      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(done).catch(fallback);
      } else {
        fallback();
      }

      function fallback() {
        var area = document.createElement("textarea");
        area.value = text;
        area.setAttribute("readonly", "");
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.appendChild(area);
        area.select();
        try {
          document.execCommand("copy");
          done();
        } catch (error) {
          copyBtn.textContent = "Selecciona el texto";
        }
        document.body.removeChild(area);
      }
    });
  }

  /* ------------------------------------------- Año y enlaces de informe */

  document.querySelectorAll('a[href="informe.html"]').forEach(function (link) {
    if (!link.getAttribute("target")) {
      link.target = "_blank";
      link.rel = "noopener";
    }
  });
})();
