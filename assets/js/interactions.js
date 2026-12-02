/**
 * Scientific Website Progressive Enhancements — Stage 2 Architecture
 * Project: Semi-Implicit Shallow Water Equations — Casulli (1990)
 *
 * Scope:
 *  1. Responsive horizontal wrappers for scientific tables on narrow viewports.
 *  2. Controlled media switcher for the 3D M2 hydrodynamic cycle viewer
 *     (static high-tide / low-water frames vs. on-demand 9.95 MiB GIF loading).
 *  3. Lightweight fallback figure lightbox only if Quarto's native GLightbox
 *     is not active in the current viewing context.
 *  4. Subpath-safe data loader hook (`window.SWEPortal`) prepared for Stage 3
 *     interactive visualizations consuming `assets/data/results.json`.
 *
 * Numerical solvers are strictly NOT duplicated in JavaScript.
 */
(function () {
  "use strict";

  function wrapResponsiveTables() {
    var tables = document.querySelectorAll("main.content table");
    tables.forEach(function (table) {
      if (
        table.parentElement &&
        (table.parentElement.classList.contains("table-responsive-academic") ||
          table.parentElement.classList.contains("table-responsive"))
      ) {
        return;
      }
      var wrapper = document.createElement("div");
      wrapper.className = "table-responsive-academic";
      table.parentNode.insertBefore(wrapper, table);
      wrapper.appendChild(table);
    });
  }

  function initHydroViewerPanels() {
    var panels = document.querySelectorAll("[data-hydro-viewer]");
    panels.forEach(function (panel) {
      var img = panel.querySelector("[data-hydro-stage-img]");
      var caption = panel.querySelector("[data-hydro-stage-caption]");
      var buttons = panel.querySelectorAll("[data-hydro-src]");
      if (!img || !buttons.length) return;

      buttons.forEach(function (btn) {
        btn.addEventListener("click", function () {
          var nextSrc = btn.getAttribute("data-hydro-src");
          var nextAlt = btn.getAttribute("data-hydro-alt") || img.alt;
          var nextCap = btn.getAttribute("data-hydro-caption") || "";
          if (!nextSrc) return;

          buttons.forEach(function (b) {
            b.classList.remove("is-active");
            b.setAttribute("aria-pressed", "false");
          });
          btn.classList.add("is-active");
          btn.setAttribute("aria-pressed", "true");

          img.setAttribute("src", nextSrc);
          img.setAttribute("alt", nextAlt);
          var parentLink = img.closest("a.glightbox");
          if (parentLink) {
            parentLink.setAttribute("href", nextSrc);
          }
          if (caption && nextCap) {
            caption.textContent = nextCap;
          }
        });
      });
    });
  }

  function initFallbackLightbox() {
    // Defer to Quarto's native GLightbox whenever present
    if (window.GLightbox || document.querySelector("a.glightbox")) {
      return;
    }

    var figs = document.querySelectorAll(
      "main.content figure img:not(.nolightbox)"
    );
    if (!figs.length) return;

    var modal = document.createElement("div");
    modal.className = "swe-lightbox-backdrop";
    modal.setAttribute("role", "dialog");
    modal.setAttribute("aria-modal", "true");
    modal.hidden = true;

    var closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "swe-lightbox-close";
    closeBtn.textContent = "Close (Esc)";

    var modalImg = document.createElement("img");
    modalImg.alt = "";

    var modalCap = document.createElement("div");
    modalCap.className = "swe-lightbox-caption";

    modal.appendChild(closeBtn);
    modal.appendChild(modalImg);
    modal.appendChild(modalCap);
    document.body.appendChild(modal);

    function closeModal() {
      modal.hidden = true;
      modalImg.removeAttribute("src");
    }

    closeBtn.addEventListener("click", closeModal);
    modal.addEventListener("click", function (ev) {
      if (ev.target === modal) closeModal();
    });
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && !modal.hidden) closeModal();
    });

    figs.forEach(function (img) {
      img.style.cursor = "zoom-in";
      img.addEventListener("click", function () {
        modalImg.src = img.currentSrc || img.src;
        modalImg.alt = img.alt || "";
        var fig = img.closest("figure");
        var capEl = fig ? fig.querySelector("figcaption") : null;
        modalCap.textContent = capEl ? capEl.textContent : img.alt || "";
        modal.hidden = false;
      });
    });
  }

  function initFrontispieceScrollFade() {
    var paintingStage = document.getElementById("paintingStage");
    if (!paintingStage) return;

    var fadeEnd = 430;
    var prefersReducedMotion =
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    function updateScrollFade() {
      var scrollTop = window.scrollY || document.documentElement.scrollTop || 0;
      var alpha = Math.max(0, 1 - scrollTop / fadeEnd);
      paintingStage.style.opacity = alpha.toFixed(3);
      if (!prefersReducedMotion) {
        paintingStage.style.transform =
          "translateY(" + Math.min(48, scrollTop * 0.11).toFixed(1) + "px)";
      }
    }

    window.addEventListener("scroll", updateScrollFade, { passive: true });
    window.addEventListener("resize", updateScrollFade);
    updateScrollFade();
  }

  function initLanguageSwitcher() {
    var path = window.location.pathname;
    var currentLang = null;
    if (path.indexOf("/pt-BR/") !== -1 || /\/pt-BR$/.test(path)) {
      currentLang = "pt-BR";
    } else if (path.indexOf("/en/") !== -1 || /\/en$/.test(path)) {
      currentLang = "en";
    }
    if (!currentLang) return;

    try {
      window.localStorage.setItem("swe_preferred_lang", currentLang);
    } catch (e) {}

    var targetLang = currentLang === "pt-BR" ? "en" : "pt-BR";
    var switchedPath = path.replace(
      new RegExp("/" + currentLang + "(?=/|$)"),
      "/" + targetLang
    );

    var links = document.querySelectorAll('a[href*="../pt-BR/"], a[href*="../en/"], a[aria-label*="Switch language"], a[aria-label*="Alternar idioma"]');
    links.forEach(function (link) {
      link.setAttribute("href", switchedPath + (window.location.hash || ""));
      link.addEventListener("click", function () {
        try {
          window.localStorage.setItem("swe_preferred_lang", targetLang);
        } catch (e) {}
      });
    });
  }

  function resolveProjectAsset(relPathFromRoot) {
    var clean = relPathFromRoot.replace(/^\/+/, "");
    var inSubdir = /\/pages\/[^/]*$/.test(window.location.pathname);
    return (inSubdir ? "../" : "") + clean;
  }

  // Stage 3 architectural hook: read-only access to exported notebook metrics
  window.SWEPortal = {
    resolveAsset: resolveProjectAsset,
    loadResultsData: function () {
      var url = resolveProjectAsset("assets/data/results.json");
      return fetch(url).then(function (resp) {
        if (!resp.ok) {
          throw new Error("Failed to load results.json (" + resp.status + ")");
        }
        return resp.json();
      });
    }
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () {
      initLanguageSwitcher();
      initFrontispieceScrollFade();
      wrapResponsiveTables();
      initHydroViewerPanels();
      initFallbackLightbox();
    });
  } else {
    initLanguageSwitcher();
    initFrontispieceScrollFade();
    wrapResponsiveTables();
    initHydroViewerPanels();
    initFallbackLightbox();
  }
})();
