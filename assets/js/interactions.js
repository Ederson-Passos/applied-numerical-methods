/**
 * Scientific Website Progressive Enhancements — Bilingual Edition
 * Project: Semi-Implicit Shallow Water Equations — Casulli (1990)
 *
 * Scope:
 *  1. Language switcher with section-preserving URLs, active badge styling,
 *     localStorage persistence, and hreflang/canonical verification.
 *  2. Subpath-safe relative link normalization for shared /docs/ artifacts.
 *  3. Responsive horizontal wrappers for scientific tables on narrow viewports.
 *  4. Controlled media switcher for the 3D M2 hydrodynamic cycle viewer.
 *  5. Lightweight fallback figure lightbox when Quarto's native GLightbox is absent.
 *  6. Subpath-safe data loader hook (`window.SWEPortal`) for interactive charts.
 *
 * Numerical solvers are strictly NOT duplicated in JavaScript.
 */
(function () {
  "use strict";

  function detectLanguage() {
    var path = window.location.pathname || "";
    if (path.indexOf("/pt-BR/") !== -1 || /\/pt-BR$/.test(path)) {
      return "pt-BR";
    }
    if (path.indexOf("/en/") !== -1 || /\/en$/.test(path)) {
      return "en";
    }
    var docLang = (document.documentElement.getAttribute("lang") || "").toLowerCase();
    return docLang.indexOf("pt") === 0 ? "pt-BR" : "en";
  }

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
    if (window.GLightbox || document.querySelector("a.glightbox")) {
      return;
    }

    var figs = document.querySelectorAll(
      "main.content figure img:not(.nolightbox)"
    );
    if (!figs.length) return;

    var isPt = detectLanguage() === "pt-BR";
    var modal = document.createElement("div");
    modal.className = "swe-lightbox-backdrop";
    modal.setAttribute("role", "dialog");
    modal.setAttribute("aria-modal", "true");
    modal.hidden = true;

    var closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "swe-lightbox-close";
    closeBtn.textContent = isPt ? "Fechar (Esc)" : "Close (Esc)";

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

    var fadeEnd = 360;
    var prefersReducedMotion =
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    if (prefersReducedMotion) {
      return;
    }

    function updateScrollFade() {
      var scrollTop = window.scrollY || document.documentElement.scrollTop || 0;
      var alpha = Math.max(0, 1 - scrollTop / fadeEnd);
      paintingStage.style.opacity = alpha.toFixed(3);
      paintingStage.style.transform =
        "translateY(" + Math.min(36, scrollTop * 0.09).toFixed(1) + "px)";
    }

    window.addEventListener("scroll", updateScrollFade, { passive: true });
    window.addEventListener("resize", updateScrollFade);
    updateScrollFade();
  }

  function normalizeSharedArtifactLinks() {
    var inSubdir = /\/pages\/[^/]*$/.test(window.location.pathname || "");
    if (!inSubdir) return;
    var navAndFooterLinks = document.querySelectorAll(
      ".navbar a[href^='../docs/'], footer.footer a[href^='../docs/']"
    );
    navAndFooterLinks.forEach(function (a) {
      var raw = a.getAttribute("href");
      if (raw && raw.indexOf("../docs/") === 0) {
        a.setAttribute("href", "../" + raw);
      }
    });
  }

  function ensureAlternateHreflang(currentLang, switchedPath) {
    if (!document.head) return;
    var origin = window.location.origin || "https://ederson-passos.github.io";
    var curUrl = origin + window.location.pathname;
    var altUrl = origin + switchedPath;
    var enUrl = currentLang === "en" ? curUrl : altUrl;
    var ptUrl = currentLang === "pt-BR" ? curUrl : altUrl;
    var defaultUrl = enUrl.replace(/\/en\/.*$/, "/");

    function upsertLink(rel, hreflang, href) {
      var selector = hreflang
        ? 'link[rel="' + rel + '"][hreflang="' + hreflang + '"]'
        : 'link[rel="' + rel + '"]';
      if (document.head.querySelector(selector)) return;
      var link = document.createElement("link");
      link.setAttribute("rel", rel);
      if (hreflang) link.setAttribute("hreflang", hreflang);
      link.setAttribute("href", href);
      document.head.appendChild(link);
    }

    upsertLink("canonical", null, curUrl);
    upsertLink("alternate", "en", enUrl);
    upsertLink("alternate", "pt-BR", ptUrl);
    upsertLink("alternate", "x-default", defaultUrl);
  }

  function initLanguageSwitcher() {
    var path = window.location.pathname || "";
    var hasLocaleSegment =
      path.indexOf("/pt-BR/") !== -1 ||
      /\/pt-BR$/.test(path) ||
      path.indexOf("/en/") !== -1 ||
      /\/en$/.test(path);
    if (!hasLocaleSegment) return;

    var currentLang = detectLanguage();
    try {
      window.localStorage.setItem("swe_preferred_lang", currentLang);
    } catch (e) {}

    var targetLang = currentLang === "pt-BR" ? "en" : "pt-BR";
    var switchedPath = path.replace(
      new RegExp("/" + currentLang + "(?=/|$)"),
      "/" + targetLang
    );

    ensureAlternateHreflang(currentLang, switchedPath);

    var selector = [
      'a[href*="../pt-BR/"]',
      'a[href*="../../pt-BR/"]',
      'a[href*="../en/"]',
      'a[href*="../../en/"]',
      'a[aria-label*="Switch language"]',
      'a[aria-label*="Alternar idioma"]'
    ].join(", ");

    var links = document.querySelectorAll(selector);
    links.forEach(function (link) {
      function updateTargetHref() {
        var suffix = (window.location.search || "") + (window.location.hash || "");
        link.setAttribute("href", switchedPath + suffix);
      }

      updateTargetHref();
      window.addEventListener("hashchange", updateTargetHref);

      if (link.classList.contains("nav-link")) {
        link.classList.add("swe-lang-pill");
        link.innerHTML =
          '<span class="swe-lang-opt' +
          (currentLang === "en" ? " is-current" : "") +
          '">EN</span>' +
          '<span class="swe-lang-sep">|</span>' +
          '<span class="swe-lang-opt' +
          (currentLang === "pt-BR" ? " is-current" : "") +
          '">PT-BR</span>';
      }

      link.addEventListener("click", function () {
        updateTargetHref();
        try {
          window.localStorage.setItem("swe_preferred_lang", targetLang);
        } catch (e) {}
      });
    });
  }

  function resolveProjectAsset(relPathFromRoot) {
    var clean = relPathFromRoot.replace(/^\/+/, "");
    var p = window.location.pathname || "";
    var inSubdir = /\/pages\/[^/]*$/.test(p);
    if (inSubdir) {
      return "../" + clean;
    }
    if (/\/(en|pt-BR)$/.test(p)) {
      var seg = p.split("/").pop();
      return seg + "/" + clean;
    }
    return clean;
  }

  window.SWEPortal = {
    getLanguage: detectLanguage,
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

  function bootAll() {
    initLanguageSwitcher();
    normalizeSharedArtifactLinks();
    initFrontispieceScrollFade();
    wrapResponsiveTables();
    initHydroViewerPanels();
    initFallbackLightbox();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootAll);
  } else {
    bootAll();
  }
})();
