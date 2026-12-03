/**
 * Data-Driven Interactive Scientific Visualizations — Bilingual Edition (en / pt-BR)
 * Project: Semi-Implicit Shallow Water Equations — Casulli (1990)
 *
 * Consumes `assets/data/results.json` exclusively via `window.SWEPortal.loadResultsData()`.
 * Lazy-loads Plotly.js only on pages containing `[data-swe-chart]` containers.
 * Preserves all static figures and tables as progressive-enhancement fallbacks.
 */
(function () {
  "use strict";

  var PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js";

  var PALETTE = {
    navy: "#0D3149",
    cerulean: "#145374",
    teal: "#17575A",
    terracotta: "#8E321E",
    amber: "#A86518",
    ink: "#11161C",
    inkSecondary: "#283648",
    muted: "#5A6672",
    grid: "#D8D0C4",
    bgCanvas: "#FAF8F3",
    panelBg: "#FCFBF7"
  };

  function isPt() {
    if (window.SWEPortal && typeof window.SWEPortal.getLanguage === "function") {
      return window.SWEPortal.getLanguage() === "pt-BR";
    }
    var p = window.location.pathname || "";
    if (p.indexOf("/pt-BR/") !== -1 || /\/pt-BR$/.test(p)) return true;
    var docLang = (document.documentElement.getAttribute("lang") || "").toLowerCase();
    return docLang.indexOf("pt") === 0;
  }

  function tr(enText, ptText) {
    return isPt() ? ptText : enText;
  }

  function fmtInt(n) {
    return Number(n).toLocaleString(isPt() ? "pt-BR" : "en-US");
  }

  function localizeBathyName(raw) {
    if (!isPt()) return raw;
    var map = {
      "Uniform (0.5 m)": "Uniforme (0,5 m)",
      "Uniform (5.0 m)": "Uniforme (5,0 m)",
      "Heterogeneous channel": "Canal heterogêneo"
    };
    return map[raw] || raw;
  }

  function localizeGridName(raw) {
    if (!isPt()) return raw;
    var map = {
      "Coarse (40x20)": "Malha grossa (40×20)",
      "Fine (120x60)": "Malha fina (120×60)"
    };
    return map[raw] || raw;
  }

  function localizeHydroConfig(raw) {
    if (!isPt()) return raw;
    var map = {
      "Coarse (40x20, dt=60 s, tau=30 s)": "Grossa (40×20, Δt=60 s, τ=30 s)",
      "Coarse (40x20, dt=360 s, tau=30 s)": "Grossa (40×20, Δt=360 s, τ=30 s)",
      "Fine (120x60, dt=60 s, tau=15 s)": "Fina (120×60, Δt=60 s, τ=15 s)"
    };
    return map[raw] || raw;
  }

  var plotlyPromise = null;

  function loadPlotly() {
    if (window.Plotly) {
      return Promise.resolve(window.Plotly);
    }
    if (plotlyPromise) {
      return plotlyPromise;
    }
    plotlyPromise = new Promise(function (resolve, reject) {
      var script = document.createElement("script");
      script.src = PLOTLY_CDN;
      script.async = true;
      script.onload = function () {
        if (window.Plotly) {
          resolve(window.Plotly);
        } else {
          reject(new Error("Plotly.js loaded but window.Plotly is undefined."));
        }
      };
      script.onerror = function () {
        reject(new Error("Failed to load Plotly.js from CDN."));
      };
      document.head.appendChild(script);
    });
    return plotlyPromise;
  }

  function baseLayout(opts) {
    return Object.assign(
      {
        separators: isPt() ? ",." : ".,",
        font: {
          family: '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
          size: 12,
          color: PALETTE.inkSecondary
        },
        paper_bgcolor: PALETTE.bgCanvas,
        plot_bgcolor: PALETTE.panelBg,
        margin: { t: 36, r: 24, b: 56, l: 72 },
        hoverlabel: {
          bgcolor: "#FFFFFF",
          bordercolor: PALETTE.navy,
          font: { color: PALETTE.ink, size: 12 }
        },
        legend: {
          orientation: "h",
          yanchor: "bottom",
          y: 1.02,
          xanchor: "left",
          x: 0,
          bgcolor: "rgba(250,248,243,0.85)"
        }
      },
      opts || {}
    );
  }

  function plotConfig() {
    return {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"]
    };
  }

  function axisDefaults(titleText, extra) {
    return Object.assign(
      {
        title: { text: titleText, standoff: 10, font: { size: 12, color: PALETTE.ink } },
        gridcolor: PALETTE.grid,
        gridwidth: 1,
        linecolor: PALETTE.inkSecondary,
        linewidth: 1,
        mirror: true,
        ticks: "outside",
        tickcolor: PALETTE.inkSecondary,
        zeroline: false
      },
      extra || {}
    );
  }

  function setStatus(container, message, isError) {
    var box = container.closest(".swe-viz-card");
    if (!box) return;
    var statusEl = box.querySelector("[data-swe-viz-status]");
    if (!statusEl) return;
    if (!message) {
      statusEl.hidden = true;
      statusEl.textContent = "";
      statusEl.classList.remove("is-error");
      return;
    }
    statusEl.hidden = false;
    statusEl.textContent = message;
    statusEl.classList.toggle("is-error", Boolean(isError));
  }

  /* ========================================================================
   * 1. SPECTRAL ANALYSIS (pages/04_spectral_analysis.qmd)
   * ======================================================================== */
  function initSpectralSensitivity(container, data) {
    var records = data.spectral_sensitivity_courant_bathymetry.records;
    var select = document.getElementById("swe-bathy-select");
    var logToggle = document.getElementById("swe-bathy-log");

    var colorMap = {
      "Uniform (0.5 m)": PALETTE.cerulean,
      "Uniform (5.0 m)": PALETTE.teal,
      "Heterogeneous channel": PALETTE.terracotta
    };

    function render() {
      var selected = select ? select.value : "all";
      var useLog = logToggle ? logToggle.checked : true;
      var bathymetries =
        selected === "all"
          ? ["Uniform (0.5 m)", "Uniform (5.0 m)", "Heterogeneous channel"]
          : [selected];

      var traces = bathymetries.map(function (bathy) {
        var rows = records.filter(function (r) {
          return r.bathymetry === bathy;
        });
        var dispName = localizeBathyName(bathy);
        return {
          name: dispName,
          type: "scatter",
          mode: "lines+markers",
          x: rows.map(function (r) { return r.Cr; }),
          y: rows.map(function (r) { return r.kappa; }),
          line: { color: colorMap[bathy] || PALETTE.navy, width: 2.2 },
          marker: { size: 8, color: colorMap[bathy] || PALETTE.navy },
          customdata: rows.map(function (r) {
            return [r.dt_s, r.lambda_min, r.lambda_max];
          }),
          hovertemplate: isPt()
            ? "<b>" + dispName + "</b><br>" +
              "Número de Courant C<sub>r</sub>: %{x}<br>" +
              "Passo de tempo Δt: %{customdata[0]:.4f} s<br>" +
              "λ<sub>min</sub>: %{customdata[1]:.6f}<br>" +
              "λ<sub>max</sub>: %{customdata[2]:.4f}<br>" +
              "Número de condição κ<sub>2</sub>(A): <b>%{y:.4f}</b><extra></extra>"
            : "<b>" + dispName + "</b><br>" +
              "Courant number C<sub>r</sub>: %{x}<br>" +
              "Time step Δt: %{customdata[0]:.4f} s<br>" +
              "λ<sub>min</sub>: %{customdata[1]:.6f}<br>" +
              "λ<sub>max</sub>: %{customdata[2]:.4f}<br>" +
              "Condition number κ<sub>2</sub>(A): <b>%{y:.4f}</b><extra></extra>"
        };
      });

      var layout = baseLayout({
        xaxis: axisDefaults(
          tr("Courant number C<sub>r</sub>", "Número de Courant C<sub>r</sub>"),
          { tickvals: [2, 8, 20] }
        ),
        yaxis: axisDefaults(
          tr(
            "Spectral condition number κ<sub>2</sub>(A)",
            "Número de condição espectral κ<sub>2</sub>(A)"
          ),
          { type: useLog ? "log" : "linear" }
        )
      });

      window.Plotly.react(container, traces, layout, plotConfig());
      setStatus(container, "", false);
    }

    if (select) select.addEventListener("change", render);
    if (logToggle) logToggle.addEventListener("change", render);
    render();
  }

  function initSpectralRefinement(container, data) {
    var rows = data.spectral_mesh_refinement_fixed_cr8.records;
    var trace = {
      name: tr(
        "Heterogeneous channel (Cr = 8)",
        "Canal heterogêneo (Cr = 8)"
      ),
      type: "scatter",
      mode: "lines+markers+text",
      x: rows.map(function (r) { return r.cells; }),
      y: rows.map(function (r) { return r.kappa; }),
      text: rows.map(function (r) { return r.nx + "×" + r.ny; }),
      textposition: "top center",
      textfont: { size: 11, color: PALETTE.navy },
      line: { color: PALETTE.navy, width: 2.4 },
      marker: { size: 9, color: PALETTE.navy },
      customdata: rows.map(function (r) {
        return [r.nx + "×" + r.ny, r.dx_m, r.dt_s, r.lambda_min, r.lambda_max];
      }),
      hovertemplate: isPt()
        ? "<b>Malha %{customdata[0]}</b> (%{x:,} células)<br>" +
          "Resolução Δx = %{customdata[1]:.1f} m | Δt = %{customdata[2]:.3f} s<br>" +
          "λ<sub>min</sub>: %{customdata[3]:.6f}<br>" +
          "λ<sub>max</sub>: %{customdata[4]:.4f}<br>" +
          "Número de condição κ<sub>2</sub>(A): <b>%{y:.4f}</b><extra></extra>"
        : "<b>Mesh %{customdata[0]}</b> (%{x:,} cells)<br>" +
          "Resolution Δx = %{customdata[1]:.1f} m | Δt = %{customdata[2]:.3f} s<br>" +
          "λ<sub>min</sub>: %{customdata[3]:.6f}<br>" +
          "λ<sub>max</sub>: %{customdata[4]:.4f}<br>" +
          "Condition number κ<sub>2</sub>(A): <b>%{y:.4f}</b><extra></extra>"
    };

    var layout = baseLayout({
      showlegend: false,
      xaxis: axisDefaults(
        tr("Number of grid cells N", "Número de células da malha N"),
        {
          tickvals: rows.map(function (r) { return r.cells; }),
          ticktext: rows.map(function (r) { return fmtInt(r.cells); })
        }
      ),
      yaxis: axisDefaults(
        tr(
          "Condition number κ<sub>2</sub>(A) at fixed C<sub>r</sub> = 8",
          "Número de condição κ<sub>2</sub>(A) para C<sub>r</sub> = 8 fixo"
        ),
        { range: [400, 520] }
      )
    });

    window.Plotly.react(container, [trace], layout, plotConfig());
    setStatus(container, "", false);
  }

  function initSpectralSummary(container, data) {
    var s = data.spectral_summary;
    var labels = [
      "λ<sub>min</sub>(A)",
      "λ<sub>max</sub>(A)",
      "κ<sub>2</sub>(A)",
      "κ<sub>2</sub>(D<sup>-1/2</sup>AD<sup>-1/2</sup>)"
    ];

    var coarseVals = [
      s.coarse.lambda_min_eigvalsh,
      s.coarse.lambda_max_eigvalsh,
      s.coarse.condition_number_kappa2,
      s.coarse.jacobi_scaled_kappa2
    ];
    var fineVals = [
      s.fine.lambda_min_eigvalsh,
      s.fine.lambda_max_eigvalsh,
      s.fine.condition_number_kappa2,
      s.fine.jacobi_scaled_kappa2
    ];

    var coarseLegend = tr("Coarse (40×20, N = 800)", "Grossa (40×20, N = 800)");
    var fineLegend = tr("Fine (120×60, N = 7,200)", "Fina (120×60, N = 7.200)");

    var traces = [
      {
        name: coarseLegend,
        type: "bar",
        x: labels,
        y: coarseVals,
        marker: { color: PALETTE.cerulean },
        hovertemplate: "<b>" + coarseLegend + "</b><br>%{x}: <b>%{y:.6f}</b><extra></extra>"
      },
      {
        name: fineLegend,
        type: "bar",
        x: labels,
        y: fineVals,
        marker: { color: PALETTE.navy },
        hovertemplate: "<b>" + fineLegend + "</b><br>%{x}: <b>%{y:.6f}</b><extra></extra>"
      }
    ];

    var layout = baseLayout({
      barmode: "group",
      xaxis: axisDefaults(
        tr("Dimensionless spectral quantity", "Grandeza espectral adimensional")
      ),
      yaxis: axisDefaults(
        tr("Value (log scale)", "Valor (escala logarítmica)"),
        { type: "log" }
      )
    });

    window.Plotly.react(container, traces, layout, plotConfig());
    setStatus(container, "", false);
  }

  /* ========================================================================
   * 2. ITERATIVE SOLVERS (pages/05_iterative_solvers.qmd)
   * ======================================================================== */
  function initSolversCharts(containers, data) {
    var records = data.solvers_final_benchmark.records;
    var tol = data.solvers_final_benchmark.tolerance;
    var gridSelect = document.getElementById("swe-solver-grid-select");

    var solverColors = {
      "CG": PALETTE.muted,
      "PCG-Jacobi": PALETTE.navy,
      "PCG-SSOR": PALETTE.terracotta,
      "ADI": PALETTE.teal
    };

    function renderAll() {
      var selectedGrid = gridSelect ? gridSelect.value : "Fine (120x60)";
      var dispGrid = localizeGridName(selectedGrid);
      var rows = records.filter(function (r) {
        return r.grid === selectedGrid;
      });
      var ordered = rows.slice().reverse();
      var names = ordered.map(function (r) { return r.solver; });
      var colors = ordered.map(function (r) { return solverColors[r.solver] || PALETTE.navy; });

      if (containers.iterations) {
        window.Plotly.react(
          containers.iterations,
          [
            {
              type: "bar",
              orientation: "h",
              y: names,
              x: ordered.map(function (r) { return r.iterations; }),
              marker: { color: colors },
              text: ordered.map(function (r) {
                return r.iterations + (isPt() ? " iter." : " iter");
              }),
              textposition: "auto",
              hovertemplate:
                "<b>%{y}</b> (" + dispGrid + ")<br>" +
                tr("Iterations", "Iterações") + ": <b>%{x}</b><extra></extra>"
            }
          ],
          baseLayout({
            showlegend: false,
            margin: { t: 24, r: 24, b: 52, l: 105 },
            xaxis: axisDefaults(
              tr(
                "Iterations to convergence (tol = 10<sup>-10</sup>)",
                "Iterações até a convergência (tol = 10<sup>-10</sup>)"
              )
            ),
            yaxis: axisDefaults("")
          }),
          plotConfig()
        );
        setStatus(containers.iterations, "", false);
      }

      if (containers.wallclock) {
        window.Plotly.react(
          containers.wallclock,
          [
            {
              type: "bar",
              orientation: "h",
              y: names,
              x: ordered.map(function (r) { return r.median_time_s; }),
              marker: { color: colors },
              customdata: ordered.map(function (r) { return [r.std_time_s, r.iterations]; }),
              hovertemplate: isPt()
                ? "<b>%{y}</b> (" + dispGrid + ")<br>" +
                  "Tempo mediano de execução: <b>%{x:.6f} s</b><br>" +
                  "Desvio-padrão: ±%{customdata[0]:.6f} s<br>" +
                  "Iterações: %{customdata[1]}<extra></extra>"
                : "<b>%{y}</b> (" + dispGrid + ")<br>" +
                  "Median wall-clock time: <b>%{x:.6f} s</b><br>" +
                  "Standard deviation: ±%{customdata[0]:.6f} s<br>" +
                  "Iterations: %{customdata[1]}<extra></extra>"
            }
          ],
          baseLayout({
            showlegend: false,
            margin: { t: 24, r: 24, b: 52, l: 105 },
            xaxis: axisDefaults(
              tr(
                "Median execution time (s, log scale)",
                "Tempo mediano de execução (s, escala log)"
              ),
              { type: "log" }
            ),
            yaxis: axisDefaults("")
          }),
          plotConfig()
        );
        setStatus(containers.wallclock, "", false);
      }

      if (containers.residuals) {
        window.Plotly.react(
          containers.residuals,
          [
            {
              name: tr("Final relative residual", "Resíduo relativo final"),
              type: "bar",
              x: rows.map(function (r) { return r.solver; }),
              y: rows.map(function (r) { return r.rel_residual; }),
              marker: { color: rows.map(function (r) { return solverColors[r.solver] || PALETTE.navy; }) },
              hovertemplate: isPt()
                ? "<b>%{x}</b> (" + dispGrid + ")<br>" +
                  "Resíduo relativo: <b>%{y:.3e}</b><br>" +
                  "Critério (≤ 1e-10): Atendido<extra></extra>"
                : "<b>%{x}</b> (" + dispGrid + ")<br>" +
                  "Relative residual: <b>%{y:.3e}</b><br>" +
                  "Criterion (≤ 1e-10): Satisfied<extra></extra>"
            }
          ],
          baseLayout({
            showlegend: false,
            xaxis: axisDefaults(tr("Solver", "Solucionador")),
            yaxis: axisDefaults(
              tr(
                "Final relative residual (log scale)",
                "Resíduo relativo final (escala log)"
              ),
              {
                type: "log",
                range: [-11.5, -9.5]
              }
            ),
            shapes: [
              {
                type: "line",
                xref: "paper",
                x0: 0,
                x1: 1,
                yref: "y",
                y0: tol,
                y1: tol,
                line: { color: PALETTE.terracotta, width: 2, dash: "dash" }
              }
            ],
            annotations: [
              {
                xref: "paper",
                x: 0.99,
                yref: "y",
                y: Math.log10(tol),
                text: "tol = 10⁻¹⁰",
                showarrow: false,
                xanchor: "right",
                yanchor: "bottom",
                font: { size: 11, color: PALETTE.terracotta }
              }
            ]
          }),
          plotConfig()
        );
        setStatus(containers.residuals, "", false);
      }
    }

    if (gridSelect) gridSelect.addEventListener("change", renderAll);
    renderAll();
  }

  /* ========================================================================
   * 3. HYDRODYNAMIC AUDIT (pages/06_hydrodinamic_simulation.qmd)
   * ======================================================================== */
  function initHydroHmin(container, data) {
    var records = data.hydrodynamic_120h_audited.records;
    var select = document.getElementById("swe-hydro-config-select");

    function render() {
      var selected = select ? select.value : "all";
      var rows =
        selected === "all"
          ? records
          : records.filter(function (r) { return r.configuration === selected; });

      var xLabels = rows.map(function (r) { return localizeHydroConfig(r.configuration); });
      var traces = [
        {
          name: tr("Baseline H<sub>min</sub> (m)", "H<sub>min</sub> baseline (m)"),
          type: "bar",
          x: xLabels,
          y: rows.map(function (r) { return r.hmin_baseline_m; }),
          marker: { color: PALETTE.cerulean },
          customdata: rows.map(function (r) { return [r.hmin_diff_mm]; }),
          hovertemplate: isPt()
            ? "<b>%{x}</b><br>" +
              "H<sub>min</sub> baseline: <b>%{y:.6f} m</b><br>" +
              "Diferença da auditoria: %{customdata[0]:.3f} mm<extra></extra>"
            : "<b>%{x}</b><br>" +
              "Baseline H<sub>min</sub>: <b>%{y:.6f} m</b><br>" +
              "Audit difference: %{customdata[0]:.3f} mm<extra></extra>"
        },
        {
          name: tr("Corrected H<sub>min</sub> (m)", "H<sub>min</sub> corrigido (m)"),
          type: "bar",
          x: xLabels,
          y: rows.map(function (r) { return r.hmin_corrected_m; }),
          marker: { color: PALETTE.navy },
          customdata: rows.map(function (r) { return [r.hmin_diff_mm]; }),
          hovertemplate: isPt()
            ? "<b>%{x}</b><br>" +
              "H<sub>min</sub> corrigido: <b>%{y:.6f} m</b><br>" +
              "Diferença da auditoria: %{customdata[0]:.3f} mm<extra></extra>"
            : "<b>%{x}</b><br>" +
              "Corrected H<sub>min</sub>: <b>%{y:.6f} m</b><br>" +
              "Audit difference: %{customdata[0]:.3f} mm<extra></extra>"
        }
      ];

      var layout = baseLayout({
        barmode: "group",
        xaxis: axisDefaults(
          tr("Audited 120 h configuration", "Configuração auditada de 120 h")
        ),
        yaxis: axisDefaults(
          tr(
            "Minimum total water depth H<sub>min</sub> (m)",
            "Profundidade total mínima H<sub>min</sub> (m)"
          ),
          { range: [0.068, 0.08] }
        )
      });

      window.Plotly.react(container, traces, layout, plotConfig());
      setStatus(container, "", false);
    }

    if (select) select.addEventListener("change", render);
    render();
  }

  function initHydroDiagnostics(container, data) {
    var records = data.hydrodynamic_120h_audited.records;
    var select = document.getElementById("swe-hydro-diag-select");

    var metrics = {
      rel_mass_error: {
        en: "Relative global mass balance error (dimensionless)",
        pt: "Erro relativo global de conservação de massa (adimensional)",
        color: PALETTE.navy
      },
      max_continuity_residual_m: {
        en: "Maximum local continuity residual (m)",
        pt: "Resíduo máximo de continuidade local (m)",
        color: PALETTE.cerulean
      },
      rel_linear_residual: {
        en: "Maximum linear solver relative residual (dimensionless)",
        pt: "Resíduo relativo máximo do solver linear (adimensional)",
        color: PALETTE.teal
      },
      periodicity_eta_120_vs_108_m: {
        en: "10th-cycle periodicity max |η(120 h) − η(108 h)| (m)",
        pt: "Periodicidade no 10º ciclo máx. |η(120 h) − η(108 h)| (m)",
        color: PALETTE.terracotta
      }
    };

    function render() {
      var key = select ? select.value : "rel_mass_error";
      var meta = metrics[key] || metrics.rel_mass_error;
      var lbl = tr(meta.en, meta.pt);

      var trace = {
        type: "bar",
        x: records.map(function (r) { return localizeHydroConfig(r.configuration); }),
        y: records.map(function (r) { return r[key]; }),
        marker: { color: meta.color },
        hovertemplate:
          "<b>%{x}</b><br>" +
          lbl + ": <b>%{y:.3e}</b><extra></extra>"
      };

      var layout = baseLayout({
        showlegend: false,
        xaxis: axisDefaults(
          tr("Audited 120 h configuration", "Configuração auditada de 120 h")
        ),
        yaxis: axisDefaults(lbl, { type: "log" })
      });

      window.Plotly.react(container, [trace], layout, plotConfig());
      setStatus(container, "", false);
    }

    if (select) select.addEventListener("change", render);
    render();
  }

  /* ========================================================================
   * 4. JAX CPU SCALABILITY (pages/07_results_discussion.qmd)
   * ======================================================================== */
  function initJaxScalability(container, data) {
    var rows = data.jax_cpu_scalability.records;
    var exponent = data.jax_cpu_scalability.empirical_loglog_exponent;
    var expStr = isPt() ? String(exponent).replace(".", ",") : String(exponent);

    var trace = {
      name: tr(
        "JAX CPU (float64, empirical exponent ≈ " + expStr + ")",
        "JAX CPU (float64, expoente empírico ≈ " + expStr + ")"
      ),
      type: "scatter",
      mode: "lines+markers+text",
      x: rows.map(function (r) { return r.cells; }),
      y: rows.map(function (r) { return r.jax_per_step_s; }),
      text: rows.map(function (r) { return r.nx + "×" + r.ny; }),
      textposition: "top left",
      textfont: { size: 11, color: PALETTE.navy },
      line: { color: PALETTE.navy, width: 2.4 },
      marker: { size: 9, color: PALETTE.navy },
      customdata: rows.map(function (r) {
        return [r.nx + "×" + r.ny, r.dx_m, r.jax_compile_plus_run_s, r.jax_warm_12steps_s];
      }),
      hovertemplate: isPt()
        ? "<b>Malha %{customdata[0]}</b> (%{x:,} células, Δx = %{customdata[1]:.1f} m)<br>" +
          "Tempo JAX por passo: <b>%{y:.6f} s</b><br>" +
          "Execução aquecida (12 passos): %{customdata[3]:.6f} s<br>" +
          "Compilação + execução: %{customdata[2]:.4f} s<extra></extra>"
        : "<b>Mesh %{customdata[0]}</b> (%{x:,} cells, Δx = %{customdata[1]:.1f} m)<br>" +
          "JAX time per step: <b>%{y:.6f} s</b><br>" +
          "Warmed 12-step run: %{customdata[3]:.6f} s<br>" +
          "Compile + run: %{customdata[2]:.4f} s<extra></extra>"
    };

    var layout = baseLayout({
      xaxis: axisDefaults(
        tr(
          "Number of grid cells N (log scale)",
          "Número de células da malha N (escala log)"
        ),
        { type: "log" }
      ),
      yaxis: axisDefaults(
        tr(
          "JAX CPU time per step (s, log scale)",
          "Tempo por passo em JAX CPU (s, escala log)"
        ),
        { type: "log" }
      )
    });

    window.Plotly.react(container, [trace], layout, plotConfig());
    setStatus(container, "", false);
  }

  function initNumpyVsJax(container, data) {
    var rows = data.jax_cpu_scalability.records;
    var labels = rows.map(function (r) {
      return r.nx + "×" + r.ny + " (" + fmtInt(r.cells) + ")";
    });

    var traces = [
      {
        name: tr("NumPy 12 steps (s)", "NumPy 12 passos (s)"),
        type: "bar",
        x: labels,
        y: rows.map(function (r) { return r.numpy_12steps_s; }),
        marker: { color: PALETTE.terracotta },
        hovertemplate: isPt()
          ? "<b>%{x}</b><br>NumPy (12 passos): <b>%{y:.6f} s</b><extra></extra>"
          : "<b>%{x}</b><br>NumPy 12 steps: <b>%{y:.6f} s</b><extra></extra>"
      },
      {
        name: tr("JAX CPU warmed 12 steps (s)", "JAX CPU aquecido 12 passos (s)"),
        type: "bar",
        x: labels,
        y: rows.map(function (r) { return r.jax_warm_12steps_s; }),
        marker: { color: PALETTE.navy },
        customdata: rows.map(function (r) {
          var sp = r.speedup_numpy_over_jax
            ? (isPt()
                ? r.speedup_numpy_over_jax.toFixed(2).replace(".", ",") + "×"
                : r.speedup_numpy_over_jax.toFixed(2) + "×")
            : tr("NumPy unavailable", "NumPy não avaliado");
          return [sp];
        }),
        hovertemplate: isPt()
          ? "<b>%{x}</b><br>" +
            "JAX (12 passos): <b>%{y:.6f} s</b><br>" +
            "Speedup: %{customdata[0]}<extra></extra>"
          : "<b>%{x}</b><br>" +
            "JAX 12 steps: <b>%{y:.6f} s</b><br>" +
            "Speedup: %{customdata[0]}<extra></extra>"
      }
    ];

    var annotations = [];
    rows.forEach(function (r, idx) {
      if (r.speedup_numpy_over_jax !== null) {
        var spNum = isPt()
          ? r.speedup_numpy_over_jax.toFixed(2).replace(".", ",")
          : r.speedup_numpy_over_jax.toFixed(2);
        annotations.push({
          x: labels[idx],
          y: Math.log10(Math.max(r.numpy_12steps_s, r.jax_warm_12steps_s)) + 0.18,
          text: spNum + "× speedup",
          showarrow: false,
          font: { size: 11, color: PALETTE.navy }
        });
      } else {
        annotations.push({
          x: labels[idx],
          y: Math.log10(r.jax_warm_12steps_s) + 0.22,
          text: tr("NumPy: not run", "NumPy: não executado"),
          showarrow: false,
          font: { size: 10, color: PALETTE.muted }
        });
      }
    });

    var layout = baseLayout({
      barmode: "group",
      xaxis: axisDefaults(
        tr("Grid resolution (cells)", "Resolução da malha (células)")
      ),
      yaxis: axisDefaults(
        tr(
          "12-step execution time (s, log scale)",
          "Tempo de execução para 12 passos (s, escala log)"
        ),
        { type: "log" }
      ),
      annotations: annotations
    });

    window.Plotly.react(container, traces, layout, plotConfig());
    setStatus(container, "", false);
  }

  function initJaxMemory(container, data) {
    var rows = data.jax_cpu_scalability.records;
    var labels = rows.map(function (r) { return r.nx + "×" + r.ny; });

    var trace = {
      type: "bar",
      x: labels,
      y: rows.map(function (r) { return r.state_memory_mib; }),
      marker: { color: PALETTE.teal },
      text: rows.map(function (r) {
        var s = r.state_memory_mib.toFixed(4);
        return (isPt() ? s.replace(".", ",") : s) + " MiB";
      }),
      textposition: "auto",
      hovertemplate: isPt()
        ? "<b>%{x}</b><br>" +
          "Arranjos primários de estado (η, u, v): <b>%{y:.6f} MiB</b><extra></extra>"
        : "<b>%{x}</b><br>" +
          "Primary state arrays (η, u, v): <b>%{y:.6f} MiB</b><extra></extra>"
    };

    var layout = baseLayout({
      showlegend: false,
      xaxis: axisDefaults(tr("Grid resolution", "Resolução da malha")),
      yaxis: axisDefaults(
        tr(
          "State-array memory footprint (MiB)",
          "Consumo de memória dos arranjos de estado (MiB)"
        )
      )
    });

    window.Plotly.react(container, [trace], layout, plotConfig());
    setStatus(container, "", false);
  }

  /* ========================================================================
   * BOOTSTRAPPER
   * ======================================================================== */
  function bootstrapVisualizations() {
    var chartNodes = document.querySelectorAll("[data-swe-chart]");
    if (!chartNodes.length) return;

    if (!window.SWEPortal || typeof window.SWEPortal.loadResultsData !== "function") {
      chartNodes.forEach(function (node) {
        setStatus(
          node,
          tr(
            "Data loader unavailable; static figures and tables remain below.",
            "Carregador de dados indisponível; figuras estáticas e tabelas permanecem abaixo."
          ),
          true
        );
      });
      return;
    }

    Promise.all([window.SWEPortal.loadResultsData(), loadPlotly()])
      .then(function (results) {
        var data = results[0];
        var byKey = {};
        chartNodes.forEach(function (node) {
          byKey[node.getAttribute("data-swe-chart")] = node;
        });

        if (byKey["spectral-sensitivity"]) initSpectralSensitivity(byKey["spectral-sensitivity"], data);
        if (byKey["spectral-refinement"]) initSpectralRefinement(byKey["spectral-refinement"], data);
        if (byKey["spectral-summary"]) initSpectralSummary(byKey["spectral-summary"], data);

        if (byKey["solver-iterations"] || byKey["solver-wallclock"] || byKey["solver-residuals"]) {
          initSolversCharts(
            {
              iterations: byKey["solver-iterations"],
              wallclock: byKey["solver-wallclock"],
              residuals: byKey["solver-residuals"]
            },
            data
          );
        }

        if (byKey["hydro-hmin"]) initHydroHmin(byKey["hydro-hmin"], data);
        if (byKey["hydro-diagnostics"]) initHydroDiagnostics(byKey["hydro-diagnostics"], data);

        if (byKey["jax-scalability"]) initJaxScalability(byKey["jax-scalability"], data);
        if (byKey["numpy-vs-jax"]) initNumpyVsJax(byKey["numpy-vs-jax"], data);
        if (byKey["jax-memory"]) initJaxMemory(byKey["jax-memory"], data);
      })
      .catch(function (err) {
        var reason = err && err.message ? err.message : tr("offline or blocked asset", "ativo bloqueado ou offline");
        chartNodes.forEach(function (node) {
          setStatus(
            node,
            tr(
              "Interactive chart could not be initialized (" + reason + "). Static figures and tables remain available.",
              "Não foi possível inicializar o gráfico interativo (" + reason + "). As figuras estáticas e tabelas permanecem disponíveis."
            ),
            true
          );
        });
      });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootstrapVisualizations);
  } else {
    bootstrapVisualizations();
  }
})();
