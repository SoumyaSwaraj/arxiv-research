// Initialise every chart on the page from inline <script type="application/json"> configs.
(function () {
  function applyPalette(cfg) {
    var palette = (window.__BRAND__ && window.__BRAND__.palette) || [];
    if (!palette.length) return cfg;
    var datasets = (cfg.data && cfg.data.datasets) || [];
    datasets.forEach(function (ds, i) {
      if (!ds.borderColor) ds.borderColor = palette[i % palette.length];
      if (!ds.backgroundColor) {
        var c = palette[i % palette.length];
        ds.backgroundColor = (cfg.type === "line" || cfg.type === "scatter")
          ? c + "33"
          : c;
      }
    });
    return cfg;
  }

  function init() {
    if (typeof window.Chart === "undefined") return;
    document.querySelectorAll("[data-chart-config]").forEach(function (el) {
      try {
        var raw = el.getAttribute("data-chart-config");
        var cfg = applyPalette(JSON.parse(raw));
        var canvas = el.querySelector("canvas");
        if (canvas) new window.Chart(canvas.getContext("2d"), cfg);
      } catch (e) {
        console.error("chart init failed", e);
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
