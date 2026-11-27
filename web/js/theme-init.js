// Runs before first paint: a stored theme choice wins over the system's.
try {
  var t = localStorage.getItem("oxtalign-theme");
  if (t) document.documentElement.dataset.theme = t;
} catch (e) { /* storage unavailable */ }
