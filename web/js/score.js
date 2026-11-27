// Score tab: predictions against reference forms (the `oxtalign score` verb).

import { openPairDialog } from "./pairview.js";
import { defaultWorkers } from "./pool.js";
import { ACCEPT, csv, download, dropTarget, duration, fmt, h, optionControls, plural, readFiles, stem, toast } from "./util.js";

// CSD refcode = the filename up to the first underscore; a reference also answers to its family
// (QAXMEH24.cif serves QAXMEH_* predictions). Same rule as the CLI.
const refcode = (name) => stem(name).split("_")[0];
const family = (code) => code.replace(/\d+$/, "");

export function initScore(pool, setBusy) {
  const root = document.getElementById("score-root");
  const sets = { preds: [], truths: [] };
  let signal = null, last = null;

  function zone(kind, title, sub) {
    const pick = h("input", { type: "file", accept: ACCEPT, multiple: true, hidden: true, onchange: () => { add(kind, pick.files); pick.value = ""; } });
    const dir = h("input", { type: "file", webkitdirectory: true, hidden: true, onchange: () => { add(kind, dir.files); dir.value = ""; } });
    const body = h("div.drop-empty");
    const box = h("div.drop.bigdrop", body, pick, dir);
    dropTarget(box, (files) => add(kind, files));
    box.render = () => {
      const n = sets[kind].length;
      box.classList.toggle("filled", n > 0);
      body.replaceChildren(
        h("strong", n ? `${plural(n, title.toLowerCase().replace(/s$/, ""))}` : `Drop ${title.toLowerCase()}`),
        n ? h("span.mono", { style: { fontSize: "12px" } }, sets[kind].slice(0, 3).map((f) => f.name).join(", ") + (n > 3 ? `, +${n - 3}` : "")) : h("span", sub),
        h("span", h("button.linklike", { type: "button", onclick: () => pick.click() }, n ? "add files" : "choose files"), " or ",
          h("button.linklike", { type: "button", onclick: () => dir.click() }, "a folder"),
          n ? [" · ", h("button.linklike", { type: "button", onclick: () => { sets[kind] = []; renderAll(); } }, "clear")] : ""));
    };
    return box;
  }
  const zp = zone("preds", "Predictions", "the structures to be scored");
  const zt = zone("truths", "References", "the experimental forms to find");

  const optsEl = h("div.option-grid", { "data-options": "score" });
  const mapping = { mode: "auto" };
  const mapSelect = h("select", { id: "opt-score-map", style: { height: "32px", borderRadius: "8px", border: "1px solid var(--line-2)", background: "var(--page)", padding: "0 8px", maxWidth: "230px" },
    onchange: () => (mapping.mode = mapSelect.value) },
    h("option", { value: "auto" }, "By filename prefix, else all"),
    h("option", { value: "prefix" }, "By filename prefix only"),
    h("option", { value: "all" }, "Every reference"));
  const opts = optionControls(optsEl, { extra: [h("div.opt", h("label", { for: "opt-score-map" }, "References for each prediction"), mapSelect,
    h("small", "Prefix: CAPRYL_seed3.cif is scored against CAPRYL.cif, CAPRYL01.cif, … (the text before the first underscore)."))] });
  const runBtn = h("button.btn.primary", { type: "button", onclick: start }, "Score predictions");
  const count = h("span.count");
  const bar = h("div.filebar", { hidden: true }, count, h("span.grow"), runBtn);
  const prog = h("div.progress", { hidden: true });
  const out = h("div");
  root.append(h("div.two-drops", zp, zt),
    h("div.under-inputs",
      h("div.examples", h("span.label", "Try"), h("button.chip", { type: "button", title: "Fifteen predicted clusters scored against a sixteenth standing in as the reference (no experimental structure is bundled)", onclick: loadExample }, "15 predictions, 1 stand-in reference")),
      h("details.options", h("summary", "Options"), optsEl)),
    bar, prog, out);

  async function add(kind, list) {
    const read = await readFiles(list);
    if (!read.length) { toast("No CIF, PDB or XYZ files in that drop."); return; }
    const have = new Set(sets[kind].map((f) => f.name));
    for (const f of read) if (!have.has(f.name)) sets[kind].push(f);
    renderAll();
  }
  function renderAll() {
    zp.render(); zt.render();
    const p = sets.preds.length, t = sets.truths.length;
    bar.hidden = !(p || t);
    count.textContent = p && t ? `${plural(p, "prediction")} against ${plural(t, "reference")}` : p ? "Add at least one reference" : "Add predictions";
    runBtn.disabled = !(p && t) || !!signal;
  }
  async function loadExample() {
    try {
      const get = async (i) => {
        const res = await fetch(`examples/predicted/CAPRYL_seed${i}_sample_0.cif`);
        if (!res.ok) throw new Error(String(res.status));
        return { name: `CAPRYL_seed${i}.cif`, text: await res.text() };
      };
      const all = await Promise.all(Array.from({ length: 16 }, (_, i) => get(i)));
      sets.truths = [{ ...all[5], name: "CAPRYL.cif" }];
      sets.preds = all.filter((_, i) => i !== 5);
      renderAll();
      start();
    } catch (e) { toast(`Could not load the example (${e.message}). Run web/build.py first.`); }
  }

  function truthsFor(pred, truths, mode) {
    const code = refcode(pred.name);
    const byPrefix = truths.map((t, i) => [t, i]).filter(([t]) => { const c = refcode(t.name); return c === code || family(c) === code; }).map(([, i]) => i);
    if (mode === "all") return truths.map((_, i) => i);
    return byPrefix;
  }

  async function start() {
    if (!sets.preds.length || !sets.truths.length || signal) return;
    const my = (signal = { cancelled: false });
    const preds = [...sets.preds], truths = [...sets.truths], o = { ...opts };
    let mode = mapping.mode;
    if (mode === "auto") mode = preds.some((p) => truthsFor(p, truths, "prefix").length) ? "prefix" : "all";
    const prefix = `s${Date.now().toString(36)}:`;
    if (last) pool.forget(last.prefix).catch(() => {});
    const t0 = performance.now();
    setBusy(true); renderAll();
    const fill = h("i"), left = h("span");
    prog.hidden = false;
    prog.replaceChildren(h("div.progress-track", fill), h("div.progress-meta", left,
      h("button.btn.small", { type: "button", onclick: () => { my.cancelled = true; if (my.group) pool.cancel(my.group); } }, "Cancel")));
    const setProgress = (f, text) => { fill.style.width = `${(f * 100).toFixed(1)}%`; left.textContent = text; };
    out.replaceChildren();
    try {
      const want = Math.min(defaultWorkers(), Math.max(1, Math.ceil(preds.length / 2)));
      setProgress(0.01, pool.workers.length < want ? `Starting ${want} workers (each loads the Python runtime once)` : "Reading structures");
      const workers = await pool.ensure(want);
      const all = [...preds.map((f, i) => ({ key: `${prefix}p${i}`, name: f.name, text: f.text })), ...truths.map((f, i) => ({ key: `${prefix}t${i}`, name: f.name, text: f.text }))];
      const sums = await pool.loadAll(all, { hydrogens: o.hydrogens, workers, signal: my, onProgress: (d, t) => setProgress(0.02 + 0.08 * (d / t), `Reading structures ${d} / ${t}`) });
      if (my.cancelled) throw new Error("cancelled");
      const pSum = sums.slice(0, preds.length), tSum = sums.slice(preds.length);
      const rows = new Array(preds.length).fill(null);
      const jobs = [];
      preds.forEach((p, i) => {
        const ts = truthsFor(p, truths, mode).filter((k) => !tSum[k].error);
        if (pSum[i].error) rows[i] = { status: "load_error", passed: false, n_matched: 0, message: pSum[i].error };
        else if (!ts.length) rows[i] = { status: "no_truth", passed: false, n_matched: 0 };
        else jobs.push({ i, ts });
      });
      let done = 0;
      const total = jobs.length;
      await pool.mapChunks(jobs, (chunk) => ["score", { pred: `${prefix}p${chunk[0].i}`, truths: chunk[0].ts.map((k) => `${prefix}t${k}`), opts: o }], {
        workers, signal: my, targetMs: 0, // one prediction per message
        onChunk: (row, chunk) => {
          rows[chunk[0].i] = { ...row, bestIndex: row.best == null ? null : +row.best.split(":t")[1] };
          setProgress(0.1 + 0.9 * (++done / total), `${done} / ${plural(total, "prediction")}`);
        },
      });
      if (my.cancelled) throw new Error("cancelled");
      prog.hidden = true;
      last = { prefix, preds, truths, rows, opts: o, mode, elapsed: performance.now() - t0, badTruths: tSum.map((s, i) => (s.error ? truths[i].name : null)).filter(Boolean) };
      render(last);
    } catch (e) {
      if (e.message === "cancelled") prog.hidden = true;
      else prog.replaceChildren(h("p.note.err", `Scoring failed: ${e.message}`));
    } finally {
      if (signal === my) signal = null;
      setBusy(false); renderAll();
    }
  }

  function render(r) {
    const n = r.opts.n, need = Math.ceil(n / 2);
    const passed = r.rows.filter((x) => x.passed).length;
    const statusText = { no_truth: "no reference", load_error: "unreadable" };
    const body = h("tbody", r.rows.map((row, i) => {
      const openable = row.bestIndex != null;
      const tr = h("tr", { tabindex: openable ? 0 : -1, title: openable ? "Open the overlay with the best reference" : row.message || "" },
        h("td.file", { title: r.preds[i].name }, r.preds[i].name),
        h("td", h("span.badge." + (row.passed ? "full" : "failed"), row.passed ? "pass" : "fail")),
        h("td.num", `${row.n_matched} / ${n}`),
        h("td.num", row.rmsd_n == null ? "–" : fmt(row.rmsd_n, 3)),
        h("td.num", row.rmsd_1 == null ? "–" : fmt(row.rmsd_1, 3)),
        h("td.file", openable ? r.truths[row.bestIndex].name : "–"),
        h("td", row.clash == null ? "–" : row.clash ? "clash" : "none"),
        h("td", statusText[row.status] || row.status, row.inverted ? " · mirror" : ""));
      if (openable) {
        const open = () => openPairDialog({ pool, a: `${r.prefix}p${i}`, b: `${r.prefix}t${row.bestIndex}`, opts: r.opts, nameA: r.preds[i].name, nameB: r.truths[row.bestIndex].name, pin: 0 });
        tr.addEventListener("click", open);
        tr.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
      }
      return tr;
    }));
    out.replaceChildren(
      h("div.summary-line",
        h("span.big", String(passed), h("span.of", ` / ${r.rows.length}`)),
        h("p", `predictions match a reference: at least ${need} of ${n} molecules within ${r.opts.tol} Å, and no steric clash. `,
          r.mode === "all" ? "Each prediction was compared with every reference. " : "References were chosen by filename prefix. ",
          `Scored in ${duration(r.elapsed)}.`,
          r.badTruths.length ? ` Unreadable references: ${r.badTruths.join(", ")}.` : ""),
        h("button.btn", { type: "button", onclick: () => download("oxtalign_scores.csv", scoreCsv(r), "text/csv") }, "Scores .csv")),
      h("div.table-wrap", h("table.data",
        h("thead", h("tr", h("th", "Prediction"), h("th", "Verdict"), h("th.num", "Matched"), h("th.num", { html: `RMSD<sub>${n}</sub> (Å)` }), h("th.num", { html: "RMSD<sub>1</sub> (Å)" }), h("th", "Best reference"), h("th", "Clash"), h("th", "Status"))),
        body)),
      h("p.fine", "Click a row to open the overlay with its best reference. The CSV has the columns of oxtalign score --csv, plus the capped whole-shell score."));
  }

  function scoreCsv(r) {
    const n = r.opts.n;
    return csv([["file", "csd_refcode", "best_true_refcode", "passed", "clash", "nmatched_1", "rmsd_1", `nmatched_${n}`, `rmsd_${n}`, "status", "inverted", "rmsd_capped"],
      ...r.rows.map((row, i) => [r.preds[i].name, refcode(r.preds[i].name), row.bestIndex == null ? "" : refcode(r.truths[row.bestIndex].name),
        !!row.passed, !!row.clash, row.nmatched_1 || 0, row.rmsd_1 ?? NaN, row.n_matched || 0, row.rmsd_n ?? NaN, row.status, !!row.inverted, row.rmsd_capped ?? NaN])]);
  }

  renderAll();
  return { loadExample };
}
