// The result of one pairwise comparison: the verdict, 3D overlay, per-molecule deviations,
// coverage profile, details and downloads. Used by the Compare tab and the score pair dialog.

import { createViewer } from "./viewer.js";
import { csv, download, duration, fmt, h, plural, stem, toast } from "./util.js";

// Result fields this file presents itself; anything else the library returns is listed under
// Details as it comes, so a newer oxtalign shows up without a change here.
const KNOWN = new Set(["rmsd_n", "n", "n_matched", "status", "per_molecule_rmsd", "radius_of_gyration", "rmsd_1",
  "inverted", "central_a", "central_b", "anchor", "rmsd_capped", "bond_preserving", "graphs_differ", "message", "ms"]);

function verdict(r, tol) {
  const k = r.n_matched, n = r.n;
  if (r.status === "full") {
    return r.rmsd_n < 0.3
      ? ["Same packing", `All ${n} molecules of the shell overlay within ${tol} Å, and closely.`]
      : ["Same packing, loosely", `All ${n} molecules overlay within ${tol} Å, but the average deviation is sizeable.`];
  }
  if (r.status === "partial") return ["Partly shared packing", `${k} of ${n} molecules overlay within ${tol} Å; the rest of the shell diverges.`];
  if (k > 1) return ["Different packing", `Only ${k} of ${n} molecules overlay within ${tol} Å.`];
  if (k === 1) return ["Different packing", "The molecules themselves overlay, but none of the neighbours do."];
  return ["No overlay found", "The two structures could not be laid onto each other."];
}

/**
 * Render into `root`. `ctx` = { pool, a, b, opts, nameA, nameB, pin } where a/b are structure keys
 * held by worker `pin`. Returns a disposer.
 */
export function renderPair(root, data, ctx) {
  const { result: r, payload, swapped } = data;
  const tol = ctx.opts.tol;
  let viewer = null;
  const base = `${stem(ctx.nameA)}_vs_${stem(ctx.nameB)}`;
  // With "both directions" the better overlay can be the one of B's shell; then B is the reference
  // in the picture and in the per-molecule list.
  const ref = swapped ? "B" : "A", other = swapped ? "A" : "B";

  // ── headline ──────────────────────────────────────────────────────────
  const [title, sentence] = verdict(r, tol);
  const badges = h("div.badges",
    r.inverted && h("span.badge.plain", { title: "The best overlay maps B onto A through an inversion: the packings are mirror images of each other. For a centrosymmetric packing the direct and inverted fits coincide and this flag is arbitrary." }, "mirror image"),
    ctx.opts.hydrogens && h("span.badge.plain", "with H"),
    ctx.opts.thorough && h("span.badge.plain", "thorough search"));
  const head = h("div.verdict",
    h("div.verdict-text",
      h("h2." + r.status, h("i", { "aria-hidden": "true" }), title),
      h("p", sentence), badges.childNodes.length ? badges : null),
    h("div.stat", h("div.k", "Molecules matched"),
      h("div.v", String(r.n_matched), h("span.of", ` / ${r.n}`))),
    h("div.stat", h("div.k", { html: `RMSD<sub>${r.n}</sub>` }),
      h("div.v", r.rmsd_n == null ? "–" : fmt(r.rmsd_n, 3), r.rmsd_n != null && h("small", "Å"))));
  root.replaceChildren(head);
  if (r.message) root.append(h("p.note", r.message));
  const quiet = [];
  if (r.graphs_differ > 0) {
    const one = r.graphs_differ === 1;
    quiet.push(`${plural(r.graphs_differ, "matched molecule")} ${one ? "has" : "have"} a different bond graph in the two structures (a bond perceived in one and not in the other), so ${one ? "its" : "their"} atoms were paired by position rather than along bonds.`);
  }
  if (swapped) quiet.push("The search on B's shell found the better match. The viewer uses B as the reference.");
  for (const q of quiet) root.append(h("p.aside", q));

  // ── viewer + per-molecule list ────────────────────────────────────────
  const stage = h("div.viewer");
  const shellA = payload.molecules.filter((m) => m.role === "A").sort((x, y) => x.shell_index - y.shell_index);
  const rmsds = shellA.map((m) => m.rmsd);
  const scale = Math.max(tol * 1.6, ...rmsds.filter((x) => x != null).map((x) => Math.min(x, tol * 4)));
  const rows = shellA.map((m) => {
    const v = m.rmsd;
    const row = h("div.bar-row" + (m.matched ? "" : ".miss"), { "data-i": m.shell_index, tabindex: 0,
      title: `Molecule ${m.shell_index + 1}${m.shell_index === 0 ? " (central)" : ""}: ${v == null ? "no match within tolerance" : v.toFixed(3) + " Å"}` },
      h("span.i", String(m.shell_index + 1)),
      h("span.track", v != null && h("span.fill", { style: { width: `${Math.min(100, (v / scale) * 100)}%` } })),
      h("span.val", v == null ? "–" : v > tol * 4 ? `>${(tol * 4).toFixed(0)}` : v.toFixed(2)));
    const on = () => viewer && viewer.setHighlight(m.shell_index);
    const off = () => viewer && viewer.setHighlight(null);
    row.addEventListener("pointerenter", on); row.addEventListener("pointerleave", off);
    row.addEventListener("focus", on); row.addEventListener("blur", off);
    return row;
  });
  const bars = h("div.bars-wrap", h("div.bars", rows),
    h("div.tol-line", { style: { left: `calc(30px + (100% - 84px) * ${tol / scale})` } }));
  const perMol = h("div.card.per-molecule",
    h("h3", "Per-molecule deviation"),
    h("p.sub", `Matched molecules of ${ref}'s shell and their deviations in Å. Hover or focus a row to locate it. Molecule 1 is central.`),
    payload.molecules.some((m) => m.role === "B") ? bars : h("p.sub", "No overlay to measure."),
    payload.molecules.some((m) => m.role === "B") && h("p.tol-cap", `— means unmatched. Dashed line shows the ${tol} Å tolerance.`));

  // ── below: coverage, details, downloads ────────
  const profBody = h("tbody", h("tr", h("td", { colSpan: 3 }, h("span.spinner"), "computing")));
  const profile = h("details.card.coverage",
    h("summary", "Coverage at other tolerances"),
    h("p.sub", "The alignment is refitted independently at 1, 2 and 3 Å."),
    h("table.mini", h("thead", h("tr", h("th", "tolerance"), h("th", "matched"), h("th", { html: `RMSD<sub>${r.n}</sub>` }))), profBody));

  const extra = Object.entries(r).filter(([k, v]) => !KNOWN.has(k) && (typeof v !== "object" || v === null));
  const rg = r.radius_of_gyration || [];
  const pairing = r.bond_preserving == null ? null
    : r.graphs_differ > 0 ? `by position in ${plural(r.graphs_differ, "molecule")}`
    : r.bond_preserving ? "along bonds" : "by position";
  const details = h("div.card",
    h("h3", "Details"),
    h("dl.kv", { style: { marginTop: "10px" } },
      h("dt", { html: "RMSD<sub>1</sub>, central molecule fit" }), h("dd", r.rmsd_1 == null ? "–" : `${fmt(r.rmsd_1, 3)} Å`),
      h("dt", { title: `RMSD over the whole ${r.n}-molecule shell with each molecule's deviation capped at the ${tol} Å tolerance, so an unmatched molecule counts as ${tol} Å instead of dropping out. One continuous number for ranking: 0 is identical, ${tol} is nothing in common.` }, "Whole-shell score, capped"),
      h("dd", r.rmsd_capped == null ? "–" : `${fmt(r.rmsd_capped, 3)} Å`),
      rg[0] != null && [h("dt", "Shell radius of gyration, A / B"), h("dd", `${fmt(rg[0], 2)} / ${fmt(rg[1], 2)} Å`)],
      pairing && [h("dt", { title: "Atoms are paired along the bond graph (bonded atoms map to bonded atoms) or, where the two bond graphs differ, by position." }, "Atoms paired"), h("dd.plain", pairing)],
      extra.map(([k, v]) => [h("dt", k.replace(/_/g, " ")), h("dd", typeof v === "number" ? fmt(v, 4) : String(v))]),
      h("dt", "Computed in"), h("dd", duration(r.ms))));
  const downloads = h("div.card",
    h("h3", "Downloads"),
    h("div.downloads", { style: { marginTop: "12px" } },
      h("button.btn.small", { type: "button", title: "Self-contained interactive viewer: one HTML file that opens anywhere", onclick: () => save("exportHtml", ".html", "text/html") }, "Viewer .html"),
      h("button.btn.small", { type: "button", title: "Two chains (A = reference shell, B = overlaid). B-factor gives the matched molecule’s RMSD, or zero if unmatched.", onclick: () => save("exportPdb", ".pdb", "chemical/x-pdb") }, "Overlay .pdb"),
      h("button.btn.small", { type: "button", onclick: saveCsv }, "Numbers .csv"),
      h("button.btn.small", { type: "button", onclick: () => download(`${base}.json`, JSON.stringify({ a: ctx.nameA, b: ctx.nameB, options: ctx.opts, result: r, overlay_reference: ref, overlay: payload }, null, 1), "application/json") }, "Everything .json")),
    h("p.fine", "Files are generated in this tab and saved straight to your device."));

  root.append(
    h("div.result-grid", stage, perMol),
    h("div.result-below", details, downloads),
    profile);

  viewer = createViewer(stage, payload, {
    ref, other,
    onHover: (idx) => rows.forEach((row) => row.classList.toggle("on", +row.dataset.i === idx)),
  });

  // ── lazy extras ───────────────────────────────────────────────────────
  let disposed = false, profiling = false;
  profile.addEventListener("toggle", async () => {
    if (!profile.open || disposed || profiling) return;
    profiling = true;
    try {
      const rows = await ctx.pool.submit("profile", { a: ctx.a, b: ctx.b, opts: ctx.opts }, { pin: ctx.pin, urgent: true });
      if (!disposed) profBody.replaceChildren(...rows.map((p) => h("tr",
        h("td", `${p.tol.toFixed(0)} Å`), h("td", `${p.n_matched} / ${r.n}`), h("td", p.rmsd_n == null ? "–" : `${fmt(p.rmsd_n, 3)} Å`))));
    } catch (e) {
      if (!disposed) profBody.replaceChildren(h("tr", h("td", { colSpan: 3 }, e.message)));
    }
  });

  async function save(op, ext, type) {
    try {
      download(base + ext, await ctx.pool.submit(op, { payload }, { pin: ctx.pin, urgent: true }), type);
    } catch (e) { toast(`Export failed: ${e.message}`); }
  }
  function saveCsv() {
    download(`${base}.csv`, csv([
      ["a", "b", "n", "n_matched", "rmsd_n", "status", "inverted", "rmsd_1", "rmsd_capped", "graphs_differ", "bond_preserving", "anchor", "tolerance", "search"],
      [ctx.nameA, ctx.nameB, r.n, r.n_matched, r.rmsd_n, r.status, r.inverted, r.rmsd_1, r.rmsd_capped, r.graphs_differ, r.bond_preserving, r.anchor, tol,
        ctx.opts.thorough ? "exhaustive" : "standard"],
      [],
      [`shell_molecule_of_${ref}`, "rmsd", "matched"],
      ...shellA.map((m) => [m.shell_index + 1, m.rmsd, m.matched]),
    ]), "text/csv");
  }

  return () => { disposed = true; viewer && viewer.destroy(); };
}

// ── the dialog used by the score tab ───────────────────────────
let disposeDialog = null;
export async function openPairDialog(ctx) {
  const dlg = document.getElementById("pair-dialog");
  const body = document.getElementById("pair-dialog-body");
  document.getElementById("pair-dialog-title").textContent = `${ctx.nameA}  vs  ${ctx.nameB}`;
  body.replaceChildren(h("p.placeholder", h("span.spinner"), "Computing the overlay"));
  if (!dlg.open) dlg.showModal();
  if (disposeDialog) { disposeDialog(); disposeDialog = null; }
  try {
    const data = await ctx.pool.submit("overlay", { a: ctx.a, b: ctx.b, opts: ctx.opts }, { pin: ctx.pin, urgent: true });
    if (!dlg.open) return;
    disposeDialog = renderPair(body, data, ctx);
  } catch (e) {
    body.replaceChildren(h("p.note.err", e.message));
  }
}
export function initPairDialog() {
  const dlg = document.getElementById("pair-dialog");
  document.getElementById("pair-dialog-close").addEventListener("click", () => dlg.close());
  dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
  dlg.addEventListener("close", () => { if (disposeDialog) { disposeDialog(); disposeDialog = null; } });
}
