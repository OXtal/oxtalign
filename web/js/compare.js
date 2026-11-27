// Compare tab: two structure slots, examples, options, and the result.

import { renderPair } from "./pairview.js";
import { ACCEPT, describe, dropTarget, h, isStructureFile, optionControls, toast } from "./util.js";

const EXAMPLES = [
  { label: "Same packing", a: "examples/cod/aspirin_form_I_90K.cif", b: "examples/cod/aspirin_form_I_300K.cif",
    title: "Aspirin form I measured at 90 K and at 300 K: one packing, slightly expanded (COD 4506597, 7050902)" },
  { label: "Partly shared", a: "examples/cod/aspirin_form_I_90K.cif", b: "examples/cod/aspirin_form_II.cif",
    title: "Aspirin forms I and II: the same layers, stacked differently (COD 4506597, 1515581)" },
  { label: "Different packing", a: "examples/cod/paracetamol_form_I.cif", b: "examples/cod/paracetamol_form_II.cif",
    title: "Paracetamol forms I and II: two polymorphs with unrelated packings (COD 2104364, 4510931)" },
];

export function initCompare(pool) {
  const root = document.getElementById("tab-compare");
  const resultEl = document.getElementById("compare-result");
  const slots = {};
  let gen = 0, dispose = null, runSeq = 0, exampleSeq = 0;

  const opts = optionControls(root.querySelector("[data-options]"), {
    onChange: (_, key) => {
      if (key === "hydrogens") { for (const s of Object.values(slots)) if (s.file) s.parse(); }
      else run();
    },
  });

  function makeSlot(el, id, label, colorVar) {
    const slot = { id, file: null, key: null, summary: null, state: "empty" };
    let fileSeq = 0;
    const box = h("div.drop", { "data-id": id });
    const input = h("input", { type: "file", accept: ACCEPT, hidden: true, onchange: () => { if (input.files[0]) take(input.files[0]); input.value = ""; } });
    el.append(box, input);

    const tag = () => h("div.drop-tag", h("i", { style: { background: `var(${colorVar})` } }), label);
    function render() {
      box.classList.toggle("filled", slot.state !== "empty" && slot.state !== "paste");
      box.classList.toggle("bad", slot.state === "error");
      if (slot.state === "empty") {
        box.replaceChildren(tag(), h("div.drop-empty",
          h("div.btn-row",
            h("button.btn", { type: "button", onclick: () => input.click() }, "Choose file"),
            h("button.linklike", { type: "button", onclick: () => { clearExample(); slot.state = "paste"; render(); } }, "paste text")),
          h("span", "Or drop a CIF, PDB or XYZ here")));
      } else if (slot.state === "paste") {
        const ta = h("textarea", { placeholder: "Paste the contents of a CIF, PDB or XYZ file", spellcheck: false, "aria-label": `Structure ${id.toUpperCase()} as text` });
        box.replaceChildren(tag(), ta, h("div.paste-row",
          h("button.btn.small.primary", { type: "button", onclick: () => {
            if (!ta.value.trim()) return;
            set({ name: `pasted-${id}`, text: ta.value });
          } }, "Use this"),
          h("button.btn.small", { type: "button", onclick: () => { slot.state = "empty"; render(); } }, "Cancel")));
        ta.focus();
      } else {
        box.replaceChildren(tag(),
          h("button.icon-btn.clear", { type: "button", "aria-label": `Remove structure ${id.toUpperCase()}`, title: "Remove", onclick: clear },
            h("span", { html: '<svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true"><path d="M3 3l10 10M13 3L3 13" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>' })),
          h("div.drop-file",
            h("div.name", { title: slot.file.name }, slot.file.name),
            slot.state === "parsing" ? h("div.meta", h("span.spinner"), pool.primary.info ? "Reading" : "Waiting for the runtime to load")
              : slot.state === "error" ? h("div.meta.err", slot.error)
              : h("div.meta", describe(slot.summary)),
            slot.state !== "parsing" && h("button.linklike.replace", { type: "button", onclick: () => input.click() }, "Replace file")));
      }
    }
    async function take(file) {
      if (file.size > 40e6) { toast("That file is larger than 40 MB; not a single crystal structure?"); return; }
      clearExample();
      const seq = ++fileSeq;
      try {
        const text = await file.text();
        if (fileSeq === seq) set({ name: file.name, text }, { silent: true });
      } catch (e) {
        if (fileSeq === seq) toast(`Could not read ${file.name}: ${e.message}`);
      }
    }
    function set(file, { silent = false } = {}) {
      fileSeq++;
      slot.file = file;
      if (!silent) clearExample();
      return slot.parse();
    }
    slot.parse = async () => {
      const mine = ++gen;
      slot.gen = mine;
      slot.state = "parsing"; slot.summary = null;
      const old = slot.key;
      slot.key = `c:${id}:${mine}`;
      render(); showPlaceholder();
      try {
        const s = await pool.submit("add", { key: slot.key, name: slot.file.name, text: slot.file.text, hydrogens: opts.hydrogens }, { pin: 0, urgent: true });
        if (slot.gen !== mine) return;
        slot.summary = s; slot.state = "ready";
      } catch (e) {
        if (slot.gen !== mine) return;
        slot.state = "error"; slot.error = e.message.replace(/^\w*(Error|Exception):\s*/, "").replace(/\/work\/\d+\//g, "");
      } finally {
        drop(old);
      }
      render();
      run();
    };
    function clear() {
      fileSeq++;
      slot.gen = ++gen;
      drop(slot.key);
      slot.key = null;
      slot.file = null; slot.summary = null; slot.state = "empty";
      clearExample(); render(); showPlaceholder();
    }
    function drop(key) {
      if (key) pool.submit("drop", { keys: [key] }, { pin: 0 }).catch(() => {});
    }
    slot.set = set;
    dropTarget(box, (files) => {
      const good = files.filter((f) => isStructureFile(f.name));
      const list = good.length ? good : files;
      if (!list.length) return;
      // Two files dropped on one slot fill both.
      if (list.length >= 2) { slots.a.take(list[0]); slots.b.take(list[1]); } else take(list[0]);
    });
    slot.take = take;
    render();
    return slot;
  }

  slots.a = makeSlot(root.querySelector('[data-slot="a"]'), "a", "Structure A", "--a");
  slots.b = makeSlot(root.querySelector('[data-slot="b"]'), "b", "Structure B", "--b");

  function showPlaceholder() {
    runSeq++;
    if (dispose) { dispose(); dispose = null; }
    const have = [slots.a, slots.b].filter((s) => s.file).length;
    const message = have === 2
      ? h("p.placeholder", h("span.spinner"), pool.primary.info ? "Reading structures" : "Waiting for the runtime")
      : have === 1 ? h("p.placeholder", "Add the second structure to compare.") : null;
    resultEl.replaceChildren(...(message ? [message] : []));
  }

  async function run() {
    if (slots.a.state !== "ready" || slots.b.state !== "ready") {
      if ([slots.a, slots.b].some((s) => s.state === "error")) {
        runSeq++;
        resultEl.replaceChildren(h("p.placeholder", "One of the structures could not be read."));
      }
      return;
    }
    const seq = ++runSeq;
    if (dispose) { dispose(); dispose = null; }
    resultEl.replaceChildren(h("p.placeholder", h("span.spinner"), "Comparing"));
    const o = { ...opts };
    const ctx = { pool, a: slots.a.key, b: slots.b.key, opts: o, nameA: slots.a.file.name, nameB: slots.b.file.name, pin: 0 };
    try {
      const data = await pool.submit("overlay", { a: ctx.a, b: ctx.b, opts: o }, { pin: 0, urgent: true });
      if (seq !== runSeq) return;
      dispose = renderPair(resultEl, data, ctx);
    } catch (e) {
      if (seq !== runSeq) return;
      resultEl.replaceChildren(h("p.note.err", e.message));
    }
  }

  // ── examples ──────────────────────────────────────────────────────────
  const exRoot = document.getElementById("examples");
  const chips = EXAMPLES.map((ex) => {
    const chip = h("button.chip", { type: "button", "aria-pressed": "false", title: ex.title, onclick: async () => {
      const seq = ++exampleSeq;
      chips.forEach((c) => c.setAttribute("aria-pressed", String(c === chip)));
      try {
        const [a, b] = await Promise.all([ex.a, ex.b].map(async (url) => {
          const res = await fetch(url);
          if (!res.ok) throw new Error(`${url}: ${res.status}`);
          return { name: url.split("/").pop(), text: await res.text() };
        }));
        if (seq !== exampleSeq) return;
        slots.a.set(a, { silent: true });
        slots.b.set(b, { silent: true });
      } catch (e) {
        if (seq !== exampleSeq) return;
        clearExample();
        toast(`Could not load the example (${e.message}).`);
      }
    } }, ex.label);
    return chip;
  });
  exRoot.append(...chips);
  function clearExample() {
    exampleSeq++;
    chips.forEach((c) => c.setAttribute("aria-pressed", "false"));
  }

  showPlaceholder();
  return { loadExample: (i) => chips[i].click() };
}
