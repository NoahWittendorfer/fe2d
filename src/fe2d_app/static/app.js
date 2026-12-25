"use strict";
const $ = (id) => document.getElementById(id);
/** Element with attributes, listeners (onclick: f) and children */
function h(tag, attributes = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attributes)) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v === true) e.setAttribute(k, "");
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  e.append(...children.flat().filter((c) => c != null));
  return e;
}
/** "0,3" and "0.3" are both accepted; NaN if it is no number */
const parse = (text) => (String(text ?? "").trim() === "" ? NaN : Number(String(text).trim().replace(/\s/g, "").replace(",", ".")));
function format(x, digits = 4) {
  if (!Number.isFinite(x)) return "–";
  if (x === 0) return "0";
  const a = Math.abs(x);
  if (a < 1e-3 || a >= 1e7) return x.toExponential(Math.max(0, digits - 2)).replace("e", " · 10^").replace("^+", "^").replace(/\^(-?\d+)/, (_, n) => [...n].map((c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c] ?? "⁻").join("")).replace("-", "−");
  const decimals = Math.max(0, digits - 1 - Math.floor(Math.log10(a)));
  const [whole, part] = a.toFixed(decimals).split(".");
  return (x < 0 ? "−" : "") + whole.replace(/\B(?=(\d{3})+$)/g, whole.length > 4 ? "\u202f" : "") + (part && Number(part) ? "." + part.replace(/0+$/, "") : "");
}
const niceStep = (x) => { const p = 10 ** Math.floor(Math.log10(x)); return [1, 2, 5, 10].find((m) => m * p >= x * 0.999) * p; };

/* --- data ------------------------------------------------------------------------------------------------------------ */
const MATERIALS = {                                       // typical values, E [MPa], Gc [N/mm]
  steel: { name: "Structural steel S355", E: 210000, nu: 0.3, yield: 355, for: ["linear", "large"] },
  aluminium: { name: "Aluminium 6061-T6", E: 69000, nu: 0.33, yield: 276, for: ["linear", "large"] },
  concrete: { name: "Concrete", E: 30000, nu: 0.2, Gc: 0.1, for: ["linear", "small"] },
  pmma: { name: "Acrylic glass (PMMA)", E: 3000, nu: 0.36, Gc: 0.33, for: ["linear", "small"] },
  glass: { name: "Glass", E: 70000, nu: 0.22, Gc: 0.008, for: ["linear", "small"] },
  rubber: { name: "Soft rubber", E: 0.6975, nu: 0.49, Gc: 2.159, for: ["linear", "large", "rubber"] },
};
const ANALYSES = [
  ["linear", "Small deformation", "Stiff parts. Fast, linear elastic."],
  ["large", "Large deformation", "Soft parts that bend or stretch a lot."],
  ["fracture", "Crack growth", "Shows where a crack runs and at what force."],
];
const TYPES = [["free", "Free"], ["clamped", "Clamped"], ["fix_x", "Held in x"], ["fix_y", "Held in y"], ["force", "Force"], ["pressure", "Pressure"], ["displacement", "Displacement"]];
const FIELDS = {
  u: ["Displacement", "mm"], d: ["Damage", ""], mises: ["Stress, von Mises", "MPa"], s1: ["Largest principal stress", "MPa"],
  s11: ["Stress σ in x", "MPa"], s22: ["Stress σ in y", "MPa"], s12: ["Shear stress τ", "MPa"], ux: ["Displacement in x", "mm"], uy: ["Displacement in y", "mm"],
};
const SIGNED = new Set(["s1", "s11", "s22", "s12", "ux", "uy"]);
const ICONS = {
  plate: "M3 11H35V19H3Z", tapered: "M3 6L35 11V19L3 24Z", hole: "M4 4H34V26H4ZM19 10a5 5 0 1 0 .01 0Z",
  bracket: "M7 3H15V15Q15 19 19 19H33V27H7Z", notched: "M6 3H32V27H6V16L19 15L6 14Z",
};
const base = (more) => ({ analysis: "linear", plane: "stress", thickness: "10", fineness: "medium", fracture: { model: "small", split: "amor", path: "straight", l: "3" }, ...more });
const pick = (key) => { const { E, nu, Gc } = MATERIALS[key]; return { preset: key, E: String(E), nu: String(nu), Gc: String(Gc ?? 1) }; };
const EXAMPLES = [
  ["Cantilever beam", "Steel, end load. Bending stress and deflection.", () => base({ shape: { kind: "plate", L: "200", H: "20" }, material: pick("steel"),
    edges: { left: { type: "clamped" }, right: { type: "force", Fx: "", Fy: "-1000" } } })],
  ["Plate with a hole", "Pulled steel plate. The stress more than doubles at the hole.", () => base({ thickness: "5", shape: { kind: "hole", W: "100", H: "60", D: "20", x: "50", y: "30" },
    material: pick("steel"), edges: { left: { type: "clamped" }, right: { type: "force", Fx: "20000", Fy: "" } } })],
  ["L-bracket", "Aluminium. Compare different fillet radii.", () => base({ shape: { kind: "bracket", W: "100", H: "100", b: "25", r: "10" }, material: pick("aluminium"),
    edges: { top: { type: "clamped" }, right: { type: "force", Fx: "", Fy: "-2000" } } })],
  ["Rubber strip", "Bends far beyond what linear theory can describe.", () => base({ analysis: "large", plane: "strain", shape: { kind: "plate", L: "100", H: "10" }, material: pick("rubber"),
    edges: { left: { type: "clamped" }, right: { type: "force", Fx: "", Fy: "-0.15" } } })],
  ["Cracked acrylic plate", "A notched plate is pulled until it breaks.", () => base({ analysis: "fracture", thickness: "5", shape: { kind: "notched", W: "100", H: "100", a: "50" }, material: pick("pmma"),
    edges: { bottom: { type: "clamped" }, top: { type: "displacement", ux: "", uy: "0.3" } } })],
  ["Tearing rubber sheet", "Left half of a sheet with two notches. Takes a minute or two.", () => base({ analysis: "fracture", thickness: "3", shape: { kind: "notched", W: "40", H: "200", a: "28" }, material: pick("rubber"),
    fracture: { model: "rubber", split: "amor", path: "straight", l: "2" }, edges: { bottom: { type: "clamped" }, right: { type: "fix_x" }, top: { type: "displacement", ux: "0", uy: "50" } } })],
];
const DEFAULT_EDGES = {
  plate: ["left", "right", "y"], tapered: ["left", "right", "y"], hole: ["left", "right", "x"], bracket: ["top", "right", "y"], notched: ["bottom", "top", "y"],
};

/* --- state ------------------------------------------------------------------------------------------------------------ */
let catalogue, project, renderer;
let preview = null, previewText = "", selected = null, hovered = null;
let job = null;                                            // {id, state, mesh, fields, frames, notes, values: Map, project, ...}
let mode = "model", frame = 0, follow = true, playing = null, stale = false;
const show = { field: null, warp: null, mesh: false, bands: true, cut: true, limit: "" };
const view = { scale: 1, x: 0, y: 0 };
const kindOf = (p = project) => (p.analysis === "fracture" ? p.fracture.model : p.analysis);
const isSupport = (type) => ["clamped", "fix_x", "fix_y"].includes(type);
const edgeOf = (name) => project.edges[name] || (project.edges[name] = { type: "free" });
const colours = () => { const s = getComputedStyle(document.documentElement), c = (n) => s.getPropertyValue(n).trim();
  return { ink: c("--ink"), ink2: c("--ink-2"), support: c("--support"), load: c("--load"), part: c("--part"), partLine: c("--part-line"), ground: c("--ground"), grid: c("--grid"), gridStrong: c("--grid-strong"), accent: c("--accent") }; };
const themeName = () => document.documentElement.dataset.theme || "light";

async function api(path, data) {
  const answer = await fetch(path, data === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
  const content = await answer.json().catch(() => ({}));
  if (!answer.ok) throw Object.assign(new Error(content.error || "The program did not answer correctly."), { status: answer.status });
  return content;
}
/** The project with numbers instead of texts, as the calculation expects it; empty fields stay empty */
function payload() {
  const convert = (v) => (typeof v === "string" && v.trim() !== "" && Number.isFinite(parse(v)) ? parse(v) : v);
  const deep = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, v && typeof v === "object" ? deep(v) : k === "name" ? v : convert(v)]));
  const out = deep(project);
  if (project.analysis === "fracture") out.plane = project.fracture.model === "rubber" ? "stress" : "strain";
  return out;
}

/* --- input form ----------------------------------------------------------------------------------------------------------- */
function field(label, unit, get, set, { zero = false, any = false, placeholder = "" } = {}) {
  const input = h("input", { inputmode: "decimal", value: get() ?? "", placeholder, "aria-label": label });
  const box = h("span", { class: "unit" }, input, h("em", {}, unit));
  const check = () => { const x = parse(input.value), empty = input.value.trim() === "";
    const ok = any ? empty || Number.isFinite(x) : zero ? x >= 0 : x > 0;
    box.classList.toggle("bad", !ok); input.setAttribute("aria-invalid", String(!ok)); };
  input.addEventListener("input", () => { set(input.value); check(); changed(); });
  check();
  return h("label", { class: "field" }, h("span", {}, label), box);
}
const radio = (items, current, set, cls) => h("div", { class: cls, role: "radiogroup" }, items.map(([key, label]) =>
  h("button", { type: "button", role: "radio", "aria-checked": String(key === current), onclick: () => { set(key); rebuild(); } }, label)));

function rebuild() { form(); changed(); }

function form() {
  const shape = catalogue[project.shape.kind], fracture = project.analysis === "fracture", rubberSheet = fracture && project.fracture.model === "rubber";
  const large = project.analysis === "large", thin = project.plane === "stress";
  $("name").value = project.name || "";
  $("shapes").replaceChildren(...Object.entries(catalogue).map(([key, s]) => {
    const b = h("button", { type: "button", role: "radio", "aria-checked": String(key === project.shape.kind), "aria-label": s.name, title: s.name, onclick: () => chooseShape(key) });
    b.innerHTML = `<svg viewBox="0 0 38 30" aria-hidden="true"><path fill-rule="evenodd" d="${ICONS[key]}"/></svg>`;
    return b;
  }));
  $("shapeFields").replaceChildren(h("p", { class: "shapeName", style: "grid-column:1/-1;margin:0" }, shape.name),
    ...shape.parameters.map((p) => field(p.label, "mm", () => project.shape[p.key], (v) => { project.shape[p.key] = v; }, { zero: p.key === "r" })));

  $("analysis").replaceChildren(...ANALYSES.map(([key, name, text]) => h("button", { type: "button", role: "radio", "aria-checked": String(key === project.analysis), onclick: () => chooseAnalysis(key) }, h("strong", {}, name), h("span", {}, text))));
  const more = [];
  if (fracture) {
    more.push(radio([["small", "Brittle solid"], ["rubber", "Rubber sheet"]], project.fracture.model, (m) => { project.fracture.model = m; fitMaterial(); }, "segments wide"));
    more.push(h("div", { class: "fields" }, field("Thickness", "mm", () => project.thickness, (v) => { project.thickness = v; }), field("Crack width l", "mm", () => project.fracture.l, (v) => { project.fracture.l = v; showStrength(); })));
    more.push(h("p", { class: "hint", id: "strength" }));
    if (project.shape.kind === "notched") more.push(h("label", { class: "field" }, h("span", {}, "Crack path"), select([["straight", "Straight ahead of the notch (fast)"], ["unknown", "Unknown, fine mesh everywhere (slow)"]], project.fracture.path, (v) => { project.fracture.path = v; changed(); })));
    if (!rubberSheet) more.push(h("label", { class: "field" }, h("span", {}, "What drives the crack"), select([["amor", "Expansion and shear"], ["miehe", "Tensile strain only"]], project.fracture.split, (v) => { project.fracture.split = v; changed(); })));
  } else {
    more.push(radio([["stress", "Thin part"], ["strain", "Thick part"]], project.plane, (v) => { project.plane = v; }, "segments wide"));
    more.push(h("p", { class: "hint" }, large ? (thin ? "Rubber sheet: free to get thinner, volume stays constant." : "No strain through the thickness.") : thin ? "Free to contract through the thickness (plane stress)." : "No strain through the thickness (plane strain)."));
    more.push(h("div", { class: "fields" }, field("Thickness", "mm", () => project.thickness, (v) => { project.thickness = v; })));
  }
  $("analysisFields").replaceChildren(h("div", { class: "stack" }, more));

  const m = project.material, set = (key) => (v) => { m[key] = v; if (m.preset !== "own") { m.preset = "own"; $("material").querySelector("select").value = "own"; } showStrength(); };
  const presets = Object.entries(MATERIALS).filter(([, x]) => x.for.includes(kindOf())).map(([key, x]) => [key, x.name]);
  const needsNu = !(rubberSheet || (large && thin));
  $("material").replaceChildren(h("div", { class: "stack" }, h("label", { class: "field" }, h("span", {}, "Preset with typical values"), select([...presets, ["own", "Own values"]], m.preset, (v) => { if (v !== "own") project.material = pick(v); else m.preset = "own"; rebuild(); })),
    h("div", { class: "fields" }, field("Young's modulus E", "MPa", () => m.E, set("E")), needsNu ? field("Poisson's ratio ν", "", () => m.nu, set("nu"), { zero: true }) : null, fracture ? field("Toughness Gc", "N/mm", () => m.Gc, set("Gc")) : null)));

  $("edges").replaceChildren(...Object.entries(shape.edges).map(([name, label]) => edgeRow(name, label)));
  if (fracture && Object.keys(shape.edges).some((n) => ["force", "pressure"].includes(edgeOf(n).type)))
    $("edges").prepend(h("p", { class: "hint" }, "Crack growth needs a displacement instead of a force: the part is pulled step by step until it breaks."));
  $("mesh").replaceChildren(radio([["coarse", "Coarse"], ["medium", "Medium"], ["fine", "Fine"]], project.fineness, (v) => { project.fineness = v; }, "segments wide"), h("p", { class: "hint", id: "meshInfo", style: "margin-top:8px" }, previewText));
  showStrength();
}
const select = (items, current, set) => h("select", { onchange: (e) => set(e.target.value) }, items.map(([key, label]) => h("option", { value: key, selected: key === current }, label)));

/** AT2: peak stress of a bar without a notch, sqrt(27 E Gc / (256 l)) */
function showStrength() {
  const p = $("strength");
  if (!p) return;
  const [E, Gc, l] = [parse(project.material.E), parse(project.material.Gc), parse(project.fracture.l)];
  const strength = Math.sqrt((27 * E * Gc) / (256 * l));
  p.textContent = "The crack is smeared over about 2 l. " + (project.fracture.model === "small" && strength > 0 ? `With these values the material tears at about ${format(strength, 2)} MPa where there is no notch.` : "A smaller l is more accurate and slower.");
}

function edgeRow(name, label) {
  const e = edgeOf(name), on = selected === name;
  const row = h("div", { class: `edge ${on ? "on" : ""} ${e.type === "free" ? "" : isSupport(e.type) ? "support" : "load"}`, "data-edge": name, onmouseenter: () => { hovered = name; draw(); }, onmouseleave: () => { hovered = null; draw(); } },
    h("div", { class: "row" }, h("button", { type: "button", onclick: () => choose(on ? null : name), "aria-expanded": String(on) }, label),
      h("select", { "aria-label": `${label}: support or load`, onchange: (ev) => { e.type = ev.target.value; selected = name; rebuild(); } }, TYPES.filter(([t]) => project.analysis !== "fracture" || !["force", "pressure"].includes(t) || t === e.type).map(([t, text]) => h("option", { value: t, selected: t === e.type }, text)))));
  if (on || ["force", "pressure", "displacement"].includes(e.type)) {
    const two = (keys, unit, hint, placeholder) => h("div", { class: "more" }, h("div", { class: "fields" }, field("In x →", unit, () => e[keys[0]], (v) => { e[keys[0]] = v; }, { any: true, placeholder }), field("In y ↑", unit, () => e[keys[1]], (v) => { e[keys[1]] = v; }, { any: true, placeholder })), h("p", { class: "hint" }, hint));
    if (e.type === "force") row.append(two(["Fx", "Fy"], "N", "Total force, spread evenly over the edge. Negative values point left or down.", "0"));
    if (e.type === "displacement") row.append(two(["ux", "uy"], "mm", "An empty field leaves that direction free.", "free"));
    if (e.type === "pressure") row.append(h("div", { class: "more" }, h("div", { class: "fields" }, field("Pressure", "MPa", () => e.p, (v) => { e.p = v; })), h("p", { class: "hint" }, "Positive values push against the part. 1 MPa = 1 N/mm².")));
  }
  return row;
}

function choose(name) {
  selected = name;
  form();
  draw();
  if (name) document.querySelector(`[data-edge="${name}"]`)?.scrollIntoView({ block: "nearest", behavior: "smooth" });
}
function defaultEdges() {
  const [support, load, axis] = DEFAULT_EDGES[project.shape.kind], fracture = project.analysis === "fracture";
  const size = Math.min(...catalogue[project.shape.kind].parameters.map((p) => parse(project.shape[p.key])).filter((x) => x > 0));
  project.edges = { [support]: { type: "clamped" }, [load]: fracture ? { type: "displacement", ux: "", uy: "", ["u" + axis]: String(Number((size / 200).toPrecision(2))) } : { type: "force", Fx: "", Fy: "", ["F" + axis]: axis === "y" && load === "right" ? "-100" : "100" } };
}
function chooseShape(kind) {
  if (kind === project.shape.kind) return;
  project.shape = { kind, ...Object.fromEntries(catalogue[kind].parameters.map((p) => [p.key, String(p.value)])) };
  const given = [...EXAMPLES.map(([name]) => name), ...Object.values(catalogue).map((x) => x.name), "", undefined];
  if (given.includes(project.name)) project.name = catalogue[kind].name;      // a name of your own stays
  selected = null;
  defaultEdges();
  fitCrackWidth();
  rebuild();
  fitNext = true;
}
function chooseAnalysis(key) {
  const before = project.analysis;
  project.analysis = key;
  fitMaterial();
  if ((key === "fracture") !== (before === "fracture")) { defaultEdges(); if (key === "fracture") fitCrackWidth(); }
  rebuild();
}
function fitMaterial() {                                   // a preset that suits the calculation
  const preset = MATERIALS[project.material.preset];
  if (preset && !preset.for.includes(kindOf())) project.material = pick({ linear: "steel", large: "rubber", small: "pmma", rubber: "rubber" }[kindOf()]);
}
function fitCrackWidth() {
  const s = project.shape, area = s.kind === "notched" ? Math.min(parse(s.W), parse(s.H)) ** 2 : parse(s.W ?? s.L) * parse(s.b ?? s.H ?? s.H1);
  if (area > 0) project.fracture.l = String(Number((Math.sqrt(area) / 30).toPrecision(1)));
}

/* --- changes and preview ---------------------------------------------------------------------------------------------------- */
let timer = null, request = 0, fitNext = false;
function changed() {
  try { localStorage.setItem("project", JSON.stringify(project)); } catch { /* private mode */ }
  if (job && job.state !== "running" && !stale) { stale = true; output(); }
  if (mode === "result" && job?.state !== "running") setMode("model");
  message(null);
  clearTimeout(timer);
  timer = setTimeout(updatePreview, 220);
  draw();
}
async function updatePreview() {
  if (job?.state === "running") return;
  const id = ++request;
  try {
    const mesh = await api("api/mesh", payload());
    if (id !== request) return;
    const first = !preview;
    preview = mesh;
    previewText = `${format(mesh.elems.length, 6)} elements, ${mesh.elems[0].length} nodes each. Size ${format(mesh.h, 2)} mm${project.analysis === "fracture" ? " along the crack" : ""}.`;
    if (project.analysis === "fracture" && mesh.elems.length > 12000) previewText += " This can take several minutes.";
    if (mode === "model") { renderer.setMesh(mesh); if (first || fitNext) fit(); fitNext = false; }
  } catch (error) {
    if (id !== request) return;
    if (error.status === 409) { timer = setTimeout(updatePreview, 300); return; }
    previewText = error.message;
  }
  const info = $("meshInfo");
  if (info) info.textContent = previewText;
  draw();
}
function message(text) { $("message").hidden = !text; $("message").textContent = text || ""; }

/* --- calculation -------------------------------------------------------------------------------------------------------------- */
async function calculate() {
  if (job?.state === "running") { await api("api/cancel", {}).catch(() => {}); return; }
  message(null);
  play(false);
  clearTimeout(timer);
  request++;
  const sent = payload();
  let id;
  try { id = (await api("api/solve", sent)).id; } catch (error) { message(error.message); return; }
  attach(id, sent);
}
/** Follow a running calculation */
function attach(id, sent) {
  job = { id, state: "running", mesh: null, fields: null, frames: [], notes: [], values: new Map(), project: sent, previous: job };
  stale = false; frame = 0; follow = true; show.warp = null; show.limit = "";
  running(true);
  poll();
}
async function poll() {
  const j = job;
  let status;
  try { status = await api(`api/status?from=${j.frames.length}&mesh=${j.mesh ? 0 : 1}`); }
  catch { running(false); j.state = "failed"; message("The connection to the program was lost. Start fe2d again."); return; }
  if (j !== job) return;
  if (status.id !== j.id) { j.state = "failed"; running(false); message("Another window has started a calculation."); return; }
  if (status.mesh && !j.mesh) { Object.assign(j, { mesh: status.mesh, monitor: status.monitor, direction: status.direction }); }
  Object.assign(j, { fields: status.fields, notes: status.notes, seconds: status.seconds });
  j.frames.push(...status.frames);
  const { state } = status;
  $("progressText").textContent = `${status.progress || "Working"} · ${Math.round(status.seconds)} s`;
  const track = document.querySelector(".track");
  track.classList.toggle("unknown", status.fraction == null);
  track.firstElementChild.style.width = status.fraction == null ? "" : `${100 * status.fraction}%`;
  if (status.frames.length) {
    if (mode !== "result") { setMode("result"); fit(); }
    if (follow) { await setFrame(j.frames.length - 1, true); if (following) fit(); } else player();
    output();
  }
  j.state = state;
  if (state === "running") { setTimeout(poll, 200); return; }
  running(false);
  if (state === "failed") message(status.error);
  if (!j.frames.length) {                                  // nothing to show: keep the last result
    job = j.previous; stale = true;
    if (state === "cancelled") message("Calculation stopped.");
    setMode("model");
  } else {
    if (state === "cancelled") j.notes = [...j.notes, { level: "warning", text: "Stopped before the full load. The steps up to there are shown." }];
    delete j.previous;
    setMode("result");
    await setFrame(j.frames.length - 1, false);
    if (following) fit();
  }
  output();
  updatePreview();
}
function running(on) {
  $("calculate").textContent = on ? "Stop" : "Calculate";
  $("progress").hidden = !on;
  $("progressText").textContent = "Starting";
  for (const e of $("form").querySelectorAll("input, select, button")) e.disabled = on;
  for (const id of ["open", "examples"]) $(id).disabled = on;
}

/* --- results -------------------------------------------------------------------------------------------------------------------- */
function setMode(next) {
  if (next === "result" && !job?.frames.length) next = "model";
  mode = next;
  for (const b of $("view").children) { b.setAttribute("aria-selected", String(b.dataset.view === mode)); b.disabled = b.dataset.view === "result" && !job?.frames.length; }
  const result = mode === "result";
  $("resultTools").hidden = $("legend").hidden = !result;
  $("stale").hidden = !(result && stale);
  if (result) {
    renderer.setMesh(job.mesh);
    const names = job.fields.includes("d") ? ["d", "u", "s1", "s11", "s22", "s12", "ux", "uy"] : ["mises", "u", "s1", "s11", "s22", "s12", "ux", "uy"];
    if (!names.includes(show.field)) show.field = names[0];
    $("field").replaceChildren(...names.map((n) => h("option", { value: n, selected: n === show.field }, FIELDS[n][0])));
    $("cutLabel").hidden = !job.fields.includes("d");
    applyFrame();
  } else { play(false); if (preview) renderer.setMesh(preview); }
  player();
  draw();
}
async function setFrame(i, live) {
  const j = job;
  frame = Math.max(0, Math.min(i, j.frames.length - 1));
  if (!j.values.has(frame)) {
    const k = frame, answer = await fetch(`api/frame?job=${j.id}&i=${k}`);
    if (!answer.ok) { message("This result is no longer available. Calculate again."); return; }
    j.values.set(k, new Float32Array(await answer.arrayBuffer()));
    if (j !== job || k !== frame) return;
  }
  applyFrame();
  player();
  draw();
  if (!live) output();
}
function values(name, i = frame) {
  const data = job.values.get(i), n = job.mesh.nodes.length, row = (k) => data.subarray(k * n, (k + 1) * n);
  if (!data) return null;
  if (name === "u") { const [x, y] = [row(0), row(1)]; return x.map((v, k) => Math.hypot(v, y[k])); }
  return row(job.fields.indexOf(name));
}
function applyFrame() {
  if (mode !== "result" || !job.values.has(frame)) return;
  const x = values("ux"), y = values("uy"), u = new Float32Array(2 * x.length);
  x.forEach((v, k) => { u[2 * k] = v; u[2 * k + 1] = y[k]; });
  renderer.setFrame(u, values(show.field), job.fields.includes("d") ? values("d") : null);
}
/** Smallest and largest value over all steps, so that the colours can be compared; symmetric for signed fields */
function range() {
  const k = job.fields.indexOf(show.field), limit = parse(show.limit);
  let low = 0, high = show.field === "u" ? Math.max(...job.frames.map((f) => f.u_max)) : Math.max(...job.frames.map((f) => f.high[k]));
  if (show.field === "d") high = 1;
  if (SIGNED.has(show.field)) { high = Math.max(Math.abs(high), Math.abs(Math.min(...job.frames.map((f) => f.low[k])))); low = -high; }
  if (limit > 0) { high = limit; if (low < 0) low = -limit; }
  return high > low ? [low, high] : [low, low + 1];
}
const size = () => { const n = (job && mode === "result" ? job.mesh : preview)?.nodes; if (!n) return [0, 0, 1, 1]; const xs = n.map((p) => p[0]), ys = n.map((p) => p[1]); const m = (f, a) => a.reduce((p, q) => f(p, q)); return [m(Math.min, xs), m(Math.min, ys), m(Math.max, xs), m(Math.max, ys)]; };
/** Deformation scale: true size if it is visible, otherwise a round factor so that the largest displacement is about 8 % of the part */
function automaticWarp() {
  const u = Math.max(...job.frames.map((f) => f.u_max)), [x0, y0, x1, y1] = size(), length = Math.max(x1 - x0, y1 - y0);
  if (!u || u > 0.04 * length) return 1;
  const s = (0.08 * length) / u, p = 10 ** Math.floor(Math.log10(s));
  return [5, 2, 1].find((m) => m * p <= s) * p;
}
const warp = () => show.warp ?? automaticWarp();
const largestWarp = () => 5 * Math.max(1, automaticWarp());

function player() {
  const many = mode === "result" && job.frames.length > 1;
  $("player").hidden = !many;
  $("stage").classList.toggle("hasPlayer", many);
  if (!many) return;
  $("step").max = job.frames.length - 1;
  $("step").value = frame;
  $("stepText").textContent = `Step ${frame} of ${job.frames.length - 1} · ${format(100 * job.frames[frame].t, 3)} % load`;
}
function play(on) {
  if (playing) { clearTimeout(playing); playing = null; }
  $("play").textContent = on ? "❚❚" : "▶"; $("play").setAttribute("aria-label", on ? "Pause" : "Play");
  if (!on) return;
  const next = async () => {
    if (frame >= job.frames.length - 1) { play(false); output(); return; }
    await setFrame(frame + 1, true); markChart();
    if (playing) playing = setTimeout(next, Math.max(60, Math.min(250, 5000 / job.frames.length)));
  };
  playing = setTimeout(next, 0);
}

function output() {
  const out = $("output"), text = (t) => document.createTextNode(t);
  if (!job?.frames.length) {
    out.replaceChildren(h("h2", {}, "Results"), h("div", { class: "empty" }, h("p", {}, "Nothing calculated yet."), h("ol", {}, h("li", {}, "Choose a shape and its size."), h("li", {}, "Clamp one edge and load another."), h("li", {}, "Press Calculate."))));
    return;
  }
  const j = job, f = j.frames[frame], fracture = j.fields.includes("d"), last = j.frames.length - 1, sections = [];
  const names = catalogue[j.project.shape.kind].edges, figures = h("dl", { class: "figures", style: "margin:0" });
  const figure = (label, value, unit, note) => figures.append(h("div", {}, h("dt", {}, label), h("dd", {}, h("span", { class: "big" }, value, h("small", {}, unit)), note ? h("p", {}, note) : null)));
  if (fracture) {
    const peak = j.frames.reduce((a, b) => (b.force > a.force ? b : a));
    figure("Largest force", format(peak.force), "N", `at a displacement of ${format(peak.displacement)} mm`);
  }
  figure("Largest displacement", format(f.u_max), "mm", null);
  let atClamp = false, stress = null;
  if (!fracture && j.values.has(frame)) {
    const v = values("mises"), k = v.reduce((a, x, i) => (x > v[a] ? i : a), 0), p = j.mesh.nodes[k];
    stress = v[k];
    atClamp = Object.entries(j.project.edges).some(([n, e]) => ["clamped", "displacement"].includes(e.type) && j.mesh.edges[n]?.some((s) => s.includes(k)));
    const limit = MATERIALS[j.project.material.preset]?.yield;
    figure("Largest von Mises stress", format(stress), "MPa", `at x = ${format(p[0], 3)}, y = ${format(p[1], 3)} mm` + (limit ? ` · ${format((100 * stress) / limit, 2)} % of the yield strength` : ""));
  }
  sections.push(h("section", {}, h("h2", {}, last > 0 ? `Results at step ${frame}` : "Results"), stale ? h("p", { class: "hint", style: "margin:-6px 0 10px" }, "For the input before your last change.") : null, figures));
  if (last > 0) sections.push(h("section", {}, h("h3", {}, j.monitor ? `Force and displacement, ${names[j.monitor].toLowerCase()}` : "Load and displacement"), h("div", { class: "chart", id: "chart" })));
  const row = (n, [x, y]) => h("tr", {}, h("td", {}, n), h("td", {}, format(x)), h("td", {}, format(y)));
  const [a0, b0, a1, b1] = size(), stressScale = f.high[j.fields.indexOf(fracture ? "s1" : "mises")];
  const small = Math.max(...Object.values(f.reactions).flat().map(Math.abs), 1e-3 * stressScale * j.project.thickness * Math.max(a1 - a0, b1 - b0)) * 1e-6, clean = (v) => v.map((x) => (Math.abs(x) < small ? 0 : x));
  const table = h("table", {}, h("tr", {}, h("th", {}, "in N"), h("th", {}, "x"), h("th", {}, "y")), ...Object.entries(f.reactions).map(([n, v]) => row(names[n], clean(v))), ...Object.entries(f.applied).map(([n, v]) => row(`${names[n]} (load)`, clean(v))));
  sections.push(h("section", {}, h("h3", {}, "Forces on the part"), table));
  const notes = remarks(j, f, stress, atClamp);
  if (notes.length) sections.push(h("section", {}, h("h3", {}, "Good to know"), h("ul", { class: "notes" }, notes.map((n) => h("li", { class: n.level }, n.text)))));
  sections.push(h("section", {}, h("h3", {}, "Export"), h("div", { class: "exports" }, h("button", { onclick: savePicture }, "Picture"), h("button", { onclick: saveTable }, "Table"), h("button", { title: "This step for ParaView", onclick: saveStep }, "ParaView")),
    h("p", { class: "hint", style: "margin-top:10px" }, `Calculated in ${format(j.seconds, 2)} s with ${format(j.mesh.elems.length, 6)} elements.`)));
  out.replaceChildren(...sections);
  chart();
}

function remarks(j, f, stress, atClamp) {
  const p = j.project, out = j.notes.map((n) => ({ level: n.level, text: n.text })), add = (level, text) => out.push({ level, text });
  const smallest = Math.min(...["L", "W", "H", "H1", "H2", "b"].map((key) => p.shape[key]).filter((x) => x > 0));
  const limit = MATERIALS[p.material.preset]?.yield;
  if (p.analysis === "linear" && f.u_max > 0.1 * smallest) add("warning", "The displacement is large compared with the part. Choose Large deformation for a reliable result.");
  if (stress > limit) add("warning", `The stress exceeds the yield strength of ${limit} MPa. The real part would deform permanently; this calculation stays elastic.`);
  const sharp = p.shape.kind === "notched" || (p.shape.kind === "bracket" && p.shape.r === 0);
  if (p.analysis !== "fracture" && sharp) add("info", "At a perfectly sharp corner the stress grows with every finer mesh. Its peak value there has no meaning." + (p.shape.kind === "bracket" ? " Give the corner a fillet radius." : ""));
  else if (atClamp) add("info", "The peak lies at a rigidly held edge, where the calculated stress depends on the mesh. Judge the part some distance away from it.");
  if (p.analysis === "fracture") {
    add("info", `The mesh makes the material about ${Math.round((50 * j.mesh.h) / p.fracture.l)} % tougher than entered.`);
    add("info", "A smeared crack is an approximation. Compared with Griffith's theory, the acrylic example breaks at a displacement 25 % too large and a rubber sheet 19 % too small.");
    if (p.fracture.model === "small") add("info", "Assumes a thick part without strain through the thickness, and a brittle material.");
  }
  return out;
}

/* --- force-displacement curve --------------------------------------------------------------------------------------------------- */
let chartScale = null;
function chart() {
  const box = $("chart");
  if (!box) return;
  const W = Math.max(220, box.clientWidth), H = 178, m = { l: 46, r: 10, t: 10, b: 36 }, fs = job.frames, svg = (t, a, ...c) => { const e = document.createElementNS("http://www.w3.org/2000/svg", t); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); e.append(...c); return e; };
  const extent = (key) => { const v = fs.map((f) => f[key]), lo = Math.min(0, ...v), hi = Math.max(0, ...v); return hi > lo ? [lo, hi] : [0, 1]; };
  const [x0, x1] = extent("displacement"), [y0, y1] = extent("force");
  const X = (x) => m.l + ((x - x0) / (x1 - x0)) * (W - m.l - m.r), Y = (y) => H - m.b - ((y - y0) / (y1 - y0)) * (H - m.t - m.b);
  const ticks = (a, b, n) => { const s = niceStep((b - a) / n), out = []; for (let k = Math.ceil(a / s - 1e-9); k * s <= b * (1 + 1e-9); k++) out.push(k * s); return out; };
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": "Force over displacement" });
  for (const t of ticks(y0, y1, 4)) root.append(svg("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), stroke: "var(--line)" }), svg("text", { x: m.l - 7, y: Y(t) + 4, "text-anchor": "end" }, format(t, 3)));
  for (const t of ticks(x0, x1, 4)) root.append(svg("text", { x: X(t), y: H - m.b + 16, "text-anchor": "middle" }, format(t, 3)));
  root.append(svg("text", { x: W - m.r, y: H - 4, "text-anchor": "end" }, "Displacement in mm"), svg("text", { x: 4, y: H - 4 }, job.monitor ? "Force in N ↑" : "Load ↑"));
  root.append(svg("polyline", { points: fs.map((f) => `${X(f.displacement).toFixed(1)},${Y(f.force).toFixed(1)}`).join(" "), fill: "none", stroke: "var(--accent)", "stroke-width": 2, "stroke-linejoin": "round" }));
  root.append(svg("circle", { id: "chartMark", r: 5, fill: "var(--accent)", stroke: "var(--panel)", "stroke-width": 2 }));
  const tip = h("div", { class: "tip", hidden: true });
  const nearest = (ev) => { const r = root.getBoundingClientRect(), px = ((ev.clientX - r.left) / r.width) * W, py = ((ev.clientY - r.top) / r.height) * H; let best = 0, d = Infinity; fs.forEach((f, i) => { const q = Math.hypot(X(f.displacement) - px, 0.5 * (Y(f.force) - py)); if (q < d) { d = q; best = i; } }); return best; };
  root.addEventListener("mousemove", (ev) => { const i = nearest(ev), f = fs[i]; tip.hidden = false; tip.textContent = `${format(f.displacement)} mm, ${format(f.force)}${job.monitor ? " N" : ""}`; const w = tip.offsetWidth; tip.style.left = `${Math.max(0, Math.min(W - w, X(f.displacement) - w / 2))}px`; tip.style.top = `${Math.max(-8, Y(f.force) - 38)}px`; });
  root.addEventListener("mouseleave", () => { tip.hidden = true; });
  root.addEventListener("click", (ev) => { follow = false; play(false); setFrame(nearest(ev), false); });
  chartScale = { X, Y };
  box.replaceChildren(root, tip);
  markChart();
}
function markChart() {
  const c = $("chartMark");
  if (!c || !chartScale) return;
  c.setAttribute("cx", chartScale.X(job.frames[frame].displacement));
  c.setAttribute("cy", chartScale.Y(job.frames[frame].force));
}

/* --- drawing ------------------------------------------------------------------------------------------------------------------------ */
let pending = false, following = true;                    // following: the view is adjusted until the user moves it
function draw() { if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; paint(); }); } }
const toScreen = (x, y) => [view.x + view.scale * x, view.y - view.scale * y];

function segments(mesh, name, u = null, s = 0) {
  const at = (i) => toScreen(mesh.nodes[i][0] + (u ? s * u[2 * i] : 0), mesh.nodes[i][1] + (u ? s * u[2 * i + 1] : 0)), out = [];
  // one continuous line: the edges run around the body, but their list can be in the opposite order
  let edges = mesh.edges[name];
  if (edges.length > 1 && edges[0][1] !== edges[1][0]) edges = [...edges].reverse();
  for (const [a, b, mid] of edges) for (const [p, q] of mid === undefined ? [[a, b]] : [[a, mid], [mid, b]]) {
    const [x0, y0] = at(p), [x1, y1] = at(q), length = Math.hypot(x1 - x0, y1 - y0) || 1;
    out.push({ x0, y0, x1, y1, nx: -(y1 - y0) / length, ny: (x1 - x0) / length });     // body on the left, y points down on the screen
  }
  return out;
}
function outline(g, list, colour, width, dash = []) {
  g.save(); g.strokeStyle = colour; g.lineWidth = width; g.lineCap = "round"; g.setLineDash(dash); g.beginPath();
  let last = null;
  for (const s of list) { if (!last || Math.hypot(s.x0 - last.x1, s.y0 - last.y1) > 0.01) g.moveTo(s.x0, s.y0); g.lineTo(s.x1, s.y1); last = s; }
  g.stroke(); g.restore();
}

function paint() {
  const stage = $("stage"), W = stage.clientWidth, H = stage.clientHeight, ratio = devicePixelRatio || 1;
  for (const c of [$("paper"), $("gl"), $("overlay")]) if (c.width !== Math.round(W * ratio) || c.height !== Math.round(H * ratio)) { c.width = Math.round(W * ratio); c.height = Math.round(H * ratio); }
  const g = $("overlay").getContext("2d"), c = colours(), result = mode === "result" && job.values.has(frame);
  const theme = RAMPS[themeName()], kind = show.field === "d" ? "damage" : SIGNED.has(show.field) ? "diverging" : "sequential";
  if (result) {
    renderer.setRamp(theme[kind]);
    renderer.draw(view, W, H, { warp: warp(), range: range(), bands: show.bands && show.field !== "d" ? (kind === "diverging" ? 13 : 12) : 0, cut: show.cut && job.fields.includes("d"), lines: show.mesh ? { colour: themeName() === "dark" ? "#0f1719" : "#17242b", alpha: 0.35 } : null });
  } else renderer.draw(view, W, H, { plain: c.part, lines: { colour: c.partLine, alpha: Math.min(1, Math.max(0.15, (view.scale * (preview?.h || 1)) / 14)) } });
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, W, H);
  paintGrid($("paper").getContext("2d"), W, H, ratio, c);
  const font = "13px Bahnschrift, 'Segoe UI', sans-serif", mesh = result ? job.mesh : preview;
  if (!mesh) return;
  if (result) {
    const conditions = job.project.edges, s = warp();
    for (const name of Object.keys(mesh.edges)) {
      outline(g, segments(mesh, name), c.ink2, 1, [3, 4]);
      const type = conditions[name]?.type || "free";
      if (type !== "free") outline(g, segments(mesh, name, renderer.u, s), isSupport(type) ? c.support : c.load, 2.5);
    }
    markLargest(g, c, font);
    paintLegend(theme[kind]);
    return;
  }
  if (project.shape.kind === "notched") { const a = parse(project.shape.a), y = size()[3] / 2; g.save(); g.strokeStyle = c.ink; g.lineWidth = 3; g.beginPath(); g.moveTo(...toScreen(0, y)); g.lineTo(...toScreen(a, y)); g.stroke(); g.restore(); }
  dimensions(g, c, font);
  const tags = [];
  for (const [name, label] of Object.entries(catalogue[project.shape.kind].edges)) {
    if (!mesh.edges[name]) continue;
    const list = segments(mesh, name), e = edgeOf(name), colour = e.type === "free" ? c.ink : isSupport(e.type) ? c.support : c.load, active = name === selected || name === hovered;
    if (active) outline(g, list, c.accent, 9);
    outline(g, list, colour, e.type === "free" ? 1.5 : 3);
    if (isSupport(e.type)) drawSupport(g, list, e.type, colour);
    const x = parse(e.type === "force" ? e.Fx : e.ux) || 0, y = parse(e.type === "force" ? e.Fy : e.uy) || 0, length = Math.hypot(x, y);
    if (e.type === "force" || e.type === "displacement") { if (length) drawLoad(g, list, { direction: [x / length, -y / length], open: e.type === "displacement" }, colour); }
    if (e.type === "pressure" && parse(e.p)) drawLoad(g, list, { sign: Math.sign(parse(e.p)) }, colour);
    const text = { force: length ? `${format(length)} N` : "Force?", displacement: length ? `${format(length)} mm` : "Displacement?", pressure: parse(e.p) ? `${format(parse(e.p))} MPa` : "Pressure?" }[e.type] || (active ? label : null);
    if (text) {
      const p = along(list, 1e9, 3)[1], side = name === "hole" ? -1 : 1, beside = length && Math.abs((x * p.nx - y * p.ny) / length) < 0.3, far = side * (isSupport(e.type) || e.type === "free" ? 30 : beside ? 40 : 56);
      tags.push([p.x + p.nx * far * (Math.abs(p.nx) > 0.5 ? 1.25 : 1), p.y + p.ny * far, text, colour]);
    }
  }
  for (const t of tags) drawTag(g, ...t, c.ground, "600 " + font);
}

function paintGrid(g, W, H, ratio, c) {
  const step = niceStep(22 / view.scale), px = step * view.scale;
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, W, H); g.lineWidth = 1;
  for (const strong of [false, true]) {
    g.strokeStyle = strong ? c.gridStrong : c.grid; g.beginPath();
    for (let i = Math.ceil(-view.x / px); view.x + i * px < W; i++) if ((i % 5 === 0) === strong) { const x = Math.round(view.x + i * px) + 0.5; g.moveTo(x, 0); g.lineTo(x, H); }
    for (let i = Math.ceil((view.y - H) / px); view.y - i * px > 0; i++) if ((i % 5 === 0) === strong) { const y = Math.round(view.y - i * px) + 0.5; g.moveTo(0, y); g.lineTo(W, y); }
    g.stroke();
  }
  $("grid").textContent = `Grid ${format(step, 3)} mm`;
}

function dimensions(g, c, font) {
  const s = project.shape, v = (k) => parse(s[k]), line = (a, b, offset, text) => drawDimension(g, toScreen(...a), toScreen(...b), offset, text, c, font), t = (k) => format(v(k), 5);
  const [, , x1, y1] = size();
  if (s.kind === "plate") { line([0, 0], [x1, 0], -84, t("L")); line([0, 0], [0, y1], 62, t("H")); }
  if (s.kind === "tapered") { const top = (y1 + v("H2")) / 2; line([0, 0], [x1, 0], -84, t("L")); line([0, (y1 - v("H1")) / 2], [0, (y1 + v("H1")) / 2], 62, t("H1")); line([x1, top - v("H2")], [x1, top], -96, t("H2")); }
  if (s.kind === "hole") { line([0, 0], [x1, 0], -84, t("W")); line([0, 0], [0, y1], 62, t("H")); const [cx, cy] = toScreen(v("x"), v("y")); if (edgeOf("hole").type === "free") drawTag(g, cx, cy, `Ø ${t("D")}`, c.ink, c.ground, font); }
  if (s.kind === "bracket") { line([0, 0], [x1, 0], -84, t("W")); line([0, 0], [0, y1], 62, t("H")); line([0, y1], [v("b"), y1], 52, t("b")); if (v("r") > 0) { const q = v("b") + v("r") * 0.3, [x, y] = toScreen(q, q); drawTag(g, x + 34, y - 26, `R ${t("r")}`, c.ink, c.ground, font); } }
  if (s.kind === "notched") { line([0, 0], [x1, 0], -84, t("W")); line([0, 0], [0, y1], 62, t("H")); line([0, y1 / 2], [v("a"), y1 / 2], 20, t("a")); }
}

/** Marks the place of the largest value (for signed fields: the largest magnitude) */
function markLargest(g, c, font) {
  if (show.field === "d" || show.field === "u" || show.field === "ux" || show.field === "uy") return;
  const v = renderer.value; let k = 0;
  for (let i = 1; i < v.length; i++) if (Math.abs(v[i]) > Math.abs(v[k])) k = i;
  if (!v[k]) return;
  const s = warp(), n = job.mesh.nodes[k], [x, y] = toScreen(n[0] + s * renderer.u[2 * k], n[1] + s * renderer.u[2 * k + 1]);
  g.save(); g.lineWidth = 2; g.strokeStyle = c.ground; g.beginPath(); g.arc(x, y, 7, 0, 7); g.stroke(); g.strokeStyle = c.ink; g.beginPath(); g.arc(x, y, 5.5, 0, 7); g.stroke(); g.restore();
  const [cx, cy] = toScreen((size()[0] + size()[2]) / 2, (size()[1] + size()[3]) / 2), left = Math.max(60, Math.min($("stage").clientWidth - 60, x + (x < cx ? -14 : 14)));
  drawTag(g, left, y + (y < cy ? -24 : 24), `${format(v[k])} MPa`, c.ink, c.ground, "600 " + font);
}

function legendTicks([low, high], n = 5) { return Array.from({ length: n }, (_, i) => high - (i / (n - 1)) * (high - low)); }
function drawRamp(g, x, y, w, hgt, steps, bands) {
  const colour = rampColours(steps), n = bands || hgt;
  for (let i = 0; i < n; i++) { const k = Math.round(((i + 0.5) / n) * 255) * 4; g.fillStyle = `rgb(${colour[k]},${colour[k + 1]},${colour[k + 2]})`; g.fillRect(x, y + hgt - ((i + 1) * hgt) / n, w, hgt / n + 0.6); }
}
const bandCount = () => (!show.bands || show.field === "d" ? 0 : SIGNED.has(show.field) ? 13 : 12);
function paintLegend(steps) {
  const [title, unit] = FIELDS[show.field], g = $("ramp").getContext("2d");
  g.clearRect(0, 0, 14, 200);
  drawRamp(g, 0, 0, 14, 200, steps, bandCount());
  $("legendTitle").textContent = title + (unit ? ` in ${unit}` : ", 1 = broken");
  $("ticks").replaceChildren(...legendTicks(range()).map((t, i) => h("span", { style: `top:${25 * i}%` }, format(t, 3))));
  $("limit").parentElement.hidden = $("showBands").parentElement.hidden = show.field === "d";
  const s = warp(), top = largestWarp();
  $("warp").value = s <= 0 ? 0 : (100 * Math.log(1 + s)) / Math.log(1 + top);
  $("warpText").textContent = `× ${format(s, 3)}`;
}

function fit() {
  following = true;
  const W = $("stage").clientWidth, H = $("stage").clientHeight, [x0, y0, x1, y1] = size();
  let box = [x0, y0, x1, y1];
  if (mode === "result" && renderer.u) {
    const s = warp(), X = renderer.X, u = renderer.u;
    for (let i = 0; i < X.length; i += 2) { const x = X[i] + s * u[i], y = X[i + 1] + s * u[i + 1]; box = [Math.min(box[0], x), Math.min(box[1], y), Math.max(box[2], x), Math.max(box[3], y)]; }
  }
  const pad = mode === "result" ? { l: 40, r: 190, t: 84, b: 90 } : { l: 110, r: 110, t: 100, b: 120 };
  view.scale = Math.max(1e-6, Math.min((W - pad.l - pad.r) / (box[2] - box[0]), (H - pad.t - pad.b) / (box[3] - box[1])));
  view.x = pad.l + (W - pad.l - pad.r - view.scale * (box[2] - box[0])) / 2 - view.scale * box[0];
  view.y = H - pad.b - (H - pad.t - pad.b - view.scale * (box[3] - box[1])) / 2 + view.scale * box[1];
  draw();
}

/* --- files ---------------------------------------------------------------------------------------------------------------------------- */
function download(blob, name) { const a = h("a", { href: URL.createObjectURL(blob), download: name }); document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }
const fileName = (end) => (project.name || "fe2d").replace(/[^\p{L}\p{N} _-]/gu, "").trim().replace(/\s+/g, "_") + end;
function savePicture() {
  const from = $("gl"), out = document.createElement("canvas"), g = out.getContext("2d"), ratio = from.width / $("stage").clientWidth, c = colours();
  if (mode !== "result") setMode("result");
  paint();
  out.width = from.width; out.height = from.height;
  g.fillStyle = c.ground; g.fillRect(0, 0, out.width, out.height);
  g.drawImage($("paper"), 0, 0); g.drawImage(from, 0, 0); g.drawImage($("overlay"), 0, 0);
  g.scale(ratio, ratio);
  const x = $("stage").clientWidth - 92, y = $("stage").clientHeight - 270, kind = show.field === "d" ? "damage" : SIGNED.has(show.field) ? "diverging" : "sequential";
  drawRamp(g, x, y, 14, 200, RAMPS[themeName()][kind], bandCount());
  g.fillStyle = c.ink; g.font = "13px 'Segoe UI', sans-serif"; g.textBaseline = "middle";
  legendTicks(range()).forEach((t, i) => g.fillText(format(t, 3), x + 21, y + 50 * i));
  g.textAlign = "right"; g.fillText($("legendTitle").textContent, x + 80, y - 20);
  g.textAlign = "left"; g.font = "600 17px Bahnschrift, 'Segoe UI', sans-serif"; g.fillText(project.name || "", 20, 26);
  g.font = "13px 'Segoe UI', sans-serif"; g.fillStyle = c.ink2; g.fillText(`Deformation × ${format(warp(), 3)}`, 20, 48);
  out.toBlob((blob) => download(blob, fileName(".png")));
}
async function saveStep() {
  const answer = await fetch(`api/vtu?job=${job.id}&i=${frame}`);
  if (answer.ok) download(await answer.blob(), fileName(`_step_${frame}.vtu`)); else message("This result is no longer available. Calculate again.");
}
function saveTable() {
  const names = [...new Set(job.frames.flatMap((f) => Object.keys(f.reactions)))];
  const head = ["load factor", "displacement [mm]", "force [N]", "largest displacement [mm]", ...names.flatMap((n) => [`${n} Fx [N]`, `${n} Fy [N]`])];
  const rows = job.frames.map((f) => [f.t, f.displacement, f.force, f.u_max, ...names.flatMap((n) => f.reactions[n])]);
  download(new Blob([[head, ...rows].map((r) => r.join(",")).join("\r\n") + "\r\n"], { type: "text/csv" }), fileName(".csv"));
}
/** Take over a project, e.g. from a file; throws if parts are missing */
function load(p) {
  if (!p || typeof p !== "object" || !catalogue[p.shape?.kind] || !ANALYSES.some(([k]) => k === p.analysis) || typeof p.edges !== "object" || typeof p.material !== "object") throw new Error("This file is not an fe2d project.");
  project = { ...base({}), ...p, fracture: { ...base({}).fracture, ...p.fracture } };
  selected = null; fitNext = true; job = null; stale = false;                // results of another project would confuse
  rebuild();
  setMode("model");
  output();
}

/* --- events ------------------------------------------------------------------------------------------------------------------------------ */
function setTheme(name) {
  document.documentElement.dataset.theme = name;
  $("theme").textContent = name === "dark" ? "☀" : "☾";
  draw();
}
function events() {
  const overlay = $("overlay");
  let drag = null;
  const place = (ev) => { const r = overlay.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top]; };
  const edgeAt = (x, y) => {
    let best = null, d = 14;
    if (preview && mode === "model") for (const name of Object.keys(preview.edges)) for (const s of segments(preview, name)) {
      const l2 = (s.x1 - s.x0) ** 2 + (s.y1 - s.y0) ** 2, r = Math.max(0, Math.min(1, ((x - s.x0) * (s.x1 - s.x0) + (y - s.y0) * (s.y1 - s.y0)) / l2)), q = Math.hypot(x - s.x0 - r * (s.x1 - s.x0), y - s.y0 - r * (s.y1 - s.y0));
      if (q < d) { d = q; best = name; }
    }
    return best;
  };
  overlay.addEventListener("pointerdown", (ev) => { const [x, y] = place(ev); drag = { x, y, vx: view.x, vy: view.y, moved: false }; overlay.setPointerCapture(ev.pointerId); });
  overlay.addEventListener("pointermove", (ev) => {
    const [x, y] = place(ev);
    if (drag) { if (Math.hypot(x - drag.x, y - drag.y) > 4) drag.moved = true; if (drag.moved) { following = false; view.x = drag.vx + x - drag.x; view.y = drag.vy + y - drag.y; $("tip").hidden = true; draw(); } return; }
    if (mode === "model") { const name = job?.state === "running" ? null : edgeAt(x, y); overlay.style.cursor = name ? "pointer" : "grab"; if (name !== hovered) { hovered = name; draw(); } return; }
    overlay.style.cursor = "crosshair";
    const hit = job.values.has(frame) && renderer.probe((x - view.x) / view.scale, (view.y - y) / view.scale, warp()), tip = $("tip");
    tip.hidden = !hit || (show.cut && hit.damage > 0.95);
    if (tip.hidden) return;
    const [, unit] = FIELDS[show.field];
    tip.replaceChildren(h("strong", {}, `${format(hit.value)} ${unit}`), h("br"), `x ${format(hit.x, 3)}, y ${format(hit.y, 3)} mm`);
    const w = tip.offsetWidth; tip.style.left = `${Math.min(x + 14, $("stage").clientWidth - w - 6)}px`; tip.style.top = `${Math.max(4, y - 52)}px`;
  });
  overlay.addEventListener("pointerup", (ev) => { const click = drag && !drag.moved; drag = null; if (click && mode === "model" && job?.state !== "running") choose(edgeAt(...place(ev))); });
  overlay.addEventListener("pointerleave", () => { $("tip").hidden = true; if (hovered) { hovered = null; draw(); } });
  overlay.addEventListener("wheel", (ev) => { ev.preventDefault(); following = false; const [x, y] = place(ev), k = Math.exp(-ev.deltaY * 0.0014); view.x = x - k * (x - view.x); view.y = y - k * (y - view.y); view.scale *= k; draw(); }, { passive: false });
  overlay.addEventListener("dblclick", fit);
  overlay.addEventListener("keydown", (ev) => { const d = { ArrowLeft: [40, 0], ArrowRight: [-40, 0], ArrowUp: [0, 40], ArrowDown: [0, -40] }[ev.key]; if (d) { following = false; view.x += d[0]; view.y += d[1]; draw(); ev.preventDefault(); } });

  $("form").addEventListener("submit", (ev) => { ev.preventDefault(); calculate(); });
  $("form").addEventListener("keydown", (ev) => { if (ev.key === "Enter" && ev.target.tagName === "INPUT") { ev.preventDefault(); calculate(); } });
  $("calculate").addEventListener("click", calculate);
  $("name").addEventListener("input", (ev) => { project.name = ev.target.value; try { localStorage.setItem("project", JSON.stringify(project)); } catch { /* private mode */ } });
  $("view").addEventListener("click", (ev) => { const v = ev.target.dataset.view; if (v && v !== mode) { setMode(v); fit(); } });
  $("fit").addEventListener("click", fit);
  $("field").addEventListener("change", (ev) => { show.field = ev.target.value; show.limit = $("limit").value = ""; applyFrame(); draw(); });
  $("warp").addEventListener("input", (ev) => { show.warp = Math.expm1((ev.target.value / 100) * Math.log(1 + largestWarp())); draw(); });
  $("trueScale").addEventListener("click", () => { show.warp = 1; draw(); });
  for (const [id, key] of [["showMesh", "mesh"], ["showBands", "bands"], ["showCut", "cut"]]) { $(id).checked = show[key]; $(id).addEventListener("change", (ev) => { show[key] = ev.target.checked; draw(); }); }
  $("limit").addEventListener("input", (ev) => { show.limit = ev.target.value; draw(); });
  $("step").addEventListener("input", (ev) => { follow = Number(ev.target.value) === job.frames.length - 1; play(false); setFrame(Number(ev.target.value), false); });
  $("play").addEventListener("click", () => { if (playing) { play(false); output(); } else { follow = false; if (frame >= job.frames.length - 1) frame = -1; play(true); } });

  const list = $("exampleList"), button = $("examples"), open = (on) => { list.hidden = !on; button.setAttribute("aria-expanded", String(on)); };
  list.append(...EXAMPLES.map(([name, text, make]) => h("button", { onclick: () => { open(false); load({ name, ...make() }); } }, name, h("small", {}, text))));
  button.addEventListener("click", (ev) => { ev.stopPropagation(); open(list.hidden); });
  document.addEventListener("click", (ev) => { if (!list.contains(ev.target)) open(false); });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") { open(false); if (selected && job?.state !== "running") choose(null); } });
  $("save").addEventListener("click", () => download(new Blob([JSON.stringify(project, null, 2)], { type: "application/json" }), fileName(".json")));
  $("open").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", async (ev) => { const f = ev.target.files[0]; ev.target.value = ""; if (!f) return; try { load(JSON.parse(await f.text())); } catch (error) { message(error instanceof SyntaxError ? "This file is not an fe2d project." : error.message); } });
  $("theme").addEventListener("click", () => { const next = themeName() === "dark" ? "light" : "dark"; setTheme(next); try { localStorage.setItem("theme", next); } catch { /* private mode */ } });
  new ResizeObserver(() => { draw(); }).observe($("stage"));
  addEventListener("pagehide", () => navigator.sendBeacon("api/bye"));
  addEventListener("pageshow", (ev) => { if (ev.persisted) location.reload(); });
}

async function start() {
  let theme, saved;
  try { theme = localStorage.getItem("theme"); saved = JSON.parse(localStorage.getItem("project")); } catch { /* first start */ }
  document.documentElement.dataset.theme = theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  catalogue = await api("api/catalogue");
  renderer = new Renderer($("gl"));
  events();
  setTheme(themeName());
  output();
  try { load(saved); } catch { load({ name: EXAMPLES[0][0], ...EXAMPLES[0][2]() }); }
  setMode("model");
  const status = await api("api/status?from=0&mesh=0");                      // the window was reloaded during a calculation
  if (status.state === "running") { clearTimeout(timer); attach(status.id, payload()); }
}
start().catch((error) => message(`The window could not start: ${error.message}`));
