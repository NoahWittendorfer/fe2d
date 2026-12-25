"use strict";
/* Draws the part: WebGL for the mesh and the coloured fields, a 2D canvas above it for edges, supports, loads and dimensions. */

const RAMPS = {
  light: {
    sequential: ["#e6f0ec", "#b3dbd2", "#6fbfc0", "#2f93ad", "#1f6391", "#203c6e", "#161c45"],
    diverging: ["#173f7a", "#4a7fbd", "#a3c2df", "#eceeed", "#eeb08e", "#d1622f", "#8f2a08"],
    damage: ["#dde6e4", "#f0c2a4", "#dd6a37", "#96290a", "#2e0a03"],
  },
  dark: {
    sequential: ["#1e3047", "#1f4c70", "#1f708d", "#2f97a1", "#63beac", "#aadcbe", "#f1f8dd"],
    diverging: ["#a5cdfa", "#5b95d6", "#33587f", "#2d393d", "#87482b", "#e07a4a", "#ffc7a8"],
    damage: ["#33454b", "#7a3c25", "#d96434", "#ffab82", "#fff3e8"],
  },
};
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

/** 256 colours along a ramp, linear in sRGB between the steps */
function rampColours(steps) {
  const c = steps.map(rgb), out = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const x = (i / 255) * (c.length - 1), k = Math.min(Math.floor(x), c.length - 2);
    for (let j = 0; j < 3; j++) out[4 * i + j] = Math.round(c[k][j] + (x - k) * (c[k + 1][j] - c[k][j]));
    out[4 * i + 3] = 255;
  }
  return out;
}

class Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = (this.gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true, alpha: true }));
    if (!gl) throw new Error("WebGL is not available in this browser.");
    const vertex = `#version 300 es
      in vec2 X; in vec2 u; in float value; in float damage;
      uniform vec4 view; uniform float warp; out float v; out float d;
      void main() { v = value; d = damage; gl_Position = vec4((X + warp * u) * view.xy + view.zw, 0.0, 1.0); }`;
    const fragment = `#version 300 es
      precision highp float; in float v; in float d; out vec4 colour;
      uniform sampler2D ramp; uniform vec2 range; uniform float bands; uniform float cut; uniform vec4 plain;
      void main() {
        if (cut > 0.5 && d > 0.95) discard;
        if (plain.a > 0.0) { colour = vec4(plain.rgb * plain.a, plain.a); return; }
        float x = clamp((v - range.x) / max(range.y - range.x, 1e-30), 0.0, 1.0);
        if (bands > 0.0) x = (min(floor(x * bands), bands - 1.0) + 0.5) / bands;
        colour = vec4(texture(ramp, vec2((x * 255.0 + 0.5) / 256.0, 0.5)).rgb, 1.0);
      }`;
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source.trim());
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    gl.useProgram(program);
    this.uniform = Object.fromEntries(["view", "warp", "ramp", "range", "bands", "cut", "plain"].map((n) => [n, gl.getUniformLocation(program, n)]));
    this.buffer = {};
    for (const [name, size] of [["X", 2], ["u", 2], ["value", 1], ["damage", 1]]) {
      const location = gl.getAttribLocation(program, name);
      this.buffer[name] = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer[name]);
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, size, gl.FLOAT, false, 0, 0);
    }
    this.triangles = gl.createBuffer();
    this.lines = gl.createBuffer();
    this.texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.LINEAR);
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  setMesh(mesh) {
    const gl = this.gl, n = mesh.nodes.length, q8 = mesh.elems[0].length === 8;
    this.X = new Float32Array(2 * n);
    mesh.nodes.forEach((x, i) => { this.X[2 * i] = x[0]; this.X[2 * i + 1] = x[1]; });
    const local = q8 ? [0, 4, 7, 4, 1, 5, 5, 2, 6, 6, 3, 7, 4, 5, 6, 4, 6, 7] : [0, 1, 2, 0, 2, 3];
    const sides = q8 ? [0, 4, 4, 1, 1, 5, 5, 2, 2, 6, 6, 3, 3, 7, 7, 0] : [0, 1, 1, 2, 2, 3, 3, 0];
    const collect = (pattern) => {
      const out = new Uint32Array(mesh.elems.length * pattern.length);
      mesh.elems.forEach((e, k) => pattern.forEach((a, j) => { out[k * pattern.length + j] = e[a]; }));
      return out;
    };
    this.T = collect(local);
    const lines = collect(sides);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.triangles);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.T, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.lines);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, lines, gl.STATIC_DRAW);
    this.nLines = lines.length;
    this._fill("X", this.X);
    this.setFrame(null, null, null);
  }

  /** u interleaved, value and damage per node; null: undeformed without a field */
  setFrame(u, value, damage) {
    const n = this.X.length / 2;
    this.u = u || new Float32Array(2 * n);
    this.value = value || new Float32Array(n);
    this.damage = damage || new Float32Array(n);
    this._fill("u", this.u);
    this._fill("value", this.value);
    this._fill("damage", this.damage);
  }

  _fill(name, data) {
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.buffer[name]);
    this.gl.bufferData(this.gl.ARRAY_BUFFER, data, this.gl.DYNAMIC_DRAW);
  }

  setRamp(steps) {
    const gl = this.gl;
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, rampColours(steps));
  }

  /** view: {scale [px/mm], x, y: screen position of the origin}, sizes in CSS pixels */
  draw(view, width, height, { warp = 0, range = [0, 1], bands = 0, cut = false, plain = null, lines = null }) {
    const gl = this.gl;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!this.X) return;
    gl.uniform4f(this.uniform.view, (2 * view.scale) / width, (2 * view.scale) / height, (2 * view.x) / width - 1, 1 - (2 * view.y) / height);
    gl.uniform1f(this.uniform.warp, warp);
    gl.uniform2f(this.uniform.range, range[0], range[1]);
    gl.uniform1f(this.uniform.bands, bands);
    gl.uniform1f(this.uniform.cut, cut ? 1 : 0);
    const colour = (hex, a) => (hex ? [...rgb(hex).map((c) => c / 255), a] : [0, 0, 0, 0]);
    gl.uniform4fv(this.uniform.plain, colour(plain, 1));
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.triangles);
    gl.drawElements(gl.TRIANGLES, this.T.length, gl.UNSIGNED_INT, 0);
    if (lines) {
      gl.uniform4fv(this.uniform.plain, colour(lines.colour, lines.alpha));
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.lines);
      gl.drawElements(gl.LINES, this.nLines, gl.UNSIGNED_INT, 0);
    }
  }

  /** Value at a point of the deformed part [mm], or null: linear interpolation in the triangle that contains it */
  probe(x, y, warp) {
    const { X, u, T, value } = this;
    for (let k = 0; k < T.length; k += 3) {
      const [a, b, c] = [T[k], T[k + 1], T[k + 2]];
      const px = (i) => X[2 * i] + warp * u[2 * i], py = (i) => X[2 * i + 1] + warp * u[2 * i + 1];
      const x0 = px(a), y0 = py(a), x1 = px(b) - x0, y1 = py(b) - y0, x2 = px(c) - x0, y2 = py(c) - y0;
      const det = x1 * y2 - x2 * y1, r = ((x - x0) * y2 - x2 * (y - y0)) / det, s = (x1 * (y - y0) - (x - x0) * y1) / det;
      if (r >= -1e-6 && s >= -1e-6 && r + s <= 1 + 1e-6) {
        const mix = (f) => (1 - r - s) * f(a) + r * f(b) + s * f(c);
        return { value: mix((i) => value[i]), x: mix((i) => X[2 * i]), y: mix((i) => X[2 * i + 1]), damage: mix((i) => this.damage[i]) };
      }
    }
    return null;
  }
}

/* --- symbols on the 2D canvas, all in screen pixels ------------------------------------------------------------------ */

function arrow(g, x0, y0, x1, y1, { head = 7, open = false } = {}) {
  const a = Math.atan2(y1 - y0, x1 - x0);
  g.beginPath(); g.moveTo(x0, y0);
  g.lineTo(x1 - (open ? 0 : head * 0.8) * Math.cos(a), y1 - (open ? 0 : head * 0.8) * Math.sin(a)); g.stroke();
  g.save(); g.setLineDash([]); g.beginPath();
  g.moveTo(x1 - head * Math.cos(a - 0.42), y1 - head * Math.sin(a - 0.42)); g.lineTo(x1, y1);
  g.lineTo(x1 - head * Math.cos(a + 0.42), y1 - head * Math.sin(a + 0.42));
  if (open) g.stroke(); else { g.closePath(); g.fill(); }
  g.restore();
}

/** Points at about equal distances along the segments [{x0, y0, x1, y1, nx, ny}], with the outward normal */
function along(segments, spacing, least = 1) {
  const length = segments.map((s) => Math.hypot(s.x1 - s.x0, s.y1 - s.y0)), total = length.reduce((a, b) => a + b, 0);
  const n = Math.max(least, Math.round(total / spacing)), out = [];
  let k = 0, start = 0;
  for (let i = 0; i < n; i++) {
    const s = ((i + 0.5) / n) * total;
    while (k < segments.length - 1 && start + length[k] < s) start += length[k++];
    const e = segments[k], r = length[k] ? (s - start) / length[k] : 0;
    out.push({ x: e.x0 + r * (e.x1 - e.x0), y: e.y0 + r * (e.y1 - e.y0), nx: e.nx, ny: e.ny });
  }
  return out;
}

function drawSupport(g, segments, type, colour) {
  g.save(); g.strokeStyle = g.fillStyle = colour; g.lineWidth = 1.4;
  if (type === "clamped") {
    for (const p of along(segments, 7, 3)) {
      const tx = -p.ny, ty = p.nx;
      g.beginPath(); g.moveTo(p.x + 1.5 * p.nx, p.y + 1.5 * p.ny); g.lineTo(p.x + 9 * p.nx + 6 * tx, p.y + 9 * p.ny + 6 * ty); g.stroke();
    }
  } else {                                      // held in one direction: rollers, or guides if the edge is parallel to it
    const horizontal = type === "fix_x";
    for (const p of along(segments, 26, 3)) {
      const across = Math.abs(horizontal ? p.nx : p.ny) > 0.7;
      if (across) {
        g.beginPath(); g.arc(p.x + 5.5 * p.nx, p.y + 5.5 * p.ny, 4, 0, 2 * Math.PI); g.stroke();
        const tx = -p.ny, ty = p.nx;
        g.beginPath(); g.moveTo(p.x + 11 * p.nx - 9 * tx, p.y + 11 * p.ny - 9 * ty); g.lineTo(p.x + 11 * p.nx + 9 * tx, p.y + 11 * p.ny + 9 * ty); g.stroke();
      } else {
        const [dx, dy] = horizontal ? [3.5, 0] : [0, 3.5];
        for (const s of [-1, 1]) {
          const x = p.x + s * dx, y = p.y + s * dy;
          g.beginPath(); g.moveTo(x + 2 * p.nx, y + 2 * p.ny); g.lineTo(x + 12 * p.nx, y + 12 * p.ny); g.stroke();
        }
      }
    }
  }
  g.restore();
}

/** Arrows for a force or displacement in direction (dx, dy) on the screen, or for a pressure (direction = null) */
function drawLoad(g, segments, { direction = null, sign = 1, open = false }, colour) {
  g.save(); g.strokeStyle = g.fillStyle = colour; g.lineWidth = 1.7;
  if (open) g.setLineDash([4, 3]);
  const size = direction ? 34 : 22;
  for (const p of along(segments, direction ? 30 : 20, direction ? 3 : 4)) {
    const [dx, dy] = direction || [-sign * p.nx, -sign * p.ny], against = dx * p.nx + dy * p.ny;
    let x = p.x, y = p.y;
    if (Math.abs(against) < 0.3) { x += 11 * p.nx - (size / 2) * dx; y += 11 * p.ny - (size / 2) * dy; }   // along the edge
    else if (against < 0) { x += 3 * p.nx - size * dx; y += 3 * p.ny - size * dy; }                        // pushes
    else { x += 3 * p.nx; y += 3 * p.ny; }                                                                 // pulls
    // arrows along the edge follow each other on one line: shorter, so that they do not touch
    if (Math.abs(against) < 0.3 && direction) {
      arrow(g, x + 0.18 * size * dx, y + 0.18 * size * dy, x + 0.86 * size * dx, y + 0.86 * size * dy, { open });
    } else arrow(g, x, y, x + size * dx, y + size * dy, { open });
  }
  g.restore();
}

function drawDimension(g, a, b, offset, text, colours, font) {
  const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
  if (length < 14) return;
  const nx = (b[1] - a[1]) / length, ny = -(b[0] - a[0]) / length, at = (p, d) => [p[0] + d * nx, p[1] + d * ny];
  const [p, q] = [at(a, offset), at(b, offset)], s = Math.sign(offset);
  g.save(); g.strokeStyle = g.fillStyle = colours.ink2; g.lineWidth = 1;
  for (const [from, to] of [[a, p], [b, q]]) {
    g.globalAlpha = 0.45; g.beginPath(); g.moveTo(from[0] + 5 * s * nx, from[1] + 5 * s * ny); g.lineTo(to[0] + 5 * s * nx, to[1] + 5 * s * ny); g.stroke();
  }
  g.globalAlpha = 1;
  const m = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
  arrow(g, m[0], m[1], p[0], p[1], { head: 6 }); arrow(g, m[0], m[1], q[0], q[1], { head: 6 });
  g.font = font; g.textAlign = "center"; g.textBaseline = "middle";
  let angle = Math.atan2(q[1] - p[1], q[0] - p[0]);
  if (angle > Math.PI / 2 - 0.01 || angle < -Math.PI / 2 - 0.01) angle += Math.PI;
  g.translate(m[0], m[1]); g.rotate(angle);
  const w = g.measureText(text).width + 10;
  g.fillStyle = colours.ground; g.fillRect(-w / 2, -8, w, 16);
  g.fillStyle = colours.ink; g.fillText(text, 0, 0.5);
  g.restore();
}

function drawTag(g, x, y, text, colour, ground, font) {
  g.save(); g.font = font; g.textAlign = "center"; g.textBaseline = "middle";
  const w = g.measureText(text).width + 12;
  g.fillStyle = ground; g.globalAlpha = 0.9; g.beginPath(); g.roundRect(x - w / 2, y - 10, w, 20, 5); g.fill();
  g.globalAlpha = 1; g.fillStyle = colour; g.fillText(text, x, y + 0.5);
  g.restore();
}
