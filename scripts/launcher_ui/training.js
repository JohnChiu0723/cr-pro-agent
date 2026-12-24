"use strict";

/* 訓練頁。數字全部來自訓練紀錄；訓練現場的光點只示意資料流向，格數與進度才是實際值。 */
const WINDOW = 20;  // 勝率曲線取最近幾輪合併計算
const RIVALS = [
  ["fixed","固定對手","這條訓練線的起始模型，一直不變，最適合看有沒有變強"],
  ["self","目前的自己","兩邊用同一個模型，牌組與等級不同"],
  ["past","過去的自己","前幾十輪留下的版本"],
  ["push","開局推進","開局就在橋頭推進的對手"],
  ["rush","搶攻","一有聖水就進攻的對手"],
  ["turtle","死守","只守不攻的對手"],
  ["saver","存聖水","存滿聖水才出手的對手"],
];
const GAUGES = [
  ["plays","每局出牌","次",v => v.toFixed(1)],
  ["wait","聖水全滿時選擇等待","",v => `${(v * 100).toFixed(1)}%`,"每秒決策 4 次，每次都要選出牌或等待，所以比例本來就高"],
  ["value","局面判斷準度","",v => v.toFixed(2),"模型預估局面好壞和實際結果的吻合程度，1 是完全吻合"],
  ["drift","打法偏離參考版本","",v => v.toFixed(3),"太大時會自動拉回，避免一次改太多而練壞"],
];
const mono = size => `${size}px "Cascadia Mono",Consolas,"Microsoft JhengHei UI",monospace`;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const smooth = v => v * v * (3 - 2 * v);
const hash = (a, b) => { const v = Math.sin(a * 127.1 + b * 311.7) * 43758.5453; return v - Math.floor(v); };
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const motionOn = () => !reducedMotion.matches && localStorage.getItem("scene-motion") !== "off";

/* 數字變動時滾到新值。 */
const tickers = new Map();
function tickTo(id, value, format) {
  const node = document.getElementById(id), old = tickers.get(id);
  if (!Number.isFinite(value)) { node.textContent = "—"; tickers.delete(id); return; }
  if (old?.goal === value) return;
  const from = old?.now ?? value, item = {goal:value, now:from};
  tickers.set(id, item);
  if (from === value || !motionOn() || document.hidden) { item.now = value; node.textContent = format(value); return; }
  const begin = performance.now();
  const step = now => {
    if (tickers.get(id) !== item) return;
    const t = clamp((now - begin) / 700, 0, 1);
    item.now = from + (value - from) * (1 - (1 - t) ** 3);
    node.textContent = format(item.now);
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/* 合併最近 WINDOW 輪算勝率與 95% 區間；換過訓練設定就重新累計。 */
function rolling(history, key) {
  const rows = history.versus[key] || [], breaks = new Set(history.breaks), out = [];
  let start = 0;
  rows.forEach((_, i) => {
    if (i && breaks.has(history.rounds[i-1])) start = i;
    let won = 0, played = 0;
    for (let k = Math.max(start, i - WINDOW + 1); k <= i; k++) { won += rows[k][0]; played += rows[k][1]; }
    if (played < 120) { out.push(null); return; }
    const p = won / played;
    out.push({p, e:1.96 * Math.sqrt(p * (1 - p) / played), won, played, first:i === start});
  });
  return out;
}

class Surface {
  constructor(id) {
    this.canvas = document.getElementById(id);
    this.ctx = this.canvas.getContext("2d");
    new ResizeObserver(() => { this.fit(); this.changed?.(); }).observe(this.canvas);
  }
  fit() {
    const {clientWidth:w, clientHeight:h} = this.canvas, ratio = Math.min(2, devicePixelRatio || 1);
    if (!w || !h) return false;
    if (this.w !== w || this.h !== h || this.ratio !== ratio) {
      this.w = w; this.h = h; this.ratio = ratio;
      this.canvas.width = Math.round(w * ratio); this.canvas.height = Math.round(h * ratio);
    }
    this.ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.ctx.clearRect(0, 0, w, h);
    return true;
  }
  line(x1, y1, x2, y2, color, dash = []) {
    const c = this.ctx;
    c.setLineDash(dash); c.strokeStyle = color; c.lineWidth = 1;
    c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke(); c.setLineDash([]);
  }
  text(value, x, y, color = "#acacac", align = "left", size = 11) {
    const c = this.ctx;
    c.font = mono(size); c.fillStyle = color; c.textAlign = align; c.fillText(value, x, y);
  }
}

/* 勝率曲線。small 用在主控台，只留線與刻度。 */
class RateChart extends Surface {
  constructor(id, view, small = false) {
    super(id);
    this.view = view; this.small = small;
    this.reveal = 0; this.seconds = 1.3;
    this.changed = () => this.wake();
    this.canvas.onpointermove = e => {
      if (!this.data?.rounds.length) return;
      const x = e.clientX - this.canvas.getBoundingClientRect().left;
      this.view.point(this.round(x));
    };
    this.canvas.onpointerleave = () => this.view.point(null);
    this.canvas.onkeydown = e => {
      const move = {ArrowLeft:-1, ArrowRight:1}[e.key], rounds = this.data?.rounds;
      if (!move || !rounds?.length) return;
      e.preventDefault();
      this.view.point(clamp((this.view.cursor ?? rounds.at(-1)) + move * (e.shiftKey ? 10 : 1), rounds[0], rounds.at(-1)));
    };
  }
  get active() { return this.canvas.offsetParent !== null; }
  set(history, key, range) {
    const next = rolling(history, key), same = this.key === key && this.data;
    if (this.data && !same) { this.old = this.points; this.mix = 0; }
    this.data = history; this.key = key; this.points = next; this.raw = history.versus[key] || [];
    const rounds = history.rounds, last = rounds.at(-1) ?? 1;
    const first = range ? Math.max(rounds[0] ?? 0, last - range + 1) : rounds[0] ?? 0;
    const shown = next.filter((p, i) => p && rounds[i] >= first);
    const low = Math.min(.45, ...shown.map(p => p.p - p.e)), high = Math.max(.55, ...shown.map(p => p.p + p.e));
    this.goal = [first, Math.max(first + 8, last), Math.floor((low - .01) * 20) / 20, Math.ceil((high + .01) * 20) / 20];
    if (!this.box || !motionOn()) this.box = [...this.goal];
    this.wake();
  }
  play(seconds) { this.reveal = motionOn() ? 0 : 1; this.seconds = seconds; this.last = null; this.wake(); }
  round(x) { const [a, b] = this.box; return Math.round(clamp(a + (x - this.l) / (this.r - this.l) * (b - a), this.data.rounds[0], this.data.rounds.at(-1))); }
  wake() { if (!this.raf) this.raf = requestAnimationFrame(now => this.tick(now)); }
  tick(now) {
    this.raf = 0;
    if (!this.active || !this.data) { this.last = null; return; }
    const dt = this.last == null ? 0 : Math.min(.06, (now - this.last) / 1000);
    this.last = now;
    const moving = motionOn(), ease = moving ? 1 - Math.exp(-dt * 7) : 1;
    let busy = false;
    this.goal.forEach((v, i) => {
      this.box[i] += (v - this.box[i]) * ease;
      if (Math.abs(v - this.box[i]) > (i < 2 ? .05 : .0004)) busy = true; else this.box[i] = v;
    });
    if (this.reveal < 1) { this.reveal = moving ? Math.min(1, this.reveal + dt / this.seconds) : 1; busy = true; }
    if (this.old) { this.mix = moving ? Math.min(1, this.mix + dt / .45) : 1; if (this.mix >= 1) this.old = null; busy = true; }
    this.draw(now);
    if (busy) { this.wake(); return; }
    this.last = null;
    // 只剩端點的呼吸圈在動時，每秒畫 16 張就夠
    if (!this.small && moving && this.view.running && !this.view.asleep) { clearTimeout(this.later); this.later = setTimeout(() => this.wake(), 60); }
  }
  draw(now) {
    if (!this.fit()) return;
    const {ctx, w, h, small, data} = this, rounds = data.rounds;
    this.l = 38; this.r = w - (small ? 6 : 58);
    const top = small ? 6 : 26, bottom = h - 20, [x0, x1, y0, y1] = this.box;
    const X = v => this.l + (v - x0) / (x1 - x0) * (this.r - this.l), Y = v => bottom - (v - y0) / (y1 - y0) * (bottom - top);
    if (!rounds.length) { this.text("尚無資料", 0, 16); return; }
    for (let v = Math.ceil(y0 * 10 - .001) / 10; v <= y1 + .001; v += .1) {
      const half = Math.abs(v - .5) < .01;
      this.line(this.l, Y(v), this.r, Y(v), half ? "#6a6a6a" : "#242424", half ? [2,3] : []);
      this.text(`${Math.round(v * 100)}%`, 0, Y(v) + 4, half ? "#ededed" : "#acacac");
    }
    const span = x1 - x0, step = [5,10,20,50,100,200,500].find(s => span / s <= (small ? 4 : 9)) || 1000;
    for (let v = Math.ceil(x0 / step) * step; v <= x1; v += step) this.text(String(v), X(v), h - 4, "#acacac", "center");
    const until = x0 + (x1 - x0) * smooth(this.reveal), names = this.view.breakNames;
    ctx.save(); ctx.beginPath(); ctx.rect(this.l, 0, this.r - this.l + 1, h); ctx.clip();
    for (const at of data.breaks) {
      if (at < x0 || at > until) continue;
      this.line(X(at + .5), top - (small ? 0 : 6), X(at + .5), bottom, "#6a6a6a", [1,3]);
      if (!small && names.get(at)) this.text(names.get(at), X(at + .5) - 5, top - 9, "#acacac", "right");
    }
    // 每一輪的原始勝率：場數少，只當背景
    if (!small) {
      ctx.fillStyle = "#4a4a4a";
      rounds.forEach((round, i) => {
        const [won, played] = this.raw[i] || [];
        if (played >= 8 && round >= x0 - 1 && round <= until) ctx.fillRect(X(round) - 1, clamp(Y(won / played), top, bottom) - 1, 2, 2);
      });
    }
    const at = i => {
      const p = this.points[i], o = this.old?.[i];
      if (!p || !o) return p;
      const m = smooth(this.mix);
      return {...p, p:o.p + (p.p - o.p) * m, e:o.e + (p.e - o.e) * m};
    };
    const runs = [];
    let run = null, head = null;
    rounds.forEach((round, i) => {
      const p = at(i);
      if (!p || round < x0 - 1 || round > until) { if (!p) run = null; return; }
      if (!run || this.points[i-1] == null || data.breaks.includes(rounds[i-1])) runs.push(run = []);
      run.push([X(round), Y(p.p), Y(p.p + p.e), Y(p.p - p.e)]);
      head = {x:X(round), y:Y(p.p), p:p.p, i};
    });
    for (const line of runs) {
      ctx.fillStyle = "rgba(237,237,237,.11)";
      ctx.beginPath();
      line.forEach((p, i) => i ? ctx.lineTo(p[0], p[2]) : ctx.moveTo(p[0], p[2]));
      for (let i = line.length - 1; i >= 0; i--) ctx.lineTo(line[i][0], line[i][3]);
      ctx.closePath(); ctx.fill();
      ctx.strokeStyle = "#ededed"; ctx.lineWidth = small ? 1.3 : 1.8; ctx.lineJoin = "round";
      ctx.beginPath(); line.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.stroke();
    }
    ctx.restore();
    this.view.revealed(this, head ? rounds[head.i] : null);
    if (head) {
      ctx.fillStyle = "#ededed"; ctx.beginPath(); ctx.arc(head.x, head.y, small ? 2.5 : 3.5, 0, 7); ctx.fill();
      if (!small) {
        this.text(`${(head.p * 100).toFixed(1)}%`, head.x + 10, head.y + 5, "#ededed", "left", 13);
        if (this.view.running && this.reveal >= 1 && motionOn()) {
          const t = now % 2400 / 2400;
          ctx.globalAlpha = (1 - t) * .7; ctx.strokeStyle = "#ededed"; ctx.lineWidth = 1;
          ctx.beginPath(); ctx.arc(head.x, head.y, 4 + t * 14, 0, 7); ctx.stroke(); ctx.globalAlpha = 1;
        }
      }
    }
    const cursor = this.view.cursor, i = rounds.indexOf(cursor), p = i < 0 ? null : at(i);
    if (cursor != null && cursor >= x0 && cursor <= x1) {
      this.line(X(cursor), top, X(cursor), bottom, "#6a6a6a");
      if (p) { ctx.fillStyle = "#0a0a0a"; ctx.strokeStyle = "#ededed"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(X(cursor), Y(p.p), 4, 0, 7); ctx.fill(); ctx.stroke(); }
    }
  }
}

/* 小圖：每輪一個值，淡線是原始值，亮線是十輪平均。 */
class Spark extends Surface {
  constructor(canvas, view, key) {
    super(canvas);
    this.view = view; this.key = key; this.reveal = 1;
    this.changed = () => this.draw();
    this.canvas.onpointermove = e => {
      const rounds = this.data?.rounds;
      if (!rounds?.length) return;
      const x = e.clientX - this.canvas.getBoundingClientRect().left;
      this.view.point(rounds[clamp(Math.round(x / this.w * (rounds.length - 1)), 0, rounds.length - 1)]);
    };
    this.canvas.onpointerleave = () => this.view.point(null);
  }
  set(history) {
    this.data = history;
    const raw = this.raw = history.metrics[this.key] || [];
    this.mean = raw.map((_, i) => {
      const part = raw.slice(Math.max(0, i - 9), i + 1).filter(Number.isFinite);
      return part.length ? part.reduce((a, b) => a + b) / part.length : null;
    });
    const sorted = raw.filter(Number.isFinite).sort((a, b) => a - b);
    this.low = sorted[Math.floor(sorted.length * .01)] ?? 0;
    this.high = sorted[Math.floor(sorted.length * .99)] ?? 1;
    if (this.high - this.low < 1e-6) this.high = this.low + 1;
    this.draw();
  }
  draw() {
    if (!this.data || !this.canvas.offsetParent || !this.fit()) return;
    const {ctx, w, h} = this, n = this.raw.length, last = Math.max(1, n - 1);
    if (!n) { this.text("尚無資料", 0, 16); return; }
    const X = i => 1 + i / last * (w - 4), Y = v => clamp(h - 4 - (v - this.low) / (this.high - this.low) * (h - 8), 1, h - 1);
    this.line(0, h - .5, w, h - .5, "#2e2e2e");
    const end = this.view.shown == null ? n : this.data.rounds.findLastIndex(r => r <= this.view.shown) + 1;
    for (const [list, color, width] of [[this.raw,"#4a4a4a",1],[this.mean,"#ededed",1.4]]) {
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round"; ctx.beginPath();
      let pen = false;
      for (let i = 0; i < end; i++) {
        if (!Number.isFinite(list[i])) { pen = false; continue; }
        pen ? ctx.lineTo(X(i), Y(list[i])) : ctx.moveTo(X(i), Y(list[i]));
        pen = true;
      }
      ctx.stroke();
    }
    const i = this.view.cursor == null ? end - 1 : this.data.rounds.indexOf(this.view.cursor);
    if (this.view.cursor != null && i >= 0) this.line(X(i), 0, X(i), h, "#6a6a6a");
    if (Number.isFinite(this.mean[i])) { ctx.fillStyle = "#ededed"; ctx.beginPath(); ctx.arc(X(i), Y(this.mean[i]), 2.5, 0, 7); ctx.fill(); }
  }
  value() {
    const i = this.view.cursor == null ? this.mean?.length - 1 : this.data?.rounds.indexOf(this.view.cursor);
    return this.view.cursor == null ? this.mean?.[i] : this.raw?.[i];
  }
}

/* 訓練現場：左邊每塊是一個模擬程序、每格是一局，右邊是正在學習的模型。 */
class TrainingFloor extends Surface {
  constructor(id, view) {
    super(id);
    this.view = view;
    this.yaw = -.28; this.pitch = .62; this.zoom = 1; this.time = 0;
    this.sparks = []; this.lift = []; this.power = 0; this.back = 0; this.pulse = null;
    this.blocks(10, 48);
    this.buildNet();
    this.changed = () => { this.draw(); this.wake(); };
    const c = this.canvas;
    const at = e => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    c.onpointerdown = e => { this.drag = at(e); c.setPointerCapture(e.pointerId); c.classList.add("dragging"); };
    c.onpointermove = e => {
      const p = at(e);
      if (this.drag) {
        this.yaw = clamp(this.yaw - (p[0] - this.drag[0]) * .005, -1.1, 1.1);
        this.pitch = clamp(this.pitch + (p[1] - this.drag[1]) * .004, .25, 1.45);
        this.drag = p; this.touched = performance.now();
      }
      this.pointer = p; this.wake();
    };
    c.onpointerup = c.onpointercancel = () => { this.drag = null; c.classList.remove("dragging"); };
    c.onpointerleave = () => { this.pointer = null; this.wake(); };
    c.addEventListener("wheel", e => { e.preventDefault(); this.zoom = clamp(this.zoom * Math.exp(-e.deltaY * .0012), .7, 2.2); this.wake(); }, {passive:false});
    c.onkeydown = e => {
      const move = {ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.08],ArrowDown:[0,-.08]}[e.key];
      if (!move) return;
      e.preventDefault();
      this.yaw = clamp(this.yaw + move[0], -1.1, 1.1); this.pitch = clamp(this.pitch + move[1], .25, 1.45);
      this.touched = performance.now(); this.wake();
    };
  }
  blocks(actors, envs) {
    if (this.actors === actors && this.envs === envs) return;
    this.actors = actors; this.envs = envs;
    const across = Math.ceil(actors / 2), side = 4, gap = .9, cols = Math.ceil(Math.sqrt(envs * .75)), rows = Math.ceil(envs / cols);
    this.slabs = Array.from({length:actors}, (_, i) => {
      const x = -19 + (i % across) * (side + gap), z = i < across ? -5.6 : .6, cells = [];
      const w = side / cols, d = 5 / rows;
      for (let k = 0; k < envs; k++) cells.push([x + (k % cols) * w, z + Math.floor(k / cols) * d, w * .74, d * .74]);
      return {x, z, w:side, d:5, cells};
    });
    this.lift = this.slabs.map(() => 0);
    // 上一輪的勝敗要分散地顯示在各格
    this.order = Array.from({length:actors * envs}, (_, i) => i).sort((a, b) => hash(a, 3) - hash(b, 3));
  }
  buildNet() {
    const shape = [[3,6],[4,8],[5,9],[4,7],[2,4]];
    this.layers = shape.map(([up, deep], l) => {
      const nodes = [];
      for (let a = 0; a < up; a++) for (let b = 0; b < deep; b++) nodes.push([9.4 + l * 2.7, 3.4 + (a - (up - 1) / 2) * 1.35, (b - (deep - 1) / 2) * 1.12]);
      return nodes;
    });
    this.edges = [];
    for (let l = 0; l < this.layers.length - 1; l++) {
      this.layers[l].forEach((from, i) => {
        const near = this.layers[l+1].map((to, k) => [Math.hypot(to[1] - from[1], to[2] - from[2]) + hash(i, k + l * 9) * 1.6, to]).sort((a, b) => a[0] - b[0]);
        for (const [, to] of near.slice(0, 3)) this.edges.push({from, to, l, seed:hash(i + l * 40, from[2] + to[2])});
      });
    }
  }
  project(x, y, z) {
    const X = x * this.cy - z * this.sy, Z = x * this.sy + z * this.cy, depth = 60 - (Z * this.cp + y * this.sp), f = this.scale / depth;
    return [this.w / 2 + X * f, this.h * .57 - (y * this.cp - Z * this.sp) * f];
  }
  wake() { if (!this.raf && this.view.onPage) this.raf = requestAnimationFrame(now => this.tick(now)); }
  tick(now) {
    this.raf = 0;
    if (!this.view.onPage) { this.last = null; return; }
    if (this.last != null && now - this.last < 38) { this.wake(); return; }
    const dt = this.last == null ? 0 : Math.min(.1, (now - this.last) / 1000);
    this.last = now;
    if (motionOn()) this.time += dt;
    this.step(dt, now);
    const begin = performance.now();
    this.draw();
    this.cost = (this.cost ?? 0) * .9 + (performance.now() - begin) * .1;
    if ((motionOn() && this.view.running && !this.view.asleep) || this.pulse || this.drag) this.wake(); else this.last = null;
  }
  finish(won, lost) { this.pulse = {age:0, won, lost}; this.wake(); }
  step(dt, now) {
    const live = this.view.live, stage = live?.stage, done = new Set(live?.done || []);
    const ease = motionOn() ? 1 - Math.exp(-dt * 4) : 1;
    this.lift.forEach((v, i) => { this.lift[i] += ((stage === "learn" || (stage === "collect" && done.has(i)) ? 1 : 0) - v) * ease; });
    this.power += ((stage === "collect" || stage === "compare" ? .55 : stage === "learn" ? 1 : 0) - this.power) * ease;
    this.back += ((stage === "learn" ? 1 : 0) - this.back) * ease;
    if (motionOn() && !this.drag && now - (this.touched || 0) > 4000) this.yaw += (-.28 + Math.sin(this.time * .11) * .16 - this.yaw) * (1 - Math.exp(-dt * .8));
    if (this.pulse && (this.pulse.age += dt || .05) > 9) this.pulse = null;
    if (!motionOn()) { this.sparks = []; return; }
    // 資料流：收集時雙向（局面送進模型、出法送回對局），學習時全部流進模型
    const want = stage === "collect" || stage === "compare" ? 46 : stage === "learn" ? 80 : 0;
    this.sparks = this.sparks.filter(s => (s.t += dt * s.v) < 1);
    for (let k = 0; this.sparks.length < want && k < 4; k++) {
      const slab = this.slabs[Math.floor(Math.random() * this.slabs.length)], cell = slab.cells[Math.floor(Math.random() * slab.cells.length)];
      const node = this.layers[0][Math.floor(Math.random() * this.layers[0].length)];
      this.sparks.push({t:0, v:.45 + Math.random() * .35, cell, node, out:stage !== "learn" && Math.random() < .45, high:3 + Math.random() * 3});
    }
  }
  quad([x, z, w, d], y) { return [this.project(x, y, z), this.project(x + w, y, z), this.project(x + w, y, z + d), this.project(x, y, z + d)]; }
  trace(list) { const c = this.ctx; list.forEach((p, i) => i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])); c.closePath(); }
  draw() {
    if (!this.canvas.offsetParent || !this.fit()) return;
    const {ctx, w, h, time} = this, live = this.view.live, stage = live?.stage;
    Object.assign(this, {cy:Math.cos(this.yaw), sy:Math.sin(this.yaw), cp:Math.cos(this.pitch), sp:Math.sin(this.pitch),
      scale:Math.min(w / 44, h / 17.5) * 60 * this.zoom});
    ctx.lineWidth = 1; ctx.lineJoin = "round";
    // 地面刻度
    ctx.strokeStyle = "#ededed"; ctx.globalAlpha = .07; ctx.beginPath();
    for (let x = -24; x <= 24; x += 2) { const a = this.project(x, 0, -9), b = this.project(x, 0, 9); ctx.moveTo(...a); ctx.lineTo(...b); }
    for (let z = -9; z <= 9; z += 2) { const a = this.project(-24, 0, z), b = this.project(24, 0, z); ctx.moveTo(...a); ctx.lineTo(...b); }
    ctx.stroke();

    // 對局格：亮起代表那一局正在往前跑，頻率依實際的決策速度
    const rate = clamp((this.view.speed || 800) / (this.actors * this.envs), .4, 4), busy = stage === "collect" || stage === "compare";
    const glow = [[],[],[],[]], tint = [[],[]], results = new Map();
    if (this.pulse) {
      const {won, lost, age} = this.pulse, shown = Math.min(won + lost, Math.floor(age * 70));
      for (let k = 0; k < shown; k++) results.set(this.order[k], hash(k, 7) * (won + lost) < won ? 0 : 1);
    }
    ctx.globalAlpha = 1;
    this.slabs.forEach((slab, s) => {
      const y = .25 + this.lift[s] * 1.1;
      ctx.beginPath(); this.trace(this.quad([slab.x - .25, slab.z - .25, slab.w + .3, slab.d + .3], y));
      ctx.strokeStyle = "#ededed"; ctx.globalAlpha = .3 + this.lift[s] * .7; ctx.stroke();
      if (y > .4) { ctx.globalAlpha = .2; ctx.beginPath(); for (const [dx, dz] of [[-.25,-.25],[slab.w,-.25],[slab.w,slab.d],[-.25,slab.d]]) { ctx.moveTo(...this.project(slab.x + dx, 0, slab.z + dz)); ctx.lineTo(...this.project(slab.x + dx, y, slab.z + dz)); } ctx.stroke(); }
      ctx.globalAlpha = .26; ctx.beginPath();
      slab.cells.forEach((cell, k) => {
        const id = s * this.envs + k, shape = this.quad(cell, y);
        this.trace(shape);
        const mark = results.get(id);
        if (mark != null) tint[mark].push(shape);
        else if (busy && !(this.lift[s] > .5)) {
          const beat = time * rate + hash(id, 1) * 9, fresh = 1 - beat % 1;
          if (hash(id, Math.floor(beat)) > .35) glow[Math.floor(fresh * 3.99)].push(shape);
        } else if (this.lift[s] > .5) glow[1 + (Math.sin(time * 3 - cell[0] * .5) > .2 ? 1 : 0)].push(shape);
      });
      ctx.stroke();
    });
    glow.forEach((list, i) => { if (!list.length) return; ctx.globalAlpha = [.06,.16,.34,.72][i]; ctx.fillStyle = "#ededed"; ctx.beginPath(); list.forEach(q => this.trace(q)); ctx.fill(); });
    const fade = this.pulse ? clamp(9 - this.pulse.age, 0, 1) : 0;
    tint.forEach((list, i) => { if (!list.length) return; ctx.globalAlpha = .85 * fade; ctx.fillStyle = i ? "#e05252" : "#6aa3e0"; ctx.beginPath(); list.forEach(q => this.trace(q)); ctx.fill(); });

    // 模型：收集時由左往右推論，學習時由右往左修正
    const level = [[],[],[],[]], layers = this.layers.length - 1;
    for (const edge of this.edges) {
      const place = (edge.l + .5) / layers, wave = (this.back > .5 ? place + time * .75 : place - time * .9) + edge.seed * .22;
      const lit = this.power * Math.max(0, 1 - Math.abs((wave % 1 + 1) % 1 - .5) * 5);
      const flash = this.pulse ? Math.exp(-this.pulse.age * 1.3) : 0;
      level[clamp(Math.floor((lit * (.5 + edge.seed) + flash) * 3.99), 0, 3)].push(edge);
    }
    ctx.strokeStyle = "#ededed";
    level.forEach((list, i) => {
      if (!list.length) return;
      ctx.globalAlpha = [.1,.28,.55,1][i]; ctx.beginPath();
      for (const {from, to} of list) { ctx.moveTo(...this.project(...from)); ctx.lineTo(...this.project(...to)); }
      ctx.stroke();
    });
    ctx.globalAlpha = 1; ctx.fillStyle = "#0a0a0a"; ctx.beginPath();
    for (const layer of this.layers) for (const node of layer) { const p = this.project(...node); ctx.moveTo(p[0] + 2.6, p[1]); ctx.arc(p[0], p[1], 2.6, 0, 7); }
    ctx.fill(); ctx.globalAlpha = .45 + this.power * .55; ctx.stroke();

    // 資料流
    for (const s of this.sparks) {
      const t = s.out ? 1 - s.t : s.t, tail = s.out ? t + .05 : t - .05;
      const pos = v => { const k = clamp(v, 0, 1); return this.project(s.cell[0] + (s.node[0] - s.cell[0]) * k, .4 + (s.node[1] - .4) * k + s.high * 4 * k * (1 - k) * .5, s.cell[1] + (s.node[2] - s.cell[1]) * k); };
      const a = pos(tail), b = pos(t);
      ctx.globalAlpha = Math.sin(Math.PI * s.t); ctx.strokeStyle = s.out ? "#6aa3e0" : "#ededed"; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
    }
    ctx.lineWidth = 1;
    // 一輪完成：新版模型送回所有對局
    if (this.pulse && this.pulse.age < 3) {
      ctx.strokeStyle = "#ededed"; ctx.globalAlpha = .6 * (1 - this.pulse.age / 3); ctx.beginPath();
      for (let i = 0; i <= 64; i++) { const a = i / 64 * 6.2832, r = this.pulse.age * 13, p = this.project(14.5 + Math.cos(a) * r, .05, Math.sin(a) * r); i ? ctx.lineTo(...p) : ctx.moveTo(...p); }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    this.hover(stage, live);
  }
  hover(stage, live) {
    const p = this.pointer;
    let text = "";
    if (p && !this.drag) {
      const inside = quad => quad.every((a, i) => { const b = quad[(i + 1) % 4]; return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0; });
      const s = this.slabs.findIndex((slab, i) => inside(this.quad([slab.x, slab.z, slab.w, slab.d], .25 + this.lift[i] * 1.1)));
      const a = this.project(8.5, 6.5, 0), b = this.project(21, 0, 0);
      if (s >= 0) text = `模擬程序 ${s + 1}　${stage === "learn" || live?.done?.includes?.(s) ? "這一輪的資料已交回" : stage === "collect" ? `同時進行 ${this.envs} 局` : "待命"}`;
      else if (p[0] > a[0] && p[0] < b[0] && p[1] > a[1] - 10 && p[1] < b[1] + 20) text = stage === "learn" ? "模型　正在從這一輪的對局學習" : stage === "collect" ? "模型　正在替每一局決定出牌" : "模型";
    }
    this.view.tip(text, p, this.w);
  }
}

class TrainingView {
  constructor({api, notify}) {
    this.api = api; this.notify = notify;
    this.get = id => document.getElementById(id);
    this.key = "fixed"; this.range = 0; this.cursor = null; this.shown = null; this.breakNames = new Map();
    this.history = null; this.revision = null; this.offset = 0;
    this.floor = new TrainingFloor("floor", this);
    this.chart = new RateChart("rate-chart", this);
    this.home = new RateChart("home-rate", this, true);
    this.sparks = GAUGES.map(([key, name,,, about = ""]) => {
      const block = document.createElement("div"), head = document.createElement("h3"), value = document.createElement("span"), canvas = document.createElement("canvas");
      block.className = "gauge"; block.title = about; head.textContent = name; canvas.id = `gauge-${key}`;
      canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", `${name}的走勢`);
      head.append(value); block.append(head, canvas); this.get("gauges").append(block);
      const spark = new Spark(canvas.id, this, key);
      spark.label = value;
      return spark;
    });
    this.speedChart = new Spark("home-speed", this, "speed");
    this.speedChart.label = this.get("speed-now");
    this.get("rivals").replaceChildren(...RIVALS.map(([key, name, about]) => {
      const row = document.createElement("button");
      row.type = "button"; row.className = "rival"; row.dataset.key = key; row.title = about;
      row.innerHTML = "<span></span><i><u></u><b></b></i><em></em>";
      row.firstChild.textContent = name;
      row.onclick = () => { this.key = key; this.choose(); };
      return row;
    }));
    for (const button of this.get("ranges").children) button.onclick = () => { this.range = Number(button.dataset.range); this.choose(); };
    this.get("rate-replay").onclick = () => this.chart.play(9);
    window.addEventListener("blur", () => { this.blurred = performance.now(); });
    window.addEventListener("focus", () => { this.blurred = null; this.wake(); });
    document.addEventListener("pointerover", () => { if (this.blurred) { this.blurred = null; this.wake(); } });
    setInterval(() => this.clock(), 500);
  }
  get running() { return !!this.live && this.state?.running; }
  get asleep() { return this.blurred && performance.now() - this.blurred > 60000; }
  active(page, hidden) {
    const was = this.onPage;
    this.onPage = page === "training" && !hidden;
    this.onHome = page === "lobby" && !hidden;
    if (this.onPage && !was) { this.floor.last = null; this.chart.play(1.3); }
    this.wake();
    this.redraw();
    this.clock();
  }
  wake() { this.floor.wake(); this.chart.wake(); this.home.wake(); }
  redraw() {
    for (const spark of [...this.sparks, this.speedChart]) { spark.draw(); this.reading(spark); }
  }
  tip(text, p, width) {
    const tip = this.get("floor-tip");
    tip.hidden = !text;
    if (!text) return;
    if (tip.textContent !== text) tip.textContent = text;
    tip.style.transform = `translate(${clamp(p[0] + 14, 4, width - tip.offsetWidth - 4)}px,${Math.max(4, p[1] - 34)}px)`;
  }

  /* 每次取得狀態時呼叫。有新的一輪才重新取歷史。 */
  async update(state) {
    const training = this.state = state.training;
    this.offset = Date.now() / 1000 - state.now;
    this.live = training.live;
    if (this.live?.actors && this.live.envs) this.floor.blocks(this.live.actors, this.live.envs);
    this.summary();
    this.clock();
    this.wake();
    if (training.revision === this.revision || this.loading) return;
    this.loading = true;
    try {
      const history = await this.api("training"), before = this.history?.rounds.at(-1);
      this.history = history; this.revision = history.revision;
      this.speed = history.metrics.speed?.findLast?.(Number.isFinite);
      const last = history.rounds.at(-1);
      this.versions(training.versions);
      this.choose();
      for (const spark of [...this.sparks, this.speedChart]) { spark.set(history); this.reading(spark); }
      if (before != null && last > before) {
        const all = Object.values(history.versus).map(list => list.at(-1)), played = all.reduce((sum, v) => sum + v[1], 0), won = all.reduce((sum, v) => sum + v[0], 0);
        this.floor.finish(won, played - won);
      }
    } catch (error) { this.notify(error.message, true); }
    finally { this.loading = false; }
  }
  summary() {
    const t = this.state, live = this.live, whole = v => Math.round(v).toLocaleString("zh-TW");
    const round = live?.iteration ?? t.iteration;
    for (const id of ["train-round","hero-number"]) tickTo(id, round ?? NaN, whole);
    tickTo("total-games", t.games ?? NaN, whole);
    tickTo("total-decisions", t.decisions ?? NaN, v => v >= 1e4 ? `${whole(v / 1e4)} 萬` : whole(v));
    const best = t.versions?.best;
    this.get("train-origin").textContent = t.iteration == null ? "還沒有訓練紀錄"
      : `${best ? `實戰使用第 ${best} 版，` : ""}${t.running ? (t.owned ? "由這個視窗啟動" : "由其他視窗啟動") : "沒有在訓練"}`;
  }
  /* 半秒更新一次倒數與進度，不必等下一次查詢。 */
  clock() {
    if (!this.state || !(this.onPage || this.onHome)) return;
    const live = this.live, now = Date.now() / 1000 - this.offset, stage = live?.stage;
    const names = {start:"載入模型", collect:"收集對局", learn:"學習", compare:"正式比較"};
    const spent = live?.since ? Math.max(0, now - live.since) : 0, part = live?.span ? Math.min(.99, spent / live.span) : 0;
    const learning = live?.round_span && live.span ? live.round_span - live.span : 0;
    const left = !live?.span ? NaN : Math.max(0, live.span - spent) + (stage === "collect" ? learning : 0);
    const text = seconds => !Number.isFinite(seconds) ? "—" : seconds < 3 ? "快完成了" : duration(seconds);
    const row = (id, done, note) => {
      const node = this.get(id);
      node.classList.toggle("on", done > 0 && done < 1); node.classList.toggle("done", done >= 1);
      node.querySelector("b").style.transform = `scaleX(${done})`;
      node.querySelector("em").textContent = note;
    };
    const compare = stage === "compare", ratio = compare && live.total ? live.done / live.total : 0;
    this.get("phase-compare").hidden = !compare;
    for (const id of ["phase-collect","phase-learn"]) this.get(id).hidden = compare;
    if (compare) row("phase-compare", Math.max(.001, ratio), live.total ? `${live.done.toLocaleString()} / ${live.total.toLocaleString()} 局` : "準備中");
    else {
      row("phase-collect", stage === "learn" ? 1 : stage === "collect" ? Math.max(.001, part) : 0, stage === "learn" ? "完成" : stage === "collect" ? duration(spent) : "—");
      row("phase-learn", stage === "learn" ? Math.max(.001, part) : 0, stage === "learn" ? duration(spent) : "—");
    }
    const progress = compare ? ratio : stage === "learn" ? (live.round_span - live.span * (1 - part)) / live.round_span || part : stage === "collect" && live.round_span ? part * live.span / live.round_span : 0;
    this.get("hero-stage").textContent = names[stage] || (this.state.iteration == null ? "尚無資料" : "沒有在訓練");
    this.get("hero-percent").textContent = stage && stage !== "start" ? `${Math.floor(progress * 100)}%` : "";
    this.get("hero-meter").firstElementChild.style.transform = `scaleX(${clamp(progress, 0, 1)})`;
    this.get("hero-meter").setAttribute("aria-label", `目前進度 ${Math.floor(progress * 100)}%`);
    const compareLeft = compare && live.rate ? (live.total - live.done) / live.rate * 3600 : NaN;
    const plan = live?.plan_end ? live.plan_end - now : NaN;
    for (const id of ["round-left","hero-eta"]) this.get(id).textContent = compare ? text(compareLeft) : text(left);
    for (const id of ["plan-left","hero-plan"]) this.get(id).textContent = plan > 0 ? duration(plan) : "—";
    const speed = this.speed ? `每秒約 ${Math.round(this.speed).toLocaleString("zh-TW")} 次決策` : "";
    this.get("floor-label").textContent = !stage ? "沒有在訓練" : stage === "collect" ? `收集對局　${live.actors} 個程序 × ${live.envs} 局　${speed}`
      : stage === "learn" ? "學習　從這一輪的對局更新模型" : stage === "compare" ? "正式比較　新舊兩版打同一批對局" : "載入模型";
  }
  choose() {
    if (!this.history) return;
    const history = this.history, name = RIVALS.find(r => r[0] === this.key);
    this.chart.set(history, this.key, this.range);
    this.home.set(history, "fixed", 0);
    if (this.home.reveal === 0) this.home.play(1.3);
    for (const button of this.get("ranges").children) button.setAttribute("aria-pressed", String(Number(button.dataset.range) === this.range));
    this.get("rate-title").textContent = `對${name[1]}的勝率`;
    // 最近 20 輪對每種對手的勝率
    const from = history.rounds.findLastIndex(r => history.breaks.includes(r)) + 1, start = Math.max(from, history.rounds.length - WINDOW);
    for (const row of this.get("rivals").children) {
      const part = (history.versus[row.dataset.key] || []).slice(start), won = part.reduce((a, v) => a + v[0], 0), total = part.reduce((a, v) => a + v[1], 0), played = total < 30 ? 0 : total;  // 太少局的勝率沒有意義
      const p = won / played, e = 1.96 * Math.sqrt(p * (1 - p) / played), [bar, mark] = row.children[1].children;
      row.setAttribute("aria-pressed", String(row.dataset.key === this.key));
      row.disabled = !played;
      row.children[2].textContent = played ? `${(p * 100).toFixed(1)}%` : "—";
      mark.style.left = `${played ? p * 100 : 50}%`;
      bar.style.left = `${played ? clamp(p - e, 0, 1) * 100 : 50}%`; bar.style.width = `${played ? 200 * e : 0}%`;
      row.setAttribute("aria-label", played ? `對${row.firstChild.textContent}：${played} 局勝率 ${(p * 100).toFixed(1)}%，誤差 ${(e * 100).toFixed(1)}` : `${row.firstChild.textContent}：對局太少`);
    }
    const last = Object.values(history.versus).map(list => list.at(-1) || [0,0]), played = last.reduce((a, v) => a + v[1], 0), won = last.reduce((a, v) => a + v[0], 0);
    this.get("floor-result").textContent = played ? `上一輪 ${won} 勝 ${played - won} 敗` : "";
    this.point(this.cursor);
  }
  /* 游標指到某一輪：曲線、小圖與數字一起對齊那一輪。 */
  point(round) {
    if (this.cursor !== round) { this.cursor = round; this.chart.wake(); this.home.wake(); this.redraw(); }
    this.readout();
  }
  readout() {
    if (!this.history) return;
    const at = this.cursor ?? this.shown ?? this.history.rounds.at(-1), i = this.history.rounds.indexOf(at), p = this.chart.points?.[i], h = this.home.points?.[i];
    const write = v => v ? `${(v.p * 100).toFixed(1)}% ±${(v.e * 100).toFixed(1)}` : "場數不足";
    this.get("rate-readout").textContent = i < 0 ? "" : `第 ${at} 輪　${write(p)}${p ? `　${p.played.toLocaleString("zh-TW")} 局` : ""}`;
    this.get("home-rate-now").textContent = i < 0 ? "" : this.cursor == null ? write(h) : `第 ${at} 輪　${write(h)}`;
  }
  // 播放歷程時，小圖跟著曲線一起長出來。
  revealed(chart, round) {
    if (chart !== this.chart) return;
    const shown = chart.reveal < 1 ? round : null;
    this.get("rate-replay").disabled = chart.reveal < 1;
    if (shown === this.shown) return;
    this.shown = shown;
    this.redraw();
    this.readout();
  }
  reading(spark) {
    const value = this.shown != null && this.cursor == null ? spark.mean?.[spark.data?.rounds.indexOf(this.shown)] : spark.value();
    const gauge = GAUGES.find(g => g[0] === spark.key);
    spark.label.textContent = !Number.isFinite(value) ? "—" : gauge ? `${gauge[3](value)}${gauge[2] && ` ${gauge[2]}`}` : `${Math.round(value).toLocaleString("zh-TW")} 次/秒`;
  }
  /* 正式比較：同一批對局下，空心是舊版、實心是新版。 */
  versions(data) {
    const items = data?.items || [], target = this.get("versions");
    this.breakNames = new Map(items.filter(v => v.version && v.round != null).map(v => [v.round, `第 ${v.version} 版`]));
    const signature = JSON.stringify(data);
    if (signature === this.versionSignature) return;
    this.versionSignature = signature;
    if (!items.length) { target.replaceChildren(Object.assign(document.createElement("p"), {className:"dim", textContent:"還沒有正式比較"})); return; }
    const rates = items.flatMap(v => [v.new.rate, v.base.rate]), low = Math.floor(Math.min(...rates) * 20 - .4) / 20, high = Math.ceil(Math.max(...rates) * 20 + .4) / 20;
    const x = v => (v - low) / (high - low) * 100, pc = v => (v * 100).toFixed(1);
    target.replaceChildren(...[...items].reverse().map((v, i) => {
      const row = document.createElement("div"), used = v.version && v.version === data.best;
      row.className = `version${used ? " used" : ""}`;
      row.innerHTML = "<header><span></span><em></em></header><i><s></s><u></u><b></b></i><footer><span></span><span></span></footer>";
      const [head, bar, foot] = row.children, gain = (v.new.rate - v.base.rate) * 100;
      head.children[0].textContent = `${v.version ? `第 ${v.version} 版` : `新版 ${v.name.replace(/^candidate-/, "")}`}${used ? "　使用中" : v.version ? "" : "　未採用"}`;
      head.children[1].textContent = `${gain >= 0 ? "+" : "−"}${Math.abs(gain).toFixed(1)}`;
      foot.children[0].textContent = `${v.old ? `第 ${v.old} 版` : "起始模型"} ${pc(v.base.rate)}%`;
      foot.children[1].textContent = `${pc(v.new.rate)}%`;
      const [line, old, fresh] = bar.children, a = x(v.base.rate), b = x(v.new.rate);
      line.style.left = `${Math.min(a, b)}%`; line.style.width = `${Math.abs(b - a)}%`; old.style.left = `${a}%`; fresh.style.left = `${b}%`;
      fresh.style.setProperty("--from", `${a - b}%`);
      row.style.setProperty("--delay", `${i * 90}ms`);
      row.title = `${v.round != null ? `練到第 ${v.round} 輪，` : ""}新舊版各打同一批 ${v.new.games.toLocaleString("zh-TW")} 局`;
      return row;
    }));
  }
}
