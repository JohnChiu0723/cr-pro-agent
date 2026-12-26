"use strict";

/* 主控台的立體線框戰場。所有動作都來自訓練對局或示範對局的影格，沒有影格時只畫空場地。
   世界座標：x 為 18 格寬、z 為 32 格長（藍方在 +z）、y 向上。 */
const INK = "#ededed", GROUND = "#0a0a0a", SIDE = ["#6aa3e0", "#e05252"];
const LEVELS = [.1, .2, .36, .62, 1];
const SCENE_FONT = '12px "Cascadia Mono",Consolas,"Microsoft JhengHei UI",monospace';
const VIEWS = {
  idle: {pitch:.66, zoom:1, ghosts:0, phone:0},
  play: {yaw:0, pitch:.46, zoom:1.14, ghosts:0, phone:0},
  watch: {yaw:0, pitch:1.5, zoom:.86, ghosts:0, phone:0},
  train: {yaw:.5, pitch:.9, zoom:.34, ghosts:1, phone:0},
  real: {yaw:0, pitch:1.2, zoom:.8, ghosts:0, phone:1},
};
const TAU = Math.PI * 2;

function box(w, d, y0, y1, top = 1) {
  const [a, b, c, e] = [w / 2, d / 2, w * top / 2, d * top / 2];
  const v = [[-a,y0,-b],[a,y0,-b],[a,y0,b],[-a,y0,b],[-c,y1,-e],[c,y1,-e],[c,y1,e],[-c,y1,e]];
  return [[4,5,6,7],[3,2,6,7],[2,1,5,6],[1,0,4,5],[0,3,7,4]].map(face => face.map(i => v[i]));
}
const shift = (faces, x, z) => faces.map(face => face.map(([a,b,c]) => [a + x, b, c + z]));
function towerModel(king) {
  const s = king ? 1.32 : 1, h = king ? 3.5 : 2.7;
  const merlons = [];
  for (const [x,z] of [[-1,-1],[0,-1],[1,-1],[1,0],[1,1],[0,1],[-1,1],[-1,0]]) {
    merlons.push({x:x*1.12*s, z:z*1.12*s, faces:shift(box(.56*s,.56*s,h+.55,h+1.02), x*1.12*s, z*1.12*s)});
  }
  return {s, h, base:box(3.3*s,3.3*s,0,.32), body:box(2.5*s,2.5*s,.32,h,.86), rim:box(2.85*s,2.85*s,h,h+.55), merlons};
}
const TOWERS = [towerModel(false), towerModel(true)];

class ArenaScene {
  // plan：訓練頁的俯視棋盤，只留場地並標出單位名稱。
  constructor(view, id, tip, plan = false) {
    this.view = view;
    this.plan = plan;
    this.named = plan;  // 標出卡圖、單位名稱與血量
    this.canvas = document.getElementById(id);
    this.ctx = this.canvas.getContext("2d");
    this.tip = document.getElementById(tip);
    this.cam = {yaw:-.55, pitch:.66, zoom:1, ghosts:0, phone:0};
    this.mode = plan ? "watch" : "idle";
    if (plan) Object.assign(this.cam, {yaw:0, pitch:1.5, zoom:.86});
    this.userZoom = 1;
    this.movedAt = -1e9;
    this.blurred = !document.hasFocus();
    this.userPitch = 0;
    this.taps = [];
    this.targets = [];
    this.pointer = null;
    this.drag = null;
    this.idleAt = 0;
    this.counts = new Map();
    this.dropIndex = -1;
    this.cost = 0;
    this.reduced = matchMedia("(prefers-reduced-motion: reduce)");
    this.motion = localStorage.getItem("scene-motion") !== "off";
    this.buildGround();
    this.bind();
    new ResizeObserver(() => this.resize()).observe(this.canvas);
  }
  get moving() { return this.motion && !this.reduced.matches; }
  setMotion(on) {
    this.motion = on;
    localStorage.setItem("scene-motion", on ? "on" : "off");
    this.wake();
  }
  setMode(mode) {
    if (this.mode === mode) return;
    this.mode = mode;
    const goal = VIEWS[mode].yaw;
    // 轉最短的方向，不要繞整圈。
    if (goal != null) this.cam.yaw -= Math.round((this.cam.yaw - goal) / TAU) * TAU;
    this.wake();
  }
  active(on) {
    this.on = on;
    if (on) { this.last = null; this.wake(); }
    else { cancelAnimationFrame(this.raf); clearTimeout(this.later); this.raf = 0; }
  }
  wake() {
    clearTimeout(this.later);
    if (this.on && !this.raf) this.raf = requestAnimationFrame(now => this.tick(now));
  }
  resize() {
    const ratio = Math.min(1.5, devicePixelRatio || 1);
    const {clientWidth:w, clientHeight:h} = this.canvas;
    if (!w || !h) return;
    this.w = w; this.h = h; this.ratio = ratio;
    this.canvas.width = Math.round(w * ratio);
    this.canvas.height = Math.round(h * ratio);
    this.draw(performance.now());
    this.wake();
  }
  bind() {
    const c = this.canvas;
    const at = e => { const r = c.getBoundingClientRect(); return {x:e.clientX - r.left, y:e.clientY - r.top}; };
    c.onpointerdown = e => {
      this.drag = {...at(e), moved:0};
      c.setPointerCapture(e.pointerId);
      c.classList.add("dragging");
    };
    c.onpointermove = e => {
      const p = at(e);
      if (this.drag) {
        const dx = p.x - this.drag.x, dy = p.y - this.drag.y;
        this.drag.moved += Math.abs(dx) + Math.abs(dy);
        if (this.drag.moved > 4) {
          this.cam.yaw -= dx * .007;
          this.userPitch = Math.max(-.45, Math.min(.85, this.userPitch + dy * .005));
          this.idleAt = performance.now() + 2500;
        }
        Object.assign(this.drag, p);
      }
      this.pointer = p;
      this.movedAt = performance.now();
      this.wake();
    };
    const release = e => {
      if (this.drag && this.drag.moved <= 4 && e.type === "pointerup") {
        const hit = this.ground(at(e));
        if (hit) this.taps = [...this.taps.slice(-3), {...hit, at:performance.now()}];
      }
      this.drag = null;
      c.classList.remove("dragging");
      this.wake();
    };
    c.onpointerup = c.onpointercancel = release;
    c.onpointerleave = () => { this.pointer = null; this.wake(); };
    c.addEventListener("wheel", e => {
      e.preventDefault();
      this.userZoom = Math.max(.65, Math.min(2.4, this.userZoom * Math.exp(-e.deltaY * .0012)));
      this.wake();
    }, {passive:false});
    c.onkeydown = e => {
      const move = {ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,.08],ArrowDown:[0,-.08]}[e.key];
      if (!move) return;
      e.preventDefault();
      this.cam.yaw += move[0];
      this.userPitch = Math.max(-.45, Math.min(.85, this.userPitch + move[1]));
      this.idleAt = performance.now() + 2500;
      this.wake();
    };
    // 視窗不在前面時放慢，把資源留給訓練。
    window.addEventListener("blur", () => { this.blurred = true; });
    window.addEventListener("focus", () => { this.blurred = false; this.wake(); });
    c.addEventListener("pointerenter", () => this.wake());
  }

  /* ---------- 幾何 ---------- */
  buildGround() {
    // 看台：沿場地外緣的等距輪廓，角落以超橢圓收圓。
    this.stands = [];
    for (let k = 0; k < 7; k++) {
      const out = 1.1 + k * .82, y = k * k * .062, ring = [];
      for (let i = 0; i < 80; i++) {
        const a = i / 80 * TAU, c = Math.cos(a), s = Math.sin(a), n = 2 / (7 - k * .55);
        ring.push([Math.sign(c) * Math.abs(c) ** n * (9 + out), y, Math.sign(s) * Math.abs(s) ** n * (16 + out)]);
      }
      this.stands.push(ring);
    }
    this.dial = [];
    for (let i = 0; i < 180; i++) {
      const long = i % 15 === 0, r = 23.6;
      this.dial.push([i / 180 * TAU, r, r + (long ? 1.3 : i % 5 === 0 ? .8 : .4), long]);
    }
  }
  project(x, y, z) {
    const {cy, sy, cp, sp, scale} = this.p;
    const X = x * cy - z * sy, Z = x * sy + z * cy;
    const depth = 62 - (Z * cp + y * sp);
    const f = scale / depth;
    return [this.w / 2 + X * f, this.mid - (y * cp - Z * sp) * f, depth];
  }
  // project 在 y = 0 平面的反函數。
  ground({x, y}) {
    if (!this.p) return null;
    const {cy, sy, cp, sp, scale} = this.p;
    const u = (x - this.w / 2) / scale, v = (y - this.mid) / scale;
    const Z = v * 62 / (sp + v * cp), X = u * (62 - Z * cp);
    const wx = X * cy + Z * sy, wz = -X * sy + Z * cy;
    return Math.abs(wx) <= 9 && Math.abs(wz) <= 16 ? {x:wx, z:wz} : null;
  }
  // 地面起伏：出牌落點與點擊的波紋，加上游標下的隆起。
  lift(x, z) {
    let y = 0;
    for (const wave of this.waves) {
      const front = Math.hypot(x - wave.x, z - wave.z) - wave.age * 9;
      if (front > 2.5 || front < -5) continue;
      const fade = wave.size * Math.exp(-wave.age * 1.5);
      y += fade * (Math.exp(-front * front * .55) - .4 * Math.exp(-((front + 2) ** 2) * .6));
    }
    if (this.hover && this.moving) {
      const r2 = (x - this.hover.x) ** 2 + (z - this.hover.z) ** 2;
      if (r2 < 16) y += .75 * Math.exp(-r2 * .32);
    }
    return y;
  }
  seg(a, b, level) { this.lines[level].push(a[0], a[1], b[0], b[1]); }
  // 遠處的線淡一階，讓深度看得出來。
  fade(level, depth) { return Math.max(0, Math.min(4, level - (depth > 74 ? 1 : 0))); }
  flush() {
    const ctx = this.ctx;
    ctx.strokeStyle = INK;
    ctx.lineWidth = 1;
    this.lines.forEach((list, i) => {
      if (!list.length) return;
      ctx.globalAlpha = LEVELS[i];
      ctx.beginPath();
      for (let k = 0; k < list.length; k += 4) { ctx.moveTo(list[k], list[k+1]); ctx.lineTo(list[k+2], list[k+3]); }
      ctx.stroke();
      list.length = 0;
    });
    ctx.globalAlpha = 1;
  }
  path(points, close = false) {
    const ctx = this.ctx;
    ctx.beginPath();
    points.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
    if (close) ctx.closePath();
  }

  /* ---------- 迴圈 ---------- */
  tick(now) {
    this.raf = 0;
    if (!this.on) return;
    // 操作或視角移動時每秒 30 張，平常 20 張；視窗不在前面或有訓練在跑時 4 張，
    // 而且只在對局有新場面時畫、不自動轉動視角：每畫一次都會打斷顯示卡上的訓練。
    const pace = now - this.movedAt < 1000 || this.drag || this.settling ? 32 : this.blurred || this.busy ? 250 : 48;
    const wait = this.last == null ? 0 : pace - (now - this.last);
    if (wait > 4) { clearTimeout(this.later); this.later = setTimeout(() => this.wake(), wait); return; }
    const dt = this.last == null ? 0 : Math.min(.1, (now - this.last) / 1000);
    this.last = now;
    const goal = VIEWS[this.mode], cam = this.cam, ease = this.moving ? 1 - Math.exp(-dt * 4.5) : 1;
    let settling = false;  // 視角還在移動
    if (this.mode === "idle" && this.moving && !this.busy && !this.drag && now > this.idleAt) {
      cam.yaw += dt * TAU / 90;
      this.userPitch *= Math.exp(-dt * .35);
    }
    for (const key of ["yaw","pitch","zoom","ghosts","phone"]) {
      let target = goal[key];
      if (target == null || (key === "yaw" && (this.drag || now < this.idleAt))) continue;
      if (key === "pitch") target = Math.max(.2, Math.min(1.52, target + this.userPitch));
      if (key === "zoom") target *= this.userZoom;
      cam[key] += (target - cam[key]) * ease;
      if (Math.abs(target - cam[key]) > .002) settling = true;
    }
    this.view.player.advance(now);
    const start = performance.now();
    this.draw(now);
    this.cost += (performance.now() - start - this.cost) * .1;
    this.view.drawn();
    this.settling = settling;
    if (settling || this.drag) this.wake();
    else if (this.view.player.playing || this.taps.length || (this.moving && !this.busy)) this.later = setTimeout(() => this.wake(), Math.max(0, pace - (performance.now() - now) - 4));
  }

  draw(now) {
    if (!this.w) return;
    const {ctx, cam, w, h} = this, player = this.view.player;
    ctx.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.lineJoin = "round";
    this.mid = h * (this.plan ? .505 : .47);
    this.p = {cy:Math.cos(cam.yaw), sy:Math.sin(cam.yaw), cp:Math.cos(cam.pitch), sp:Math.sin(cam.pitch),
      scale:(this.plan ? Math.min(w / 16.2, h / 28.6) : Math.min(w / 46, h / 34)) * 62 * cam.zoom};
    this.lines = LEVELS.map(() => []);
    const frame = player.frames[player.index], after = player.frames[player.index + 1], time = player.seconds;
    const mix = frame && after ? Math.max(0, Math.min(1, (time - frame.seconds) / Math.max(.01, after.seconds - frame.seconds))) : 0;
    this.hover = this.pointer && !this.drag ? this.ground(this.pointer) : this.remote || null;
    const plays = frame ? this.recent(player, time) : [];
    this.taps = this.taps.filter(tap => now - tap.at < 3400);
    this.waves = !this.moving ? [] : this.taps.map(tap => ({x:tap.x, z:tap.z, age:(now - tap.at) / 1000, size:1.5}))
      .concat(plays.filter(e => e.age > .4).map(e => ({x:e.wx, z:e.wz, age:e.age - .4, size:.45 + e.cost * .16})));

    if (!this.plan) this.drawSurround();
    this.drawBoard(now);
    this.flush();
    if (frame) this.drawDrops(player);
    const boxes = this.drawObjects(frame, after, mix, player, now);
    this.drawPlays(plays, boxes);
    this.drawHover(frame);
  }
  drawSurround() {
    const {ghosts, phone} = this.cam;
    if (ghosts < .95 && phone < .5) {
      const rings = this.stands.map(ring => ring.map(([x,y,z]) => this.project(x, y + this.lift(x, z) * .6, z)));
      rings.forEach((ring, k) => ring.forEach((p, i) => {
        this.seg(p, ring[(i + 1) % ring.length], this.fade(k === 0 ? 3 : k === 6 ? 2 : 1, p[2]));
        if (k && i % 2 === 0) this.seg(rings[k-1][i], p, this.fade(k % 2 ? 1 : 0, p[2]));
      }));
      for (const [a, r0, r1, long] of this.dial) {
        const c = Math.cos(a), s = Math.sin(a);
        this.seg(this.project(c*r0, 0, s*r0), this.project(c*r1, 0, s*r1), long ? 3 : 1);
      }
    }
    if (ghosts > .02) {
      // 訓練時每個局面會試多種出法：周圍並列的場地。
      for (const gx of [-1,0,1]) for (const gz of [-1,0,1]) {
        if (!gx && !gz) continue;
        const x = gx * 25 * (.4 + ghosts * .6), z = gz * 39 * (.4 + ghosts * .6), at = (a,b) => this.project(x + a, 0, z + b);
        for (let i = -9; i <= 9; i += 3) this.seg(at(i,-16), at(i,16), Math.abs(i) === 9 ? 3 : 1);
        for (let i = -16; i <= 16; i += 4) this.seg(at(-9,i), at(9,i), Math.abs(i) === 16 ? 3 : 1);
        for (const [tx,tz,r] of [[0,13.2,2],[0,-13.2,2],[-5.5,10.2,1.5],[5.5,10.2,1.5],[-5.5,-10.2,1.5],[5.5,-10.2,1.5]]) {
          const c = [[-r,-r],[r,-r],[r,r],[-r,r]].map(([a,b]) => at(tx+a, tz+b));
          c.forEach((p,i) => this.seg(p, c[(i+1)%4], 2));
        }
      }
    }
    if (phone > .02) {
      // 真實環境：模擬器螢幕外框，比例同 720×1280。
      const a = 11.4 * phone, b = 11.4 * 16 / 9 * phone;
      for (const y of [0, -1.2]) {
        const c = [[-a,-b],[a,-b],[a,b],[-a,b]].map(([x,z]) => this.project(x, y, z));
        c.forEach((p,i) => this.seg(p, c[(i+1)%4], y ? 1 : 4));
      }
      for (const x of [-a,a]) for (const z of [-b,b]) this.seg(this.project(x,0,z), this.project(x,-1.2,z), 2);
    }
  }
  drawBoard(now) {
    const grid = [];
    for (let j = 0; j <= 32; j++) {
      const row = [];
      for (let i = 0; i <= 18; i++) {
        const y = this.lift(i - 9, j - 16), p = this.project(i - 9, y, j - 16);
        p.push(Math.abs(y) > .1 ? 1 : 0);
        row.push(p);
      }
      grid.push(row);
    }
    for (let j = 0; j <= 32; j++) for (let i = 0; i <= 18; i++) {
      const p = grid[j][i], edgeX = i === 0 || i === 18, edgeZ = j === 0 || j === 32;
      if (i < 18 && j !== 16) this.seg(p, grid[j][i+1], edgeZ ? 4 : j === 15 || j === 17 ? 3 : this.fade(1 + p[3], p[2]));
      if (j < 32 && (edgeX || (j !== 15 && j !== 16))) this.seg(p, grid[j+1][i], edgeX ? 4 : this.fade(1 + p[3], p[2]));
    }
    this.flush();
    const ctx = this.ctx, flow = this.moving ? now / 60 : 0;
    for (let k = 0; k < 4; k++) {
      const z = -.7 + k * .47;
      ctx.globalAlpha = k % 2 ? .5 : .28;
      ctx.setLineDash(k % 2 ? [9,7] : [3,6]);
      ctx.lineDashOffset = (k % 2 ? -1 : 1) * flow % 144;
      this.path([this.project(-9, 0, z), this.project(9, 0, z)]);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    for (const bx of [-5.5, 5.5]) {
      const zs = Array.from({length:11}, (_, i) => -1.7 + i * .34);
      const side = dx => zs.map(z => this.project(bx + dx, .42 * (1 - (z / 1.7) ** 2) + this.lift(bx, z) * .5, z));
      const a = side(-1.3), b = side(1.3);
      this.path([...a, ...[...b].reverse()], true);
      ctx.fillStyle = GROUND;
      ctx.fill();
      a.forEach((p, i) => {
        this.seg(p, b[i], i % 10 ? 2 : 4);
        if (i) { this.seg(a[i-1], p, 4); this.seg(b[i-1], b[i], 4); }
      });
    }
  }
  // 每格累計出牌次數，方塊越大次數越多。
  drawDrops(player) {
    if (this.dropId !== player.id || player.index < this.dropIndex) {
      this.counts.clear(); this.dropIndex = -1; this.dropId = player.id;
    }
    while (this.dropIndex < player.index) {
      for (const e of player.frames[++this.dropIndex].events) {
        if (!Number.isFinite(e.x) || !Number.isFinite(e.y)) continue;
        const key = [Math.floor(Math.min(17.99, e.x)), Math.floor(Math.min(31.99, e.y)), e.side].join();
        this.counts.set(key, (this.counts.get(key) || 0) + 1);
      }
    }
    const ctx = this.ctx;
    for (const [key, n] of this.counts) {
      const [i, j, side] = key.split(",").map(Number), x = i - 8.5, z = 15.5 - j;
      const r = Math.min(.46, .2 + n * .07), y = this.lift(x, z);
      this.path([[-r,-r],[r,-r],[r,r],[-r,r]].map(([a,b]) => this.project(x + a, y, z + b)), true);
      ctx.globalAlpha = Math.min(.7, .28 + n * .12);
      ctx.fillStyle = SIDE[side];
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  /* ---------- 塔與單位 ---------- */
  faces(faces, x, y, z, stroke, alpha, detail) {
    const ctx = this.ctx;
    faces.forEach((face, index) => {
      const p = face.map(([a,b,c]) => this.project(x + a, y + b, z + c));
      let area = 0;
      p.forEach((q, i) => { const r = p[(i+1) % p.length]; area += q[0] * r[1] - r[0] * q[1]; });
      if ((index ? area : -area) >= 0) return;  // 背向鏡頭
      this.path(p, true);
      ctx.fillStyle = GROUND;
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.globalAlpha = alpha;
      ctx.stroke();
      if (detail && index) {
        const between = (a, b, t) => [a[0] + (b[0]-a[0])*t, a[1] + (b[1]-a[1])*t];
        const at = (u, v) => between(between(p[0], p[1], u), between(p[3], p[2], u), v);
        ctx.globalAlpha = .3;
        ctx.beginPath();
        for (const t of [.2,.4,.6,.8]) {
          const l = at(0, t), r = at(1, t);
          ctx.moveTo(l[0], l[1]); ctx.lineTo(r[0], r[1]);
        }
        ctx.stroke();
        ctx.globalAlpha = alpha;
        this.path([[.4,.28],[.6,.28],[.6,.62],[.5,.72],[.4,.62]].map(([u,v]) => at(u, v)), true);
        ctx.fill();
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    });
  }
  towerAt(tower) {
    const king = tower.lane === "king";
    const x = king ? 0 : (tower.lane === "left") !== !!tower.side ? -5.5 : 5.5;
    return {x, z:(tower.side ? -1 : 1) * (king ? 13.2 : 10.2), king};
  }
  drawTower(tower, hit, time) {
    const {x, z, king} = this.towerAt(tower), m = TOWERS[+king], ctx = this.ctx, color = SIDE[tower.side];
    const y = this.lift(x, z) * .5;
    if (tower.hp === 0) {
      const at = (a,b) => this.project(x + a * m.s, y, z + b * m.s);
      ctx.strokeStyle = color; ctx.globalAlpha = .75;
      ctx.setLineDash([3,3]);
      this.path([at(-1.65,-1.65),at(1.65,-1.65),at(1.65,1.65),at(-1.65,1.65)], true); ctx.stroke();
      ctx.setLineDash([]);
      this.path([at(-1,-1),at(1,1)]); ctx.stroke();
      this.path([at(1,-1),at(-1,1)]); ctx.stroke();
      ctx.globalAlpha = 1;
      return null;
    }
    const tx = x + (hit && this.moving ? Math.sin(time * 60) * .12 : 0), edge = hit ? INK : color;
    this.faces(m.base, x, y, z, INK, .55);
    this.faces(m.body, tx, y, z, INK, .8, true);
    this.faces(m.rim, tx, y, z, edge, 1);
    const order = m.merlons.map(item => [this.project(x + item.x, 0, z + item.z)[2], item.faces]).sort((a,b) => b[0] - a[0]);
    for (const [, faces] of order) this.faces(faces, tx, y, z, edge, 1);
    if (king) {
      // 國王塔頂的皇冠：交錯的尖角。
      const low = [], high = [];
      for (let i = 0; i < 10; i++) {
        const a = i / 10 * TAU, c = Math.cos(a), s = Math.sin(a);
        low.push(this.project(tx + c * 1.02, y + m.h + 1.25, z + s * 1.02));
        high.push(this.project(tx + c * 1.22, y + m.h + (i % 2 ? 1.75 : 2.7), z + s * 1.22));
      }
      ctx.strokeStyle = INK;
      this.path(low, true); ctx.stroke();
      this.path(high, true); ctx.stroke();
      ctx.globalAlpha = .5;
      low.forEach((p, i) => { this.path([p, high[i]]); ctx.stroke(); });
      ctx.globalAlpha = 1;
    }
    return this.project(x, y + m.h + (king ? 2.8 : 1.1), z);
  }
  drawUnit(unit, trail) {
    const ctx = this.ctx, color = SIDE[unit.side], r = unit.r;
    const floor = this.lift(unit.x, unit.z), y = floor + (unit.air ? 2.6 : r + .1);
    ctx.strokeStyle = color;
    if (trail.length > 1) {
      ctx.globalAlpha = .45;
      this.path(trail.map(([x,z]) => this.project(x, unit.air ? 2.6 : .1, z)));
      ctx.stroke();
    }
    if (unit.air) {
      ctx.globalAlpha = .5; ctx.setLineDash([2,3]);
      this.path([this.project(unit.x, floor, unit.z), this.project(unit.x, y, unit.z)]);
      ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.globalAlpha = 1;
    if (unit.building) this.faces(box(r*2, r*2, 0, r*2, .8), unit.x, floor, unit.z, color, 1);
    else {
      const at = (a,b,c) => this.project(unit.x + a*r, y + b*r, unit.z + c*r);
      const top = at(0,1.25,0), low = at(0,-1,0), ring = [at(1,0,0),at(0,0,1),at(-1,0,0),at(0,0,-1)];
      const image = this.named && this.view.art(unit.name);
      if (image) {
        // 俯視棋盤用卡圖，外框是陣營色。
        const [x, z] = at(0,0,0), half = 11 + r * 4, size = Math.min(image.naturalWidth, image.naturalHeight) * .86;
        ctx.drawImage(image, (image.naturalWidth - size) / 2, 0, size, size, x - half, z - half, half * 2, half * 2);
        ctx.lineWidth = 2; ctx.strokeRect(x - half, z - half, half * 2, half * 2); ctx.lineWidth = 1;
        return [x, z + half - 14, 0];
      }
      // 八面體：只畫朝鏡頭的三角面。
      ctx.fillStyle = GROUND;
      for (let i = 0; i < 4; i++) for (const [p, q, s] of [[top,ring[i],ring[(i+1)%4]],[low,ring[(i+1)%4],ring[i]]]) {
        if ((q[0]-p[0]) * (s[1]-p[1]) - (q[1]-p[1]) * (s[0]-p[0]) <= 0) continue;
        this.path([p,q,s], true); ctx.fill(); ctx.stroke();
      }
    }
    return this.project(unit.x, y + r * 1.4, unit.z);
  }
  drawObjects(frame, after, mix, player, now) {
    const objects = [], before = player.frames[player.index - 1];
    const towers = frame?.towers || [0,1].flatMap(side => ["left","right","king"].map(lane => ({side,lane})));
    towers.forEach((tower, i) => {
      const {x, z} = this.towerAt(tower);
      objects.push({data:tower, tower:true, hit:!!before && before.towers[i].hp > tower.hp, depth:this.project(x,0,z)[2]});
    });
    if (frame) {
      const id = u => u.side + ":" + u.id, index = f => new Map(f.units.map(u => [id(u), u]));
      const goal = after ? index(after) : new Map(), past = [];
      for (let k = player.index - 1; k >= 0 && k > player.index - 13; k--) past.push(index(player.frames[k]));
      for (const u of frame.units) {
        const key = id(u), to = goal.get(key) || u;
        const x = u.x + (to.x - u.x) * mix - 9, z = 16 - (u.y + (to.y - u.y) * mix), trail = [[x,z]];
        for (const old of past) { const p = old.get(key); if (!p) break; trail.push([p.x - 9, 16 - p.y]); }
        const large = /(^|_)(giant|golem|pekka|balloon|hound|sparky)($|_)/.test(u.name) && !u.name.includes("mini");
        objects.push({data:{...u, x, z, r:u.building ? .8 : large ? .95 : .6}, trail, depth:this.project(x,0,z)[2]});
      }
    }
    this.targets = [];
    const callouts = [], boxes = [];
    this.ctx.lineWidth = 1;
    for (const item of objects.sort((a,b) => b.depth - a.depth)) {
      const top = item.tower ? this.drawTower(item.data, item.hit, now / 1000) : this.drawUnit(item.data, item.trail);
      if (!top) continue;
      this.targets.push({x:top[0], y:top[1] + (item.tower ? 26 : 8), tower:item.tower, data:item.data});
      if (item.tower && item.data.max) callouts.push([top, item.data]);
    }
    if (this.cam.zoom > .7) for (const [top, tower] of callouts) {
      this.callout(top, String(tower.hp), SIDE[tower.side], boxes, tower.hp / tower.max);
    }
    if (this.named) this.drawNames(boxes);
    return boxes;
  }
  drawNames(boxes) {
    const ctx = this.ctx;
    ctx.font = SCENE_FONT; ctx.textAlign = "center";
    for (const {x, y, tower, data} of this.targets) {
      if (tower) continue;
      if (Number.isFinite(data.hp)) {
        ctx.fillStyle = "#3a3a3a"; ctx.fillRect(x - 12, y - 14, 24, 2);
        ctx.fillStyle = SIDE[data.side]; ctx.fillRect(x - 12, y - 14, 24 * Math.min(1, data.hp), 2);
      }
      const text = this.view.label(data.name), half = ctx.measureText(text).width / 2 + 3;
      const cx = Math.max(half, Math.min(this.w - half, x)), rect = {l:cx - half, r:cx + half, t:y + 16, b:y + 31};
      if (boxes.some(b => rect.l < b.r && rect.r > b.l && rect.t < b.b && rect.b > b.t)) continue;
      boxes.push(rect);
      ctx.fillStyle = GROUND; ctx.globalAlpha = .8; ctx.fillRect(rect.l, rect.t, half * 2, 15);
      ctx.globalAlpha = 1; ctx.fillStyle = INK; ctx.fillText(text, cx, y + 28);
    }
  }
  // 引線標註：依序試幾個位置，會重疊就不畫。
  callout(from, text, color, boxes, gauge) {
    const ctx = this.ctx, dir = from[0] < this.w / 2 ? -1 : 1;
    ctx.font = SCENE_FONT;
    const width = ctx.measureText(text).width + 8;
    for (const [dx, dy] of [[16,-20],[26,-36],[40,-10],[34,-54]]) {
      const x = from[0] + dir * dx, y = from[1] + dy, end = x + dir * width;
      const rect = {l:Math.min(x, end) - 2, r:Math.max(x, end) + 2, t:y - 15, b:y + 5};
      if (rect.l < 4 || rect.r > this.w - 4 || rect.t < 40) continue;
      if (boxes.some(b => rect.l < b.r && rect.r > b.l && rect.t < b.b && rect.b > b.t)) continue;
      boxes.push(rect);
      ctx.fillStyle = GROUND; ctx.globalAlpha = .85;
      ctx.fillRect(rect.l, rect.t, rect.r - rect.l, 16);
      ctx.globalAlpha = 1; ctx.strokeStyle = color;
      this.path([from, [x, y], [end, y]]); ctx.stroke();
      if (gauge != null) { ctx.fillStyle = color; ctx.fillRect(Math.min(x, x + dir * width * gauge), y, width * gauge, 3); }
      ctx.fillStyle = INK; ctx.textAlign = dir > 0 ? "left" : "right";
      ctx.fillText(text, x + dir * 4, y - 4);
      return;
    }
  }

  /* ---------- 出牌與指標 ---------- */
  recent(player, time) {
    const list = [];
    for (let k = player.index; k >= 0 && player.frames[k].seconds > time - 4; k--) for (const e of player.frames[k].events) {
      if (!Number.isFinite(e.x) || !Number.isFinite(e.y)) continue;
      list.push({...e, age:Math.max(0, time - player.frames[k].seconds), wx:e.x - 9, wz:16 - e.y, cost:this.view.cost(e.card) || 3});
    }
    return list;
  }
  drawPlays(plays, boxes) {
    const ctx = this.ctx;
    for (const e of plays) {
      const z0 = e.side ? -13.2 : 13.2, reach = Math.min(1, e.age / .4), tail = Math.max(0, (e.age - .3) / .7);
      ctx.strokeStyle = SIDE[e.side];
      if (tail < 1) {
        const arc = [];
        for (let t = tail; t <= reach + .001; t += .04) {
          arc.push(this.project(e.wx * t, 5.2 * (1 - t) + 14 * t * (1 - t), z0 + (e.wz - z0) * t));
        }
        if (arc.length > 1) { ctx.lineWidth = 1.4; this.path(arc); ctx.stroke(); ctx.lineWidth = 1; }
      }
      const age = e.age - .4;
      if (age < 0) continue;
      for (const lag of [0, .22, .44]) {
        const a = age - lag;
        if (a < 0 || a > 1.4) continue;
        const r = (e.spell ? 1 : .5) + a * 2.6, ring = [];
        for (let i = 0; i < 28; i++) ring.push(this.project(e.wx + Math.cos(i/28*TAU)*r, .05, e.wz + Math.sin(i/28*TAU)*r));
        ctx.globalAlpha = 1 - a / 1.4;
        this.path(ring, true); ctx.stroke();
      }
      ctx.globalAlpha = 1;
      if (age < 2.6 && this.cam.zoom > .7) {
        this.callout(this.project(e.wx, .1, e.wz), this.view.label(e.card), SIDE[e.side], boxes);
      }
    }
  }
  // 標出一格與它的行列，回傳格子座標。
  cell(point) {
    const i = Math.min(17, Math.floor(point.x + 9)), j = Math.min(31, Math.max(0, Math.floor(16 - point.z)));
    const ctx = this.ctx, x = i - 9, z = 16 - j, on = (a,b) => this.project(a, this.lift(a, b), b);
    ctx.strokeStyle = INK;
    this.path([on(x,z), on(x+1,z), on(x+1,z-1), on(x,z-1)], true); ctx.stroke();
    ctx.globalAlpha = .4; ctx.setLineDash([2,4]);
    this.path([this.project(-9,0,z-.5), this.project(9,0,z-.5)]); ctx.stroke();
    this.path([this.project(x+.5,0,-16), this.project(x+.5,0,16)]); ctx.stroke();
    ctx.setLineDash([]); ctx.globalAlpha = 1;
    return [i, j];
  }
  drawHover(frame) {
    const tip = this.tip, at = this.pointer;
    if (!at || this.drag) { tip.hidden = true; if (this.remote) this.cell(this.remote); return; }
    let best = null, min = 30;
    for (const t of this.targets) {
      const d = Math.hypot(t.x - at.x, t.y - at.y);
      if (d < min && (t.tower || d < 15)) { best = t; min = d; }
    }
    const who = side => side ? "紅" : "藍", data = best?.data;
    let text = "";
    if (best && !best.tower) text = `${who(data.side)}　${this.view.label(data.name)}　血量 ${Number.isFinite(data.hp) ? Math.round(data.hp * 100) + "%" : "未知"}`;
    else if (data?.max) text = `${who(data.side)}　${data.lane === "king" ? "國王塔" : "公主塔"}　${data.hp} / ${data.max}`;
    else if (this.hover) {
      const [i, j] = this.cell(this.hover);
      const n = [0,1].reduce((sum, side) => sum + (this.counts.get([i,j,side].join()) || 0), 0);
      text = `格 ${i + 1}, ${j + 1}` + (frame ? `　出牌 ${n} 次` : "");
    }
    tip.hidden = !text;
    if (!text) return;
    if (tip.textContent !== text) tip.textContent = text;
    const flip = at.x + 24 + tip.offsetWidth > this.w;
    tip.style.transform = `translate(${Math.round(at.x + (flip ? -tip.offsetWidth - 14 : 16))}px,${Math.round(Math.min(this.h - 30, at.y + 14))}px)`;
  }
}

/* 示範對局的時間帶：上半藍方聖水、下半紅方聖水，刻線是出牌，可拖曳跳到任一時間。 */
class MatchStrip {
  constructor(view) {
    this.view = view;
    this.canvas = document.getElementById("strip-canvas");
    this.ctx = this.canvas.getContext("2d");
    this.layer = document.createElement("canvas");
    this.hover = null;
    const x = e => e.clientX - this.canvas.getBoundingClientRect().left;
    this.canvas.onpointerdown = e => { this.canvas.setPointerCapture(e.pointerId); this.seeking = true; this.seek(x(e)); };
    this.canvas.onpointermove = e => { this.hover = x(e); if (this.seeking) this.seek(this.hover); this.draw(); };
    this.canvas.onpointerup = this.canvas.onpointercancel = () => { this.seeking = false; };
    this.canvas.onpointerleave = () => { this.hover = null; this.draw(); };
    new ResizeObserver(() => { this.key = ""; this.draw(); }).observe(this.canvas);
  }
  get span() { return Math.max(1, this.view.player.frames.at(-1)?.seconds || 1); }
  toX(s) { return 16 + (this.w - 32) * s / this.span; }
  toTime(x) { return Math.max(0, Math.min(this.span, (x - 16) / (this.w - 32) * this.span)); }
  seek(x) { this.view.player.seek(this.toTime(x)); }
  paint(player) {
    const ratio = Math.min(2, devicePixelRatio || 1), {w, h} = this, ctx = this.layer.getContext("2d");
    for (const c of [this.canvas, this.layer]) { c.width = Math.round(w * ratio); c.height = Math.round(h * ratio); }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.font = SCENE_FONT;
    const mid = Math.round((h - 14) / 2) + .5, amp = mid - 8;
    ctx.strokeStyle = "#6a6a6a"; ctx.beginPath(); ctx.moveTo(16, mid); ctx.lineTo(w - 16, mid); ctx.stroke();
    ctx.fillStyle = "#a0a0a0";
    if (!player.frames.length) { ctx.fillText("尚無對局", 16, h - 4); return; }
    ctx.beginPath();
    for (let s = 0; s <= this.span; s += 5) {
      const x = Math.round(this.toX(s)) + .5, big = s % 30 === 0;
      ctx.moveTo(x, h - 14); ctx.lineTo(x, h - (big ? 7 : 11));
      if (big && x < w - 48) ctx.fillText(this.view.clock(s), x + 4, h - 3);
    }
    ctx.stroke();
    for (const side of [0,1]) {
      const sign = side ? 1 : -1;
      ctx.beginPath(); ctx.moveTo(this.toX(0), mid);
      for (const f of player.frames) ctx.lineTo(this.toX(f.seconds), mid + sign * f.sides[side].elixir / 10 * amp);
      ctx.strokeStyle = "#8c8c8c"; ctx.stroke();
      ctx.lineTo(this.toX(this.span), mid); ctx.closePath(); ctx.fillStyle = "#ffffff12"; ctx.fill();
      ctx.strokeStyle = SIDE[side]; ctx.beginPath();
      for (const f of player.frames) for (const e of f.events) if (e.side === side) {
        const x = Math.round(this.toX(f.seconds)) + .5;
        ctx.moveTo(x, mid); ctx.lineTo(x, mid + sign * (4 + (this.view.cost(e.card) || 3) * amp / 14));
      }
      ctx.stroke();
    }
  }
  draw() {
    const player = this.view.player, w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) return;
    const key = [player.id, player.frames.length, w, h, this.view.ready()].join();
    if (key !== this.key) { this.key = key; this.w = w; this.h = h; this.paint(player); }
    const ctx = this.ctx, ratio = this.canvas.width / w;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.drawImage(this.layer, 0, 0);
    if (!player.frames.length) return;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.fillStyle = INK; ctx.fillRect(Math.round(this.toX(player.seconds)), 0, 1, h - 14);
    if (this.hover == null) return;
    const time = this.toTime(this.hover), x = Math.round(this.toX(time));
    ctx.fillStyle = "#8c8c8c"; ctx.fillRect(x, 0, 1, h - 14);
    let near = null, gap = 5 * this.span / (w - 32);
    for (const f of player.frames) if (f.events.length && Math.abs(f.seconds - time) < gap) {
      near = {...f.events[0], seconds:f.seconds}; gap = Math.abs(f.seconds - time);
    }
    const text = near ? `${this.view.clock(near.seconds)} ${near.side ? "紅" : "藍"} ${this.view.label(near.card)}` : this.view.clock(time);
    ctx.font = SCENE_FONT;
    const width = Math.ceil(ctx.measureText(text).width) + 10, left = x + width + 6 > w ? x - width - 3 : x + 4;
    ctx.fillStyle = GROUND; ctx.fillRect(left, 2, width, 18); ctx.strokeStyle = "#6a6a6a"; ctx.strokeRect(left + .5, 2.5, width, 18);
    ctx.fillStyle = INK; ctx.fillText(text, left + 5, 15);
  }
}

/* 落點圖：32×18 格，藍方在左。和立體場景互相對照，停在一格上場景會標出同一格。 */
class DropMap {
  constructor(view, scene) {
    this.view = view;
    this.scene = scene;
    this.canvas = document.getElementById("drops");
    this.ctx = this.canvas.getContext("2d");
    this.count = document.getElementById("drops-count");
    this.canvas.onpointermove = e => {
      const r = this.canvas.getBoundingClientRect();
      scene.remote = {x:Math.min(17.9, (e.clientY - r.top) / r.height * 18) - 9, z:16 - Math.min(31.9, (e.clientX - r.left) / r.width * 32)};
      scene.wake();
    };
    this.canvas.onpointerleave = () => { scene.remote = null; scene.wake(); };
    new ResizeObserver(() => { this.key = ""; this.draw(); }).observe(this.canvas);
  }
  draw() {
    const {scene, canvas, ctx} = this, w = canvas.clientWidth, h = canvas.clientHeight, at = scene.hover;
    if (!w) return;
    const cell = at && [Math.min(17, Math.floor(at.x + 9)), Math.min(31, Math.max(0, Math.floor(16 - at.z)))];
    const total = [...scene.counts.values()].reduce((a, b) => a + b, 0);
    const key = [total, scene.dropId, cell, w].join();
    if (key === this.key) return;
    this.key = key;
    const ratio = Math.min(2, devicePixelRatio || 1), size = w / 32;
    canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.fillStyle = "#4a4a4a";
    for (let j = 0; j < 32; j++) for (let i = 0; i < 18; i++) if (j < 15 || j > 16) ctx.fillRect((j + .5) * size - .5, (i + .5) * size - .5, 1, 1);
    ctx.fillStyle = "#6a6a6a"; ctx.fillRect(16 * size, 0, 1, h);
    for (const [name, n] of scene.counts) {
      const [i, j, side] = name.split(",").map(Number), r = Math.min(size, 3 + n * 1.2);
      ctx.fillStyle = SIDE[side];
      ctx.fillRect((j + .5) * size - r / 2, (i + .5) * size - r / 2, r, r);
    }
    if (cell) {
      ctx.strokeStyle = INK; ctx.lineWidth = 1;
      ctx.strokeRect(cell[1] * size, cell[0] * size, size, size);
    }
    const here = cell && [0,1].reduce((sum, side) => sum + (scene.counts.get([...cell, side].join()) || 0), 0);
    this.count.textContent = cell ? `格 ${cell[0] + 1}, ${cell[1] + 1}　${here} 次` : total ? `共 ${total} 次` : "尚無資料";
  }
}
