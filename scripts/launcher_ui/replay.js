"use strict";

/* 示範對局的播放器。同一份影格同時餵給主控台的場景、示範頁的棋盤與時間帶。 */
class ArenaReplay {
  constructor(view) {
    this.view = view;
    this.player = this;
    this.get = (id) => document.getElementById(id);
    this.frames = [];
    this.games = [];
    this.id = "";
    this.offset = 0;
    this.index = 0;
    this.seconds = 0;
    this.speed = 1;
    this.playing = false;
    this.follow = true;
    this.starting = false;
    this.visible = false;
    this.onHome = false;
    this.generation = 0;
    this.home = new ArenaScene(this, "scene", "scene-tip");
    this.train = new ArenaScene(this, "train-scene", "train-tip");
    this.train.named = true;
    this.train.userZoom = 1.15;
    this.board = new ArenaScene(this, "board", "board-tip", true);
    this.strip = new MatchStrip(this);
    this.drops = new DropMap(this, this.home);
    this.images = new Map();
    this.get("replay-start").onclick = () => this.start();
    this.get("replay-play").onclick = () => this.toggle();
    this.get("replay-next").onclick = () => this.next();
    this.get("replay-speed").onchange = () => {
      this.speed = Number(this.get("replay-speed").value);
      if (this.view.canWrite() && this.working()) {
        this.view.api("spectate", {speed:this.speed}).catch(error => this.view.notify(error.message, true));
      }
    };
    this.get("replay-slider").oninput = (event) => {
      this.playing = false;
      this.seek(this.frames[Number(event.target.value)]?.seconds || 0);
    };
  }

  /* 場景與時間帶使用的介面 */
  ready() { return this.view.ready(); }
  label(name) { return this.view.label(name); }
  clock(seconds) { return this.view.countText(seconds); }
  cost(card) { return this.view.card(card)?.cost ?? 3; }
  art(name) {
    if (!this.images.has(name)) {
      const image = this.view.card(name)?.image ? this.view.picture(name) : null;
      if (!image && !this.ready()) return null;
      if (image) image.onload = () => this.redraw();
      this.images.set(name, image);
    }
    const image = this.images.get(name);
    return image?.complete && image.naturalWidth ? image : null;
  }
  redraw() {
    this.home.wake();
    this.train.wake();
    this.board.wake();
  }
  drawn() {
    const frame = this.frames[this.index];
    if (frame && frame !== this.lastHud) {
      this.lastHud = frame;
      this.hud(frame);
    }
    if (this.onHome) { this.strip.draw(); this.drops.draw(); }
  }
  working() {
    const job = this.view.job();
    return !!job && job.exit == null;
  }

  active(page, hidden) {
    const board = page === "demo" && !hidden;
    this.onHome = page === "lobby" && !hidden;
    this.onTrain = page === "training" && !hidden;
    this.loops = this.onHome || this.onTrain;  // 主控台和訓練頁自動播放最新一場
    this.home.active(this.onHome);
    this.train.active(this.onTrain);
    this.board.active(board);
    const show = this.loops || board;
    if (show && !this.visible) {
      this.visible = true;
      this.lastNow = null;
      this.poll();
      this.interval = setInterval(() => { this.poll(); this.renew(); }, 1200);
    } else if (!show && this.visible) {
      this.visible = false;
      clearInterval(this.interval);
    }
  }
  indexAt(seconds) {
    let i = Math.max(0, Math.min(this.index, this.frames.length - 1));
    while (i + 1 < this.frames.length && this.frames[i+1].seconds <= seconds) i++;
    while (i > 0 && this.frames[i].seconds > seconds) i--;
    return i;
  }
  seek(seconds) {
    if (!this.frames.length) return;
    this.follow = false;
    this.seconds = Math.max(0, Math.min(seconds, this.frames.at(-1).seconds));
    this.index = this.indexAt(this.seconds);
    this.redraw();
    this.permissions();
  }
  // 由場景的動畫迴圈呼叫，讓播放和畫面用同一個時鐘。
  advance(now) {
    const last = this.lastNow;
    this.lastNow = now;
    if (!this.playing || !this.frames.length || last == null) return;
    const end = this.frames.at(-1);
    // 錄製比播放慢時放慢速度，跟著新影格走，不要一頓一頓
    const pace = this.working() && end.result == null ? Math.min(1, Math.max(0, end.seconds - this.seconds) / 1.5) : 1;
    this.seconds += Math.min(.1, Math.max(0, (now - last) / 1000)) * this.speed * pace;
    if (this.seconds >= end.seconds) {
      if (this.loops && end.result != null && this.seconds > end.seconds + 3) {
        this.seconds = 0;  // 循環播放，結尾停三秒
      } else if (!this.loops) {
        this.seconds = end.seconds;
        if (end.result != null && !(this.follow && this.working())) {
          this.playing = false;
          this.permissions();
        }
      } else if (end.result == null) this.seconds = end.seconds;
    }
    this.index = this.indexAt(this.seconds);
  }

  // 訓練頁開著時，隔一段時間請啟動器用最新的模型再打一場。要不要錄由啟動器決定。
  async renew() {
    if (!this.onTrain || !this.view.canWrite() || this.working() || performance.now() - (this.asked ?? -1e9) < 20000) return;
    this.asked = performance.now();
    try { if ((await this.view.api("spectate", {auto:true})).job) this.view.refresh(); } catch { /* 下次再試 */ }
  }
  async start() {
    if (!this.view.canWrite() || this.starting) return;
    this.starting = true;
    this.permissions();
    try {
      const started = await this.view.api("spectate", {speed:this.speed});
      if (started.single) this.view.notify("訓練正在進行，這次只錄一場，錄製會比實際時間慢。");
      this.follow = true;
      this.playing = true;
      this.get("board-empty").textContent = "準備示範中";
      await this.view.refresh();
      await this.poll();
    } catch (error) { this.view.notify(error.message, true); }
    finally { this.starting = false; this.permissions(); }
  }
  async next() {
    const order = [...this.games].reverse();
    const next = order[order.indexOf(this.id) + 1];
    if (next) {
      this.choose(next);
      this.follow = false;
      this.playing = true;
      await this.poll();
      return;
    }
    if (this.working() && this.view.canWrite()) {
      try {
        await this.view.api("spectate", {next:true});
        this.follow = true;
        this.playing = true;
        this.view.notify("正在開下一局示範。");
      } catch (error) { this.view.notify(error.message, true); }
      return;
    }
    if (order.length > 1) { this.choose(order[0]); await this.poll(); }
  }
  choose(id) {
    this.generation++;
    this.id = id || "";
    this.frames = [];
    this.index = 0;
    this.offset = 0;
    this.seconds = 0;
    this.lastHud = null;
  }
  toggle() {
    if (!this.frames.length) return;
    if (!this.playing && this.index === this.frames.length - 1) {
      if (this.frames.at(-1).result != null) {
        this.index = 0;
        this.seconds = 0;
        this.follow = false;
      } else this.follow = true;
    }
    if (this.playing) this.follow = false;
    this.playing = !this.playing;
    this.lastNow = null;
    this.redraw();
    this.permissions();
  }
  permissions() {
    const working = this.working(), start = this.get("replay-start"), play = this.get("replay-play");
    start.hidden = working;
    start.disabled = !this.view.canWrite() || this.starting;
    start.textContent = this.starting ? "準備中" : "開始示範";
    play.hidden = !this.frames.length;
    play.textContent = this.playing ? "暫停" : "播放";
    this.get("replay-next").disabled = this.games.length < 2 && !working;
    this.get("replay-slider").disabled = this.frames.length < 2;
    if (!this.frames.length && this.view.job()?.exit != null) {
      this.get("board-empty").textContent = "示範未能啟動，請確認模型與模擬器資產。";
    }
  }
  async poll() {
    if (!this.visible || this.fetching) return;
    this.fetching = true;
    try {
      const first = !this.frames.length;
      for (let i = 0; i < 14 && this.visible; i++) {
        const generation = this.generation;
        const data = await this.view.api(`replay?id=${encodeURIComponent(this.id)}&offset=${this.offset}`);
        if (generation !== this.generation || !this.visible) return;
        this.games = data.games;
        // 新的一場還在錄時先播完整的上一場；錄完再換，播放才不會停頓
        const fresh = data.games[0] && data.games[0] !== data.id;
        if (fresh && (this.loops ? !this.working() : this.follow && this.playing)) {
          this.choose(data.games[0]);
          continue;
        }
        if (data.id && this.id !== data.id) this.choose(data.id);
        this.offset = data.offset;
        if (!data.frames.length) break;
        this.frames.push(...data.frames);
      }
      this.get("board-empty").hidden = !!this.frames.length;
      if (this.frames.length) {
        this.get("replay-slider").max = this.frames.length - 1;
        if (first && this.loops) this.playing = this.home.moving;
        this.redraw();
      } else if (this.working()) this.get("board-empty").textContent = "載入模型中";
      this.permissions();
    } catch (error) {
      if (!this.frames.length) this.get("board-empty").textContent = error.message;
    } finally { this.fetching = false; }
  }

  hud(frame) {
    const names = ["blue","red"], time = this.clock(frame.seconds), slider = this.get("replay-slider");
    this.get("replay-time").textContent = time;
    slider.value = this.index;
    slider.setAttribute("aria-valuetext", time);
    const results = {0:"藍方獲勝",1:"紅方獲勝",draw:"平手",fault:"示範中斷",truncated:"達到模擬上限",skipped:"略過此局"};
    const outcome = this.get("replay-result");
    outcome.textContent = results[frame.result] || "";
    outcome.hidden = !outcome.textContent;
    const [blue, red] = frame.models || Array(2).fill(frame.round ? `第 ${frame.round} 輪模型` : "起始模型");
    this.get("replay-label").textContent = frame.models ? `藍方是${blue}，紅方是${red}` : `${blue}自己對打`;
    const versus = blue === red ? blue : `${blue}對${red}`, score = `紅 ${frame.crowns[1]} : ${frame.crowns[0]} 藍`;
    this.get("scene-label").textContent = `${frame.run ? "模擬對局" : "示範對局"}　${versus}　${time}`;
    this.get("train-game").textContent = `模擬器實際對局　${blue}（藍）對${red}（紅）　${time}`;
    for (const id of ["scene-score","train-score"]) this.get(id).textContent = score;
    frame.sides.forEach((side, i) => {
      const target = names[i];
      this.get(`score-${target}`).textContent = frame.crowns[i];
      this.get(`${target}-elixir`).textContent = side.elixir.toFixed(1);
      this.get(`${target}-gauge`).value = side.elixir;
      const signature = JSON.stringify([side.hand, side.next, this.ready()]);
      if (this["hand" + i] === signature) return;
      this["hand" + i] = signature;
      this.get(`${target}-hand`).replaceChildren(...side.hand.map(card => {
        const holder = document.createElement("span");
        holder.title = card ? this.label(card) : "補牌中";
        holder.append(this.view.picture(card) || "—");
        return holder;
      }));
      this.get(`${target}-next`).replaceChildren(this.view.picture(side.next) || "—");
    });
    const events = [];
    for (let i = this.index; i >= 0 && events.length < 12; i--) events.push(...[...this.frames[i].events].reverse());
    const signature = JSON.stringify([events, this.ready()]);
    if (signature === this.eventSignature) return;
    this.eventSignature = signature;
    this.get("replay-events").replaceChildren(...(events.length ? events : [null]).map(event => {
      const row = document.createElement("li");
      if (!event) { row.textContent = "尚無出牌"; return row; }
      const at = document.createElement("time"), side = document.createElement("b");
      at.textContent = this.clock(event.tick * .05);
      side.className = names[event.side];
      side.textContent = event.side ? "紅" : "藍";
      row.append(at, side, this.label(event.card) + (event.ability ? "的技能" : ""));
      return row;
    }));
  }
}
