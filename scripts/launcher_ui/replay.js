"use strict";

/* 示範頁的播放器。 */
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
    this.generation = 0;
    this.board = new ArenaScene(this, "board", "board-tip", true);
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
    this.board.wake();
    this.view.redraw();
  }
  drawn() {
    const frame = this.frames[this.index];
    if (frame && frame !== this.lastHud) {
      this.lastHud = frame;
      this.hud(frame);
    }
  }
  working() {
    const job = this.view.job();
    return !!job && job.exit == null;
  }

  active(page, hidden) {
    const show = page === "demo" && !hidden;
    this.board.active(show);
    if (show && !this.visible) {
      this.visible = true;
      this.lastNow = null;
      this.poll();
      this.interval = setInterval(() => this.poll(), 1200);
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
      this.seconds = end.seconds;
      if (end.result != null && !(this.follow && this.working())) {
        this.playing = false;
        this.permissions();
      }
    }
    this.index = this.indexAt(this.seconds);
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
      for (let i = 0; i < 14 && this.visible; i++) {
        const generation = this.generation;
        const data = await this.view.api(`replay?id=${encodeURIComponent(this.id)}&offset=${this.offset}`);
        if (generation !== this.generation || !this.visible) return;
        this.games = data.games;
        // 新的一場還在錄時先播完整的上一場；錄完再換，播放才不會停頓
        const fresh = data.games[0] && data.games[0] !== data.id;
        if (fresh && this.follow && this.playing) {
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

/* 訓練當下正在打的其中一場。訓練程式每走一步就送來一個場面，這裡只負責畫，不存檔也不重播。 */
const OPPONENTS = {current:"目前的自己", everlight:"起點模型", snapshot:"過去的自己", past:"過去的自己", push:"開局推進的對手",
  rush:"搶攻的對手", turtle:"死守的對手", saver:"存聖水的對手", scripted:"固定腳本"};
class LiveGame {
  constructor(view, cards) {
    this.view = view;
    this.cards = cards;  // 卡圖與卡名
    this.player = this;
    this.get = (id) => document.getElementById(id);
    this.after = 0;
    this.last = "";  // 上一場的結果
    this.drop();
    this.home = new ArenaScene(this, "scene", "scene-tip");
    this.train = new ArenaScene(this, "train-scene", "train-tip");
    this.train.named = true;
    this.train.userZoom = 1.15;
    this.strip = new MatchStrip(this);
    this.drops = new DropMap(this, this.home);
    setInterval(() => this.describe(), 500);
  }
  /* 場景與時間帶使用的介面 */
  ready() { return this.cards.ready(); }
  label(name) { return this.cards.label(name); }
  clock(seconds) { return this.cards.clock(seconds); }
  cost(card) { return this.cards.cost(card); }
  art(name) { return this.cards.art(name); }
  drawn() { if (this.onHome) { this.strip.draw(); this.drops.draw(); } }
  seek() {}
  get flowing() { return Date.now() / 1000 - this.offset - this.at < 4; }
  get playing() { return this.flowing; }

  drop() {
    this.frames = [];
    this.id = "";
    this.index = 0;
    this.seconds = 0;
    this.at = 0;
    this.offset ??= 0;
  }
  redraw() { this.home.wake(); this.train.wake(); }
  active(page, hidden) {
    this.onHome = page === "lobby" && !hidden;
    this.onTrain = page === "training" && !hidden;
    this.home.active(this.onHome);
    this.train.active(this.onTrain);
    this.visible = this.onHome || this.onTrain;
    if (this.visible) { this.describe(); this.listen(); }
  }
  async listen() {
    if (this.listening) return;
    this.listening = true;
    while (this.visible) {
      try {
        const {frames, now} = await this.view.api(`live?after=${this.after}`);
        this.offset = Date.now() / 1000 - now;
        for (const frame of frames) this.add(frame);
        if (frames.length) { this.describe(); this.redraw(); }
      } catch { await new Promise(done => setTimeout(done, 2000)); }
    }
    this.listening = false;
  }
  add(frame) {
    if (frame.game !== this.id) {
      this.drop();
      this.id = frame.game;
      this.seconds = frame.seconds;
    }
    this.after = frame.n;
    this.at = frame.at;
    this.frames.push(frame);
    if (frame.result != null) {
      const [blue, red] = frame.crowns, score = `${blue} 比 ${red}`;
      this.last = {0:`上一場 AI 以 ${score} 獲勝`, 1:`上一場 AI 以 ${score} 落敗`, draw:`上一場 ${score} 平手`}[frame.result] || "";
    }
  }
  // 由場景的動畫迴圈呼叫。慢半拍追著最新的場面走，單位才會平順移動。
  advance(now) {
    const dt = Math.min(.5, Math.max(0, (now - (this.lastNow ?? now)) / 1000));
    this.lastNow = now;
    if (!this.frames.length) return;
    const end = this.frames.at(-1).seconds, gap = end - this.seconds;
    this.seconds = gap > 4 ? end : this.seconds + gap * (1 - Math.exp(-dt / .5));
    if (end - this.seconds < .01) this.seconds = end;
    while (this.index + 1 < this.frames.length && this.frames[this.index + 1].seconds <= this.seconds) this.index++;
  }
  // 對局時間與真實時間的比，取最近十秒，中間停下來的不算。
  get rate() {
    const list = this.frames;
    let i = list.length - 1;
    const end = list[i];
    while (i > 0 && list[i].at - list[i-1].at < 3 && end.at - list[i].at < 10) i--;
    const spent = end ? end.at - list[i].at : 0;
    return spent > 3 ? (end.seconds - list[i].seconds) / spent : NaN;
  }
  describe() {
    if (!this.visible) return;
    const stage = this.view.stage(), flowing = this.flowing;
    if (!flowing && stage !== "collect" && stage !== "learn" && this.frames.length) { this.drop(); this.last = ""; this.redraw(); }
    const frame = this.frames.at(-1), rate = this.rate;
    const doing = {wait:"讀取中", start:"正在載入模型，對局還沒開始。", choose:"正在挑選起點，現在沒有訓練對局。", compare:"正在考試比較新舊版本，現在沒有訓練對局。",
      learn:frame ? "這一輪收集完了，AI 正在學習。這場停在這裡，下一輪接著打。" : "AI 正在學習，下一輪開始收集就會有畫面。",
      collect:frame ? (frame.iteration === this.view.round() ? "這場這一輪的份量打完了，正在等其他對局。" : "新的一輪正要開始，這場會接著打。") : "正在等訓練送出畫面。"}[stage]
      || "目前沒有在訓練。開始訓練後，這裡會直接播放正在打的對局。";
    const text = flowing ? ["同步播放訓練中的對局", Number.isFinite(rate) ? `約 ${rate.toFixed(rate < 1 ? 2 : 1)} 倍速` : "", this.last].filter(Boolean).join("，") + "。" : doing;
    const versus = frame ? `第 ${frame.iteration} 輪　AI（藍）對${OPPONENTS[frame.rival] || "對手"}（紅）　${this.clock(frame.seconds)}` : "";
    this.write("train-game", versus || "訓練對局");
    this.write("train-source", text);
    this.write("scene-label", versus || doing);
    const score = frame ? `紅 ${frame.crowns[1]} : ${frame.crowns[0]} 藍` : "";
    for (const id of ["scene-score","train-score"]) this.write(id, score);
  }
  write(id, text) { const node = this.get(id); if (node.textContent !== text) node.textContent = text; }
}
