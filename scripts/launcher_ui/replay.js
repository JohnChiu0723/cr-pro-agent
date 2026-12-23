"use strict";

class ArenaReplay {
  constructor(view) {
    this.view = view;
    this.get = (id) => document.getElementById(id);
    this.board = this.get("board");
    this.ctx = this.board.getContext("2d");
    this.frames = [];
    this.games = [];
    this.id = "";
    this.offset = 0;
    this.index = 0;
    this.seconds = 0;
    this.images = new Map();
    this.terrain = new Map();
    this.unitsOnScreen = [];
    this.hoverPoint = null;
    this.pinnedUnit = null;
    this.layers = {names:true, health:true, grid:true};
    this.visible = false;
    this.playing = false;
    this.follow = true;
    this.generation = 0;
    this.speed = 1;
    this.reduced = matchMedia("(prefers-reduced-motion: reduce)");
    this.get("replay-start").onclick = () => this.start();
    this.get("replay-play").onclick = () => this.toggle();
    this.get("replay-next").onclick = () => this.next();
    this.get("replay-speed").onchange = () => {
      this.speed = Number(this.get("replay-speed").value);
      if (this.view.canWrite() && this.view.job()?.exit == null && this.view.job()) {
        this.view.api("spectate",{speed:this.speed}).catch(e => this.view.notify(e.message,true));
      }
    };
    this.get("replay-slider").oninput = e => {
      this.playing = false;
      this.follow = false;
      this.index = Number(e.target.value);
      this.seconds = this.frames[this.index]?.seconds || 0;
      this.draw(0);
      this.permissions();
    };
    document.querySelectorAll("[data-overlay]").forEach(box => box.onchange = () => {
      this.layers[box.dataset.overlay] = box.checked;
      this.draw(0);
    });
    this.board.onpointermove = e => {
      this.hoverPoint = this.pointer(e);
      this.inspect();
    };
    this.board.onpointerleave = () => {this.hoverPoint = null; this.inspect();};
    this.board.onclick = e => {
      const unit = this.pick(this.pointer(e));
      this.pinnedUnit = unit?.key === this.pinnedUnit ? null : unit?.key;
      this.inspect();
    };
    this.board.onkeydown = e => {
      if (e.key === "Escape") this.pinnedUnit = null;
      else if (["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key) && this.unitsOnScreen.length) {
        e.preventDefault();
        const list = this.unitsOnScreen;
        const at = list.findIndex(unit => unit.key === this.pinnedUnit);
        this.pinnedUnit = list[(at + (at < 0 || /Right|Down/.test(e.key) ? 1 : list.length - 1)) % list.length].key;
      } else return;
      this.inspect();
    };
    this.draw(0);
  }
  pointer(e) {
    const rect = this.board.getBoundingClientRect();
    return {x:(e.clientX-rect.left)*18/rect.width,y:(e.clientY-rect.top)*32/rect.height};
  }
  pick(point) {
    if (!point) return null;
    let found = null, min = Infinity;
    for (const unit of this.unitsOnScreen) {
      const distance = Math.hypot(unit.x-point.x,unit.y-point.y);
      if (distance <= unit.radius + .15 && distance < min) {found = unit; min = distance;}
    }
    return found;
  }
  inspect() {
    const unit = this.pick(this.hoverPoint) || this.unitsOnScreen.find(u => u.key === this.pinnedUnit);
    const tooltip = this.get("unit-inspect");
    tooltip.hidden = !unit;
    if (!unit) return;
    const text = `${this.view.label(unit.name)} · 血量 ${Number.isFinite(unit.hp) ? Math.round(unit.hp * 100) + "%" : "未知"}`;
    if (tooltip.textContent !== text) tooltip.textContent = text;
    tooltip.classList.toggle("red",!!unit.side);
    const width = this.board.clientWidth, height = this.board.clientHeight;
    tooltip.style.left = `${Math.max(3, Math.min(width-tooltip.offsetWidth-3, unit.x/18*width-tooltip.offsetWidth/2))}px`;
    const above = unit.y/32*height - tooltip.offsetHeight - 17;
    tooltip.style.top = `${above > 3 ? above : unit.y/32*height + 16}px`;
  }
  active(value) {
    if (value === this.visible) return;
    this.visible = value;
    if (value) {
      this.poll();
      this.interval = setInterval(() => this.poll(), 1200);
      this.lastTime = null;
      this.animate();
    } else {
      clearInterval(this.interval);
      cancelAnimationFrame(this.raf);
    }
  }
  async start() {
    if (!this.view.canWrite() || this.starting) return;
    this.starting = true;
    this.permissions();
    try {
      await this.view.api("spectate",{speed:this.speed});
      this.follow = true;
      this.playing = true;
      this.get("board-empty").textContent = "正在準備 CPU 示範…";
      await this.view.refresh();
      await this.poll();
    } catch (error) {this.view.notify(error.message,true);}
    finally {this.starting = false; this.permissions();}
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
    if (this.view.job()?.exit == null && this.view.job() && this.view.canWrite()) {
      try {
        await this.view.api("spectate",{next:true});
        this.follow = true;
        this.playing = true;
        this.view.notify("正在開下一局示範。");
      } catch (e) {this.view.notify(e.message,true);}
      return;
    }
    if (order.length > 1) {this.choose(order[0]); await this.poll();}
  }
  choose(id) {
    this.generation++;
    this.id = id || "";
    this.frames = [];
    this.index = 0;
    this.offset = 0;
    this.seconds = 0;
    this.lastHud = null;
    this.pinnedUnit = null;
    this.hoverPoint = null;
  }
  toggle() {
    if (!this.frames.length) return;
    if (!this.playing && this.index === this.frames.length - 1) {
      if (this.frames.at(-1).result != null) {
        this.index = 0;
        this.seconds = this.frames[0].seconds;
        this.follow = false;
      } else this.follow = true;
    }
    if (this.playing) this.follow = false;
    this.playing = !this.playing;
    this.lastTime = null;
    this.permissions();
  }
  permissions() {
    const job = this.view.job(), working = job && job.exit == null;
    const play = this.get("replay-play"), start = this.get("replay-start");
    start.hidden = !!working;
    start.disabled = !this.view.canWrite() || this.starting;
    start.textContent = this.starting ? "準備中…" : "開始示範";
    play.hidden = !this.frames.length;
    play.textContent = this.playing ? "暫停" : "播放";
    this.get("replay-next").disabled = this.games.length < 2 && !working;
    this.get("replay-slider").disabled = this.frames.length < 2;
    if (!this.frames.length && job?.exit != null) {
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
        if (this.follow && this.playing && data.games[0] && data.games[0] !== data.id) {
          this.choose(data.games[0]);
          continue;
        }
        if (data.id && this.id !== data.id) this.choose(data.id);
        this.offset = data.offset;
        if (!data.frames.length) break;
        this.frames.push(...data.frames);
      }
      if (this.frames.length) {
        const slider = this.get("replay-slider");
        slider.max = this.frames.length - 1;
        this.get("board-empty").hidden = true;
        this.draw(0);
      }
      const job = this.view.job();
      if (!this.frames.length && job && job.exit == null) this.get("board-empty").textContent = "正在載入模型與示範影格…";
      this.permissions();
    } catch (error) {
      if (!this.frames.length) this.get("board-empty").textContent = error.message;
    } finally { this.fetching = false; }
  }
  animate(now) {
    if (!this.visible) return;
    if (this.playing && this.frames.length) {
      if (Number.isFinite(now) && this.lastTime != null && now - this.lastTime < 30) {
        this.raf = requestAnimationFrame(next => this.animate(next));
        return;
      }
      const dt = !Number.isFinite(now) || this.lastTime == null ? 0 : Math.min(.1,(now - this.lastTime)/1000);
      this.seconds += dt * this.speed;
      const end = this.frames.at(-1);
      while (this.index + 1 < this.frames.length && this.frames[this.index+1].seconds <= this.seconds) this.index++;
      if (this.index === this.frames.length - 1) {
        this.seconds = end.seconds;
        if (end.result != null && (!this.follow || this.view.job()?.exit != null || !this.view.job())) {
          this.playing = false;
          this.permissions();
        }
      }
      const here = this.frames[this.index], after = this.frames[this.index+1];
      const mix = !this.reduced.matches && after ? Math.min(1,(this.seconds - here.seconds) / Math.max(.01, after.seconds - here.seconds)) : 0;
      this.draw(mix);
    }
    if (Number.isFinite(now)) this.lastTime = now;
    this.raf = requestAnimationFrame(next => this.animate(next));
  }
  art(name) {
    if (!this.images.has(name)) {
      const img = this.view.picture(name, false);
      if (img) img.onload = () => {if (this.visible && !this.playing) this.draw(0);};
      this.images.set(name,img);
    }
    const image = this.images.get(name);
    return image?.complete && image.naturalWidth ? image : null;
  }
  hud(frame) {
    const index = this.index;
    const time = this.view.countText(frame.seconds);
    this.get("replay-time").textContent = time;
    this.get("replay-slider").value = index;
    this.get("replay-slider").setAttribute("aria-valuetext",time);
    const names = ["blue","red"];
    const results = {0:"藍方獲勝",1:"紅方獲勝",draw:"平手",fault:"示範中斷",truncated:"達到模擬上限",skipped:"略過此局"};
    const outcome = this.get("replay-result");
    outcome.textContent = results[frame.result] || "";
    outcome.hidden = !outcome.textContent;
    names.forEach((name,i) => {
      const score = this.get(`score-${name}`), value = String(frame.crowns[i]);
      if (score.textContent === value) return;
      const previous = score.textContent;
      score.textContent = value;
      if (!this.reduced.matches && previous !== "—") {
        score.parentNode.classList.remove("crown-change");
        void score.parentNode.offsetWidth;
        score.parentNode.classList.add("crown-change");
      }
    });
    this.get("replay-label").textContent = frame.round
      ? `示範對局：目前採用的模型（第 ${frame.round} 輪）自己對打`
      : "示範對局：起始模型自己對打";
    frame.sides.forEach((side,i) => {
      const target = names[i];
      this.get(target+"-elixir").textContent = side.elixir.toFixed(1);
      this.get(target+"-gauge").value = side.elixir;
      const signature = JSON.stringify([side.hand,side.next]);
      if (this["hand"+i] !== signature) {
        this["hand"+i] = signature;
        this.get(target+"-hand").replaceChildren(...side.hand.map(card => {
          const holder = document.createElement("span");
          holder.title = card ? this.view.label(card) : "補牌中";
          holder.append(this.view.picture(card) || "—");
          return holder;
        }));
        this.get(target+"-next").replaceChildren(this.view.picture(side.next) || "—");
      }
    });
    const events = [];
    for (let i = index; i >= 0 && events.length < 6; i--) {
      for (const event of [...this.frames[i].events].reverse()) events.push(event);
    }
    const sig = JSON.stringify(events);
    if (sig !== this.eventSignature) {
      this.eventSignature = sig;
      const lines = events.map(event => {
        const row = document.createElement("li");
        const time = document.createElement("time");
        time.textContent = this.view.countText(event.tick *.05);
        const side = document.createElement("b");
        side.className = names[event.side];
        side.textContent = event.side ? "紅方" : "藍方";
        row.append(time,side,`出 ${this.view.label(event.card)}`);
        return row;
      });
      if (!lines.length) {
        const empty = document.createElement("li");
        empty.textContent = "尚無出牌事件";
        lines.push(empty);
      }
      this.get("replay-events").replaceChildren(...lines);
    }
  }
  field(ctx) {
    const key = this.layers.grid;
    if (!this.terrain.has(key)) {
      const layer = document.createElement("canvas");
      layer.width = this.board.width; layer.height = this.board.height;
      const surface = layer.getContext("2d");
      surface.scale(layer.width/18,layer.height/32);
      this.paintTerrain(surface,key);
      this.terrain.set(key,layer);
    }
    ctx.drawImage(this.terrain.get(key),0,0,18,32);
  }
  paintTerrain(ctx,grid) {
    let seed = 3591;
    const random = () => ((seed = (seed*1664525+1013904223)>>>0)/4294967296);
    const lawn = ctx.createRadialGradient(9,16,0,9,16,19);
    lawn.addColorStop(0,"#61754c");lawn.addColorStop(.66,"#425942");lawn.addColorStop(1,"#253d34");
    ctx.fillStyle=lawn;ctx.fillRect(0,0,18,32);
    if (grid) for(let y=0;y<32;y++) for(let x=0;x<18;x++) {
      ctx.fillStyle=(x+y)%2?"#b8c48617":"#122a2728";ctx.fillRect(x,y,1,1);
      ctx.fillStyle="#d3dba513";ctx.fillRect(x,y,1,.035);
    }
    for(let i=0;i<3600;i++) {
      const x=random()*18,y=random()*32;
      ctx.fillStyle=i%3===0?"#c2c69425":"#162c2a32";ctx.fillRect(x,y,.022+random()*.105,.035+random()*.09);
    }
    for(const x of [3.43,14.53]) for(const y of [14.26,17.74]) {
      ctx.save();ctx.translate(x,y);ctx.scale(1,1.6);
      const trail=ctx.createRadialGradient(0,0,0,0,0,1.62);
      trail.addColorStop(0,"#bbb08b50");trail.addColorStop(1,"#c0a37800");
      ctx.fillStyle=trail;ctx.fillRect(-2,-2,4,4);ctx.restore();
    }
    ctx.fillStyle="#1e302e";ctx.fillRect(0,14.43,18,3.14);
    const river=ctx.createLinearGradient(0,14.8,0,17.2);
    river.addColorStop(0,"#243e50");river.addColorStop(.4,"#40697c");river.addColorStop(.6,"#3e687e");river.addColorStop(1,"#273f53");
    ctx.fillStyle=river;ctx.fillRect(0,14.81,18,2.38);
    for(let i=0;i<96;i++) {
      const x=random()*18,y=14.96+random()*2.05,w=.1+random()*.68;
      ctx.fillStyle=i%4===0?"#b7dad634":"#1a455926";ctx.fillRect(x,y,w,.025+random()*.023);
    }
    for(const y of [14.48,17.22]) for(let x=0;x<18;x+=.56) {
      ctx.fillStyle=["#68726c","#7d8375","#52625c"][Math.floor(random()*3)];
      ctx.fillRect(x+.025,y+random()*.09,.51,.23);
      ctx.fillStyle="#aab19b62";ctx.fillRect(x+.04,y,.46,.04);
    }
    for (const x of [2.13,13.23]) {
      ctx.fillStyle="#172731b0";ctx.fillRect(x+.23,14.34,2.73,3.45);
      ctx.fillStyle="#37342c";ctx.fillRect(x-.14,14.45,2.86,3.12);
      for(let i=0;i<11;i++){
        const y=14.49+i*.276;
        ctx.fillStyle=["#927251","#ae8b63","#a37f56"][Math.floor(random()*3)];
        ctx.fillRect(x,y,2.57,.251);
        ctx.fillStyle="#e8c69765";ctx.fillRect(x+.13,y+.025,2.31,.028);
        ctx.fillStyle="#422d2990";ctx.fillRect(x+.42+random(),y+.145,.63,.025);
      }
      for(const rail of [x-.1,x+2.49]){
        ctx.fillStyle="#bfa280";ctx.fillRect(rail,14.35,.18,3.3);
        ctx.fillStyle="#4b453c";ctx.fillRect(rail+.125,14.42,.09,3.2);
        for(const y of [14.32,15.88,17.45]){
          ctx.fillStyle="#6f6555";ctx.fillRect(rail-.1,y,.33,.27);
          ctx.fillStyle="#d6b995";ctx.fillRect(rail-.06,y-.02,.25,.11);
        }
      }
    }
    ctx.fillStyle="#243736";
    ctx.fillRect(0,0,.46,32);ctx.fillRect(17.54,0,.46,32);
    ctx.fillRect(0,0,18,.44);ctx.fillRect(0,31.56,18,.44);
    for(let i=0;i<48;i++) {
      for(const x of [0,17.56]) {
        ctx.fillStyle=i%3===0?"#71817a":i%2===0?"#56675f":"#627472";
        ctx.fillRect(x,i*.674,.42,.63);ctx.fillStyle="#b4bc9d4a";ctx.fillRect(x,i*.674,.42,.065);
      }
    }
    for(const y of [0,31.59]) for(let i=0;i<23;i++) {
      ctx.fillStyle=i%2===0?"#657672":"#4d615c";ctx.fillRect(i*.8,y,.74,.39);
      ctx.fillStyle="#a6b49b4a";ctx.fillRect(i*.8,y,.74,.05);
    }
    ctx.save();ctx.translate(9,16);ctx.rotate(Math.PI/4);
    ctx.strokeStyle="#9fc3c968";ctx.lineWidth=.06;ctx.strokeRect(-.42,-.42,.84,.84);ctx.strokeRect(-.31,-.31,.62,.62);
    ctx.restore();
  }
  hp(ctx,x,y,width,amount,side) {
    ctx.fillStyle="#121927";ctx.fillRect(x-width/2,y,width,.26);
    ctx.fillStyle=side ? "#f18174" : "#81c7ff";ctx.fillRect(x-width/2+.04,y+.04,(width-.08)*Math.max(0,Math.min(1,amount)),.18);
  }
  towerPosition(tower) {
    const king = tower.lane === "king";
    const x = king ? 9 : (tower.lane === "left") !== !!tower.side ? 3.45 : 14.55;
    const y = tower.side ? (king ? 2.45 : 5.7) : (king ? 29.55 : 26.3);
    return {x,y,king};
  }
  tower(ctx,tower,flash) {
    const {x,y,king} = this.towerPosition(tower);
    const color = tower.side ? "#b55550" : "#477bb5";
    ctx.save();ctx.translate(x,y);ctx.scale(king ? 1.2 : 1,1);
    ctx.fillStyle="#13231cab";ctx.beginPath();ctx.ellipse(.24,.78,1.54,.76,0,0,Math.PI*2);ctx.fill();
    ctx.fillStyle="#465551";ctx.fillRect(-1.35,.76,2.7,.45);
    ctx.fillStyle="#798779";ctx.fillRect(-1.44,.69,2.81,.22);
    ctx.fillStyle="#98a08c";ctx.fillRect(-1.3,.63,2.63,.09);
    if (tower.hp === 0) {
      for(const [dx,dy,w,rot,tone] of [
        [-.83,.35,.71,-.27,"#788279"],[-.28,.5,.72,.22,"#9a9d8c"],[.78,.43,.64,.17,"#576860"],
        [.41,.02,.61,-.32,"#a0a491"],[-.52,-.12,.56,.44,"#7b8981"],[.84,-.06,.38,.71,color],
        [-.07,.15,.48,-.22,"#505d5b"],[.02,-.37,.42,.4,"#858b7c"],
      ]){
        ctx.save();ctx.translate(dx,dy);ctx.rotate(rot);ctx.fillStyle="#273631";ctx.fillRect(-.14,-.08,w,.33);
        ctx.fillStyle=tone;ctx.fillRect(-.15,-.15,w,.23);ctx.restore();
      }
      ctx.restore();return;
    }
    const stone=ctx.createLinearGradient(-1,0,1,0);
    stone.addColorStop(0,flash?"#ffe8c1":"#c3c6b2");stone.addColorStop(.65,"#8b9a98");stone.addColorStop(1,"#465a62");
    ctx.fillStyle=stone;ctx.fillRect(-1.02,-.48,2.04,1.36);
    ctx.fillStyle="#25343c6e";
    for(let i=0;i<4;i++){const y=-.43+i*.3;ctx.fillRect(-1.02,y,2.04,.048);for(let x=-.91+(i%2)*.3;x<1;x+=.56)ctx.fillRect(x,y,.04,.26);}
    ctx.fillStyle="#1c2935";ctx.fillRect(-.24,.02,.48,.88);
    ctx.fillStyle="#eec688";ctx.fillRect(-.105,.14,.21,.18);
    ctx.fillStyle="#424757";ctx.fillRect(-1.26,-.78,2.52,.45);
    ctx.fillStyle=flash ? "#ffeece" : color;ctx.fillRect(-1.23,-1.03,2.46,.48);
    for(let i=-1.23;i<1;i+=.82){ctx.fillRect(i,-1.39,.49,.49);ctx.fillStyle="#e3d4bc75";ctx.fillRect(i,-1.39,.49,.065);ctx.fillStyle=flash?"#ffeece":color;}
    ctx.fillStyle="#f8e6b52d";ctx.fillRect(-1.22,-1.02,2.42,.07);
    ctx.fillStyle="#f3e4bf";ctx.font="bold .65px system-ui";ctx.textAlign="center";ctx.fillText(String(tower.level || ""),0,-.45);
    ctx.restore();
  }
  towerHealth(ctx,tower) {
    const {x,y,king} = this.towerPosition(tower);
    const at = y + (king && !tower.side ? 1.73 : king ? -1.63 : -2.08);
    ctx.fillStyle="#172b2ce8";ctx.fillRect(x-1.25,at-.65,2.5,.79);
    this.hp(ctx,x,at+.14,2.5,tower.hp/tower.max,tower.side);
    ctx.font="bold .72px system-ui";ctx.textAlign="center";ctx.fillStyle="#fff0d8";
    ctx.fillText(String(tower.hp),x,at);
    return {x,y:at-.13,width:2.65,height:1.1};
  }
  draw(mix) {
    const ctx = this.ctx, frame = this.frames[this.index];
    ctx.setTransform(this.board.width/18,0,0,this.board.height/32,0,0);
    this.unitsOnScreen = [];
    this.field(ctx);
    const before = this.frames[this.index-1];
    if (!frame) {
      for (const side of [0,1]) for (const lane of ["left","right","king"]) this.tower(ctx,{side,lane},false);
      this.inspect();
      return;
    }
    if (this.lastHud !== frame) {this.lastHud = frame;this.hud(frame);}
    frame.towers.forEach((tower,i) => this.tower(ctx,tower,!!before && before.towers[i].hp > tower.hp && mix < .4 && !this.reduced.matches));
    const next = this.frames[this.index+1];
    const targets = new Map(next?.units.map(unit => [unit.side+":"+unit.id,unit]) || []);
    const reserved = frame.towers.filter(tower => tower.hp > 0).map(tower => {
      const {x,y,king} = this.towerPosition(tower);
      return {x,y:y-.26,width:king?3.1:2.6,height:2.6};
    });
    for (let k=this.index;k>=0 && k>this.index-3;k--) for (const event of this.frames[k].events) {
      if (!Number.isFinite(event.x)||!Number.isFinite(event.y)) continue;
      const age = (this.index-k+mix)/3;
      ctx.strokeStyle = event.side ? "#ffae91" : "#9bdbff";
      ctx.fillStyle = event.side ? "#ef927e55" : "#9bdbff44";
      ctx.globalAlpha = this.reduced.matches ? .7 : Math.max(0,1-age);
      ctx.lineWidth=.1;ctx.beginPath();ctx.arc(event.x,32-event.y,event.spell?2.1:.85+age*1.05,0,Math.PI*2);
      if (event.spell) ctx.fill();
      ctx.stroke();ctx.globalAlpha=1;
    }
    for (const unit of frame.units) {
      const target = targets.get(unit.side+":"+unit.id);
      const x = unit.x+(target ? (target.x-unit.x)*mix : 0);
      const y = 32-unit.y-(target ? (target.y-unit.y)*mix : 0);
      const large = /(^|_)(giant|golem|pekka|balloon|hound|sparky)($|_)/.test(unit.name) && !unit.name.includes("mini");
      const radius = large ? .94 : unit.building ? .81 : .72;
      ctx.save();ctx.translate(x,y);
      ctx.fillStyle="#14231fbb";ctx.beginPath();ctx.ellipse(.15,radius*.64,radius*.95,radius*.56,0,0,7);ctx.fill();
      if (unit.air) ctx.translate(0,-.23);
      ctx.beginPath();ctx.arc(0,0,radius,0,Math.PI*2);
      ctx.fillStyle=unit.side?"#6e3233":"#283f65";ctx.fill();
      const img = this.art(unit.name);
      if (img) {
        ctx.save();ctx.clip();
        const size = Math.min(img.naturalWidth,img.naturalHeight)*.74;
        ctx.drawImage(img,(img.naturalWidth-size)/2,Math.max(0,(img.naturalHeight-size)*.35),size,size,-radius,-radius,2*radius,2*radius);
        ctx.restore();
      } else {
        ctx.save();ctx.clip();
        const stone=ctx.createLinearGradient(-radius,-radius,radius,radius);
        stone.addColorStop(0,"#7d8890");stone.addColorStop(1,"#35495c");
        ctx.fillStyle=stone;ctx.fillRect(-radius,-radius,2*radius,2*radius);
        ctx.strokeStyle="#c5cbb85b";ctx.lineWidth=.038;
        for(let i=-radius*2;i<radius*2;i+=.22){ctx.beginPath();ctx.moveTo(-radius,i);ctx.lineTo(radius,i+1);ctx.stroke();}
        ctx.fillStyle="#fff0d1";ctx.textAlign="center";ctx.textBaseline="middle";ctx.font="bold .39px system-ui";
        ctx.fillText(this.view.initials(unit.name),0,.035,radius*1.75);
        ctx.restore();
        ctx.beginPath();ctx.arc(0,0,radius,0,Math.PI*2);
      }
      ctx.strokeStyle="#152534";ctx.lineWidth=.24;ctx.stroke();
      ctx.strokeStyle=unit.side?"#ffa089":"#9bd8ff";ctx.lineWidth=.13;ctx.stroke();
      if (this.layers.health && Number.isFinite(unit.hp)) this.hp(ctx,0,-radius-.29,1.34,unit.hp,unit.side);
      this.unitsOnScreen.push({...unit,x,y:y-(unit.air ? .23 : 0),radius,key:unit.side+":"+unit.id});
      ctx.restore();
    }
    if (this.layers.health) for(const t of frame.towers) {
      if (t.hp > 0 && t.max > 0) reserved.push(this.towerHealth(ctx,t));
    }
    if (this.layers.names) this.paintLabels(ctx,reserved);
    this.inspect();
  }
  paintLabels(ctx, placed) {
    ctx.font="bold .69px 'Microsoft JhengHei UI',sans-serif";
    ctx.textAlign="center";
    for (const unit of this.unitsOnScreen) {
      const {x,y,radius} = unit, name = this.view.label(unit.name);
      const width = Math.min(5.55, ctx.measureText(name).width) + .22;
      const options = [
        [x,y+radius+.86],[x,y-radius-.43],[x+radius+width*.56,y+.25],[x-radius-width*.56,y+.25],
      ];
      const bounded = options.map(([ax,ay]) => [
        Math.max(width/2+.49,Math.min(17.51-width/2,ax)), Math.max(1.08,Math.min(31.44,ay)),
      ]);
      const spot = bounded.find(([ax,ay]) => !placed.some(p => Math.abs(ax-p.x)<(width+p.width)/2 && Math.abs(ay-.25-p.y)<(p.height+.72)/2)
        && !this.unitsOnScreen.some(p => Math.abs(ax-p.x)<width/2+p.radius*.8 && Math.abs(ay-.32-p.y)<p.radius+.26));
      if (!spot) continue;
      const [cx,cy] = spot;
      placed.push({x:cx,y:cy-.25,width,height:.78});
      ctx.fillStyle="#192b2bd9";ctx.fillRect(cx-width/2,cy-.62,width,.77);
      ctx.fillStyle="#fff2d7";ctx.fillText(name,cx,cy,5.55);
    }
  }
}
