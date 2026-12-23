"use strict";

const $ = (id) => document.getElementById(id);
const svgNS = "http://www.w3.org/2000/svg";
const pages = ["lobby", "training", "deck", "reports"];
const stages = ["collect", "distill", "fit-value", "eval-best", "eval-base"];
const settingsDialog = $("dialog");
let state = null, page = "", deck = [], editing = false, cardMap = new Map();
let noticeTimer, dialogCallback, dialogFocus, pending = false, stateBusy = false, logBusy = false;
let matches = null, matchBusy = false, currentJob, logOffset = 0, logText = "", logPreference = null;
let deckSignature = "", lastCharts = "", lastHand = "", accessError = "";
const reported = new Set();

function element(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}
function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text != null) node.textContent = text;
  return node;
}
function icon(name) {
  const node = svg("svg", {"aria-hidden":"true"});
  node.append(svg("use", {href:"#i-" + name}));
  return node;
}
function label(card) {
  return cardMap.get(card)?.zh || cardMap.get(card)?.name || (typeof card === "string" ? card.replaceAll("_", " ") : "未知卡牌");
}
function cardInitials(card) {
  const info = cardMap.get(card);
  if (info?.zh) return ({mini_pekka:"迷你皮卡",little_prince:"小王子",berserker:"狂戰士"})[card] || info.zh.slice(0,3);
  return label(card).split(/[ _-]+/).map(word => word[0]).join("").slice(0,3).toUpperCase();
}
function picture(card, fallback = true) {
  if (!card) return null;
  if (!cardMap.get(card)?.image) {
    if (!fallback) return null;
    const stone = element("span","card-placeholder");
    stone.setAttribute("role","img");
    stone.setAttribute("aria-label",label(card));
    stone.title = label(card);
    stone.append(element("b",null,cardInitials(card)));
    return stone;
  }
  const image = element("img");
  image.src = `/cards/${encodeURIComponent(card)}.png`;
  image.alt = label(card);
  image.decoding = "async";
  return image;
}
function countText(seconds) {
  if (!Number.isFinite(seconds)) return "—:—";
  const n = Math.max(0, Math.floor(seconds));
  return `${String(Math.floor(n / 60)).padStart(2, "0")}:${String(n % 60).padStart(2, "0")}`;
}
function duration(seconds) {
  if (!Number.isFinite(seconds)) return "";
  if (seconds >= 3600) return `${Math.floor(seconds / 3600)} 小時 ${Math.floor(seconds / 60) % 60} 分`;
  if (seconds >= 60) return `${Math.floor(seconds / 60)} 分 ${Math.floor(seconds) % 60} 秒`;
  return `${Math.floor(seconds)} 秒`;
}
function notify(message, error = false) {
  $("notice").className = "notice" + (error ? " error" : "");
  $("notice").textContent = message;
  $("notice").hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => $("notice").hidden = true, error ? 8500 : 3600);
}
async function api(path, data) {
  let response;
  try {
    response = await fetch(`/api/${path}`, data === undefined ? {} : {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data),
    });
  } catch {
    throw new Error("和啟動器的連線中斷。請確認啟動視窗仍開著，再重新整理。");
  }
  const value = await response.json();
  if (!response.ok) {
    const error = new Error(value.error || "這個動作沒有完成，請稍後再試。");
    error.code = value.code;
    throw error;
  }
  return value;
}
const replay = new ArenaReplay({api, label, picture, initials:cardInitials, card: (name) => cardMap.get(name), notify, countText,
  canWrite: () => !!state && !state.read_only,
  job: () => state?.jobs?.spectate,
  refresh: () => refreshState()});

function navigate() {
  const requested = location.hash.slice(1);
  const next = pages.includes(requested) ? requested : "lobby";
  if (next === page) return;
  page = next;
  for (const name of pages) $(name).hidden = page !== name;
  document.querySelectorAll(".nav a").forEach(a => a.dataset.page === page
    ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  replay.active(page === "training" && !document.hidden);
  if (page === "deck") renderDeck();
  if (page === "reports") refreshReports();
  if (page !== "lobby") $("notice").hidden = true;
}
window.addEventListener("hashchange", navigate);

function meter(target, progress) {
  const fraction = progress?.total > 0 ? progress.done / progress.total : 0;
  if (!target.children.length) {
    target.setAttribute("role","meter");
    target.setAttribute("aria-label","本階段訓練進度");
    target.append(...Array.from({length:10}, () => {
      const cell = element("i");
      cell.append(element("b"));
      return cell;
    }));
  }
  target.setAttribute("aria-valuetext", progress?.total ? `${progress.done} / ${progress.total} 個局面` : "尚無實測進度");
  [...target.children].forEach((cell, i) => {
    cell.firstChild.style.transform = `scaleX(${Math.min(1, Math.max(0, fraction * 10 - i))})`;
  });
}
function drawHand() {
  const selected = state.config.deck || [];
  const sig = JSON.stringify(selected);
  if (sig === lastHand) return;
  lastHand = sig;
  $("hand-title").textContent = selected.length ? "已編入出戰牌組" : "自動辨識手牌";
  $("hand").replaceChildren(...Array.from({length:8}, (_, i) => {
    const id = selected[i];
    const card = element("a","fan-card");
    card.href = "#deck";
    card.setAttribute("aria-label", id ? `第 ${i + 1} 張：${label(id)}` : `第 ${i + 1} 張牌背，手牌自動辨識`);
    const image = picture(id);
    if (image) card.append(image);
    else {
      const back = element("div","card-back");
      const crest = element("img");
      crest.src = "/crest.svg";
      crest.alt = id ? label(id) : "";
      back.append(crest);
      card.append(back);
    }
    if (id && cardMap.has(id)) card.append(element("span","cost-gem",cardMap.get(id).cost));
    return card;
  }));
}
function activeJobs() {
  const running = (name) => state?.jobs?.[name]?.exit == null ? state?.jobs?.[name] : null;
  return [running("live"), running("dry-run"), running("real-train")].filter(Boolean);
}
function controls() {
  const writable = !!state && !state.read_only && !pending;
  const jobs = activeJobs();
  const real = jobs.some(job => job.kind === "real-train");
  const sim = state?.training?.running;
  for (const key of ["play","watch"]) $(key).disabled = !writable || !!jobs.length || !!state?.config_error;
  for (const key of ["train","lobby-train"]) {
    $(key).disabled = !writable || sim || real;
    $(key).textContent = sim ? "模擬訓練進行中" : "開始訓練";
    if (key === "lobby-train") $(key).prepend(icon("flask"));
  }
  for (const key of ["real","lobby-real"]) $(key).disabled = !writable || !!jobs.length || sim || !!state?.config_error;
  $("auto-deck").disabled = !writable || !!state?.config_error;
  $("save-deck").disabled = !writable || deck.length !== 8 || !editing || !!state?.config_error;
  $("settings").disabled = !state;
  $("confirm").disabled = !writable;
  replay.permissions();
}
function renderState() {
  const tr = state.training;
  $("access").lastElementChild.textContent = state.read_only ? "唯讀預覽" : "本機連線";
  const env = state.environment;
  $("environment").textContent = `MuMu ${env.mumu == null ? "未查詢" : env.mumu ? "執行中" : "未偵測到"} · 偵測權重 ${env.detector.exists ? "就緒" : "未找到"} · 決策 ${env.policy.exists ? env.policy.path.split(/[\\/]/).pop() : "未找到權重"}`;
  $("environment").title = `偵測：${env.detector.path}\n決策：${env.policy.path}`;
  const g = state.gpu;
  $("gpu").textContent = g ? `GPU ${g.load}% · ${(g.used / 1024).toFixed(1)}/${(g.total / 1024).toFixed(1)} GB · ${g.temperature}°C` : "顯示卡 —";
  const current = tr.iteration == null ? "尚無訓練輪次" : `第 ${tr.iteration} 輪`;
  const best = tr.best_round == null ? "尚未採用" : `採用第 ${tr.best_round} 輪`;
  $("train-round").textContent = current;
  $("hero-signal").hidden = tr.iteration == null;
  $("hero-training").textContent = tr.stage_name || "尚無訓練階段";
  $("hero-round").textContent = `${current} · ${best}`;
  const p = tr.progress;
  const actual = p?.total ? `${p.done.toLocaleString("zh-TW")} / ${p.total.toLocaleString("zh-TW")} 個局面` : "尚無實測進度";
  $("hero-progress").textContent = p?.total ? actual : tr.running ? "等待回合輸出" : "上次訓練紀錄";
  const timing = [Number.isFinite(p?.elapsed) && p.elapsed > 0 ? `已花 ${duration(p.elapsed)}` : "",
    Number.isFinite(p?.eta) ? `約剩 ${duration(p.eta)}` : ""].filter(Boolean).join(" · ");
  $("train-progress").replaceChildren(element("strong",null,actual));
  if (timing) $("train-progress").append(element("span",null,timing));
  $("train-origin").textContent = `${best} · ${tr.running ? (tr.owned ? "由此啟動器啟動" : "由其他視窗啟動") : "未偵測到訓練程序"}`;
  meter($("train-meter"), p);
  meter($("hero-meter"), p);
  const pos = stages.indexOf(tr.stage);
  [...$("route-list").children].forEach((li, i) => {
    li.className = i === pos ? "current" : i < pos ? "past" : "";
    if (i === pos) li.setAttribute("aria-current","step");
    else li.removeAttribute("aria-current");
  });
  $("train-stop").hidden = !tr.owned || !tr.job;
  $("train-stop").disabled = state.read_only || tr.job?.stopping;
  $("train-stop").textContent = tr.job?.stopping ? "正在停止…" : "停止訓練";
  if (!editing) deck = [...(state.config.deck || [])];
  drawHand();
  controls();
  if (page === "deck") renderDeck();
  if (JSON.stringify(tr.evals) !== lastCharts) renderCharts(tr.evals);
  renderWork();
  for (const job of Object.values(state.jobs)) {
    if (job.exit && !job.stopping && !reported.has(job.id)) {
      reported.add(job.id);
      notify(`工作提早結束（代碼 ${job.exit}）。請查看工作輸出以確認原因。`, true);
    }
  }
  if (state.config_error && state.config_error !== accessError) {
    accessError = state.config_error;
    notify("無法讀取設定。請修正 configs/play.json 後重新整理。", true);
  }
}
async function refreshState() {
  if (stateBusy || document.hidden) return;
  stateBusy = true;
  try {
    const next = await api("state");
    if (!state) fillFilters(next.cards);
    state = next;
    cardMap = new Map(state.cards.map(card => [card.id, card]));
    renderState();
    if (page === "lobby") refreshLog();
  } catch (error) {
    if (!state) {
      $("access").lastElementChild.textContent = "連線失敗";
      $("hand-title").textContent = "無法載入手牌";
      $("environment").textContent = "請用啟動器重新開啟視窗。";
    }
    if (error.message !== accessError) notify(error.message, true);
    accessError = error.message;
  } finally { stateBusy = false; }
}
function renderWork() {
  const job = activeJobs()[0] || (logPreference && Object.values(state.jobs).find(item => item.id === logPreference && item.exit)) || null;
  $("hero-copy").hidden = !!job;
  $("live-view").hidden = !job;
  $("hero-signal").hidden = !!job || state.training.iteration == null;
  if (!job) { currentJob = null; return; }
  if (currentJob?.id !== job.id) {
    logOffset = 0;
    logText = "";
    $("live-log").textContent = "正在等待工作輸出…";
  }
  currentJob = job;
  $("live-tag").textContent = job.kind === "real-train" ? "實驗功能 · 尚未實機驗證" : "競技場工作";
  $("live-view").classList.toggle("job-ended",job.exit != null);
  $("live-title").textContent = job.kind === "real-train" ? "真實環境訓練" : job.kind === "dry-run" ? "觀戰中 · 不送觸控" : "對戰進行中";
  if (job.exit != null) $("live-title").textContent = `工作提早結束（代碼 ${job.exit}）`;
  $("live-clock").textContent = job.exit == null ? countText(Date.now() / 1000 - job.started) : "已結束";
  $("live-stop").textContent = job.exit != null ? "返回大廳" : job.stopping ? "正在停止…" : "停止";
  if (job.exit == null) $("live-stop").prepend(icon("stop"));
  $("live-stop").disabled = job.exit == null && (job.stopping || state.read_only || pending);
  $("live-count").textContent = job.kind === "real-train" ? "實驗功能 · 候選模型需驗收才會採用" : "";
}
async function refreshLog() {
  if (!currentJob || logBusy || document.hidden || page !== "lobby") return;
  logBusy = true;
  const requested = currentJob;
  try {
    const data = await api(`log?job=${encodeURIComponent(requested.id)}&offset=${logOffset}`);
    if (currentJob?.id !== requested.id) return;
    logOffset = data.offset;
    if (data.text) {
      const log = $("live-log");
      const follow = log.scrollHeight - log.scrollTop - log.clientHeight < 30;
      logText = (logText + data.text).slice(-45000);
      log.textContent = logText;
      if (follow) log.scrollTop = log.scrollHeight;
    }
    if (requested.kind === "real-train") renderRealCounts();
  } catch (error) { notify(error.message, true); }
  finally { logBusy = false; }
}
function renderRealCounts() {
  const completed = [...logText.matchAll(/已完成 (\d+) 場/g)].at(-1)?.[1];
  const updates = [...logText.matchAll(/累計更新 (\d+) 次/g)].at(-1)?.[1];
  $("live-count").textContent = [completed && `已完成 ${completed} 場`, updates && `已更新 ${updates} 次`,
    "候選模型需驗收才會採用"].filter(Boolean).join(" · ");
}
function renderCharts(all) {
  lastCharts = JSON.stringify(all);
  const data = all.filter(item => Number.isFinite(item.win_rate) && !item.error);
  const recent = data.filter(item => item.kind === "目前最佳").at(-1);
  const pct = val => `${(100 * val).toFixed(1)}%`;
  $("eval-insight").textContent = recent
    ? `第 ${recent.file.match(/\d+/)?.[0]} 輪對上一版勝率 ${pct(recent.win_rate)}；${recent.accepted === true ? "達到 52% 門檻，已採用" : recent.accepted === false ? "未達 52% 門檻，保留上一版" : "未記錄採用結果"}。`
    : "評估完成後，這裡會顯示實際勝率與區間。";
  const rounds = [...new Set(data.map(item => Number(item.file.match(/\d+/)?.[0])))].sort((a,b)=>a-b);
  const validCI = (item) => item.ci95?.length === 2 && item.ci95.every(Number.isFinite);
  const values = data.flatMap(item => [item.win_rate, ...(validCI(item) ? item.ci95 : [])]);
  const low = Math.max(0, Math.floor(Math.min(.300001, ...values) * 10) / 10);
  const high = Math.min(1, Math.ceil(Math.max(.699999, ...values) * 10) / 10);
  const y = v => 147 - (v - low) / (high - low) * 126;
  const x = r => rounds.length < 2 ? 160 : 76 + 182 * rounds.indexOf(r) / (rounds.length - 1);
  const plot = element("div","chart");
  const head = element("div","chart-key");
  for (const [type,name] of [["best","對目前最佳"],["base","對起始模型"],["threshold","52% 採用門檻"]]) {
    const key = element("span",type);
    key.append(element("i"),name);
    head.append(key);
  }
  const chart = svg("svg",{viewBox:"0 0 322 171",role:"img","aria-label":data.length
    ? data.map(item => `${item.kind} 第 ${item.file.match(/\d+/)?.[0]} 輪 ${pct(item.win_rate)}${validCI(item) ? "，95% 區間 " + item.ci95.map(pct).join(" 至 ") : ""}`).join("；")
    : "尚無驗收紀錄"});
  for (const value of [low, .5, .52, high]) {
    chart.append(svg("line",{x1:35,x2:312,y1:y(value),y2:y(value),class:value === .52 ? "threshold" : value === .5 ? "baseline" : "axis"}));
    if (value !== .52) chart.append(svg("text",{x:4,y:y(value)+3},`${Math.round(value*100)}%`));
  }
  if (!rounds.length) chart.append(svg("text",{x:164,y:63,"text-anchor":"middle"},"尚無驗收紀錄"));
  rounds.forEach((round,i) => {
    if (rounds.length < 8 || i === 0 || i === rounds.length-1 || i % Math.ceil(rounds.length/6) === 0) {
      chart.append(svg("text",{x:x(round),y:165,"text-anchor":"middle"},`第 ${round} 輪`));
    }
  });
  for (const [kind, tone, shift] of [["目前最佳","best",-9],["起始模型","base",9]]) {
    const points = data.filter(item => item.kind === kind).map(item => ({
      item, x:x(Number(item.file.match(/\d+/)?.[0])) + shift, py:y(item.win_rate)
    }));
    if (points.length > 1) chart.append(svg("polyline",{points:points.map(p => `${p.x},${p.py}`).join(" "),class:`series ${tone}`}));
    for (const {item,x,py} of points) {
      if (validCI(item)) {
        const [lower,upper] = item.ci95.map(y);
        chart.append(svg("line",{x1:x,x2:x,y1:lower,y2:upper,class:`ci ${tone}`}));
        for (const cy of [lower,upper]) chart.append(svg("line",{x1:x-4.5,x2:x+4.5,y1:cy,y2:cy,class:`ci ${tone}`}));
      }
      const cls = `plot-point ${tone}${item.accepted === false ? " rejected" : ""}`;
      const point = item.accepted === true
        ? svg("polygon",{points:`${x},${py-5.5} ${x+5.5},${py} ${x},${py+5.5} ${x-5.5},${py}`,class:cls})
        : svg("circle",{cx:x,cy:py,r:4.3,class:cls});
      point.append(svg("title",{},`${pct(item.win_rate)} · ${item.games} 局${validCI(item) ? " · 95% 區間 " + item.ci95.map(pct).join("–") : ""}`));
      chart.append(point);
      chart.append(svg("text",{x:x + Math.sign(shift)*8,y:py + (tone === "best" ? -3 : 11),"text-anchor":shift < 0 ? "end" : "start",class:"value"},pct(item.win_rate)));
    }
  }
  plot.append(head,element("div","chart-note","◆ 已採用　○ 未採用　┊ 50% 基準"),chart);
  $("charts").replaceChildren(plot);
}

function fillFilters(cards) {
  const costs = [...new Set(cards.map(card => card.cost))].sort((a,b)=>a-b);
  $("cost-filter").append(...costs.map(cost => {
    const option = element("option", null, `${cost} 聖水`);
    option.value = cost;
    return option;
  }));
}
function toggleCard(id, source) {
  if (state?.read_only) return;
  if (deck.includes(id)) deck = deck.filter(card => card !== id);
  else if (deck.length < 8) deck.push(id);
  else {notify("已選滿 8 張牌。先從上方移除一張。");return;}
  editing = true;
  renderDeck();
  const node = source === "grid" ? [...$("card-grid").children].find(card => card.dataset.id === id)
    : [...$("deck-slots").children].find(card => !card.disabled);
  node?.focus({preventScroll:true});
}
function renderDeck() {
  if (!state) return;
  const q = $("search").value.trim().toLowerCase().replaceAll("_"," ");
  const cost = $("cost-filter").value, type = $("type-filter").value;
  const sig = JSON.stringify([deck,q,cost,type,state.read_only]);
  controls();
  if (sig === deckSignature) return;
  deckSignature = sig;
  const deckCount = $("deck-count");
  deckCount.replaceChildren(String(deck.length),element("span",null," / 8"));
  $("deck-average").textContent = `平均聖水 ${deck.length ? (deck.reduce((total,id) => total + (cardMap.get(id)?.cost || 0),0)/deck.length).toFixed(1) : "—"}`;
  $("deck-slots").replaceChildren(...Array.from({length:8}, (_,i) => {
    const id = deck[i];
    const slot = element("button","deck-slot"+(id ? "" : " empty"));
    slot.disabled = state.read_only || !id;
    slot.type = "button";
    slot.setAttribute("aria-label", id ? `移除第 ${i+1} 張：${label(id)}` : `第 ${i+1} 槽：未選牌`);
    slot.append(picture(id) || icon("deck"),element("span",null,id ? label(id) : `槽位 ${String(i+1).padStart(2,"0")}`));
    if (id) slot.onclick = () => toggleCard(id,"slot");
    return slot;
  }));
  const cards = state.cards.filter(card => (!q || `${card.name} ${card.zh || ""}`.toLowerCase().includes(q))
    && (!cost || Number(cost) === card.cost) && (!type || type === card.type));
  $("card-count").textContent = `${cards.length} 張`;
  $("card-empty").hidden = !!cards.length;
  $("card-grid").replaceChildren(...cards.map(card => {
    const tile = element("button","collection-card");
    tile.type = "button";
    tile.dataset.id = card.id;
    tile.disabled = state.read_only;
    tile.title = card.zh ? `${card.zh} · ${card.name}` : card.name;
    tile.setAttribute("aria-label",`${label(card.id)}，${card.cost} 聖水`);
    tile.setAttribute("aria-pressed",String(deck.includes(card.id)));
    const image = picture(card.id);
    if (image instanceof HTMLImageElement) image.loading = "lazy";
    tile.append(image || element("span","missing","暫無卡圖"), element("span","cost-gem",card.cost), element("span",null,label(card.id)));
    tile.onclick = () => toggleCard(card.id,"grid");
    return tile;
  }));
}
for (const filter of ["search","cost-filter","type-filter"]) $(filter).addEventListener("input", renderDeck);

function resultFor(outcome) {
  if (["victory","win"].includes(outcome)) return ["win","勝利"];
  if (["defeat","loss"].includes(outcome)) return ["loss","落敗"];
  if (outcome === "draw") return ["draw","平手"];
  if (outcome === "interrupted") return ["unknown","中斷"];
  return ["unknown","未判定勝負"];
}
function runDate(run) {
  const bits = /^(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)/.exec(run || "");
  return bits ? `${bits[1]}/${bits[2]}/${bits[3]}　${bits[4]}:${bits[5]}` : run || "無時間紀錄";
}
async function refreshReports() {
  if (matchBusy || document.hidden) return;
  matchBusy = true;
  try {
    const data = (await api("matches")).matches;
    if (JSON.stringify(matches) === JSON.stringify(data)) return;
    matches = data;
    $("match-count").textContent = `${matches.length} 局`;
    if (!matches.length) {
      $("match-list").replaceChildren(element("p","empty-state","還沒有已結束的對局。完成一場對戰後，戰報會出現在這裡。"));
      return;
    }
    const buttons = matches.map((match,i) => {
      const [tone,name] = resultFor(match.outcome);
      const button = element("button",`match ${tone}`);
      button.setAttribute("aria-pressed",String(i === 0));
      const stat = element("div");
      stat.append(element("b",null,`${name} · 第 ${match.matches} 局`),element("small",null,runDate(match.run)));
      const chevron = element("span","chevron");
      chevron.append(icon("chev"));
      button.append(element("i"),stat,chevron);
      button.onclick = () => {
        [...$("match-list").children].forEach(item => item.setAttribute("aria-pressed",String(item === button)));
        showMatch(match);
      };
      return button;
    });
    $("match-list").replaceChildren(...buttons);
    showMatch(matches[0]);
  } catch (error) { $("match-list").replaceChildren(element("p","empty-state",error.message)); }
  finally { matchBusy = false; }
}
function showMatch(match) {
  const [tone,name] = resultFor(match.outcome);
  const banner = element("header",`match-banner ${tone}`);
  const crest = element("span","winner-icon");
  crest.append(icon(tone === "win" ? "crown" : "shield"));
  const copy = element("div");
  copy.append(element("h2",null,name),element("p",null,`${runDate(match.run)} · 出牌 ${match.plays ?? "—"} 次`));
  banner.append(crest,copy);
  const head = element("div","module-head");
  head.append(element("h2",null,"出牌時間軸"),element("span",null,"對局經過時間 / 出牌前持有聖水"));
  const items = match.timeline || [];
  const timeline = element("ol","timeline");
  for (const event of items) {
    const row = element("li");
    row.append(element("time",null,Number.isFinite(event.t) ? `${event.t.toFixed(1)} 秒` : "—"),
      picture(event.card) || element("span",null,"—"),
      element("span",null,label(event.card)),element("small",null,`聖水 ${event.elixir ?? "—"}`));
    timeline.append(row);
  }
  $("match-detail").replaceChildren(banner,head,items.length ? timeline : element("p","empty-state","這一局沒有可讀的出牌事件。"));
}

function paragraph(text, warning = false) { return element("p",warning ? "warning" : "",text); }
function dialog(title, body, button, run) {
  if (!settingsDialog.open) dialogFocus = document.activeElement;
  $("dialog-title").textContent = title;
  $("dialog-body").replaceChildren(...body);
  $("dialog-error").hidden = true;
  $("confirm").textContent = button;
  $("confirm").hidden = !run;
  $("cancel").textContent = run ? "取消" : "關閉";
  dialogCallback = run;
  if (!settingsDialog.open) settingsDialog.showModal();
  $("cancel").focus();
}
$("cancel").onclick = () => settingsDialog.close();
settingsDialog.addEventListener("close", () => dialogFocus?.focus());
$("dialog-form").onsubmit = async event => {
  event.preventDefault();
  if (!dialogCallback || pending) return;
  pending = true;
  controls();
  try {
    const close = await dialogCallback();
    if (close !== false) settingsDialog.close();
  } catch (error) {
    $("dialog-error").textContent = error.message;
    $("dialog-error").hidden = false;
  } finally { pending = false; controls(); }
};
async function change(action, body, message) {
  const result = await api(action,body);
  if (result.job && ["live","dry-run","real-train"].includes(result.job.kind)) {
    logPreference = result.job.id;
    location.hash = "lobby";
  }
  await refreshState();
  if (message) notify(message);
  return result;
}
function playDialog(training) {
  dialog("準備開戰",[
    paragraph("請先在遊戲內進入訓練營或好友對戰。"),
    paragraph("確認後，程式會真的送出觸控。"),
    ...(training ? [paragraph("會和訓練搶顯示卡，兩邊都會變慢。",true)] : [])
  ],"確認開戰",async () => {
    try {await change("play",{mode:"live",confirm_training:training},"已啟動對戰。");}
    catch (error) {
      if (error.code !== "confirm_training") throw error;
      playDialog(true);
      return false;
    }
  });
}
$("play").onclick = () => playDialog(!!state?.training?.running);
$("watch").onclick = async () => {
  pending = true; controls();
  try { await change("play",{mode:"dry-run"},"已啟動觀戰，不會送出觸控。"); }
  catch (error) { notify(error.message,true); }
  finally { pending = false; controls(); }
};
function trainDialog() {
  const field = element("input");
  Object.assign(field,{type:"number",min:"0.01",max:"168",step:"any",value:"8",required:true});
  const lab = element("label",null,"訓練時數");
  lab.append(field);
  dialog("開始模擬訓練",[paragraph("從目前進度接續模擬訓練。關閉啟動器不會中斷這項工作。"),lab],
    "開始訓練",async () => {await change("train",{hours:field.valueAsNumber},"已啟動模擬訓練。"); location.hash = "training";});
}
$("train").onclick = $("lobby-train").onclick = trainDialog;
function realDialog() {
  dialog("開始真實環境訓練",[
    paragraph("實驗功能，尚未實機驗證。",true),
    paragraph("請自行在 MuMu 進入訓練營，程式不會按大廳按鈕。"),
    paragraph("對戰中會真的送出觸控，每 5 場更新一次。"),
    paragraph("產出的是候選模型，要驗收後才會採用。"),
  ], "開始真實環境訓練", () => change("real-train",{},"已啟動，請自行進入訓練營。"));
}
$("real").onclick = $("lobby-real").onclick = realDialog;
async function stopJob(id) {
  try {await change("stop",{job:id},"已通知工作停止，正在等待收尾。");}
  catch (error) {notify(error.message,true);}
}
$("train-stop").onclick = () => state?.training?.job && stopJob(state.training.job.id);
$("live-stop").onclick = () => {
  if (currentJob?.exit != null) {logPreference = null;renderWork();}
  else if (currentJob) stopJob(currentJob.id);
};
async function saveDeck(value) {
  pending = true;controls();
  try {
    const updated = await api("deck",{deck:value});
    state.config = updated.config;
    editing = false;
    deck = [...(state.config.deck || [])];
    drawHand();
    renderDeck();
    notify(value ? "已儲存出戰牌組。" : "已改回自動辨識手牌。");
  } catch (error) {notify(error.message,true);}
  finally {pending = false;controls();}
}
$("save-deck").onclick = () => saveDeck(deck);
$("auto-deck").onclick = () => saveDeck(null);
$("settings").onclick = () => {
  if (!state) return;
  const input = element("input");
  Object.assign(input,{type:"number",min:"0",step:"any",required:true,value:state.config.temperature,disabled:state.read_only});
  const temperature = element("label",null,"決策溫度");
  temperature.append(input);
  const select = element("select");
  const original = element("option",null,"預設 Everlight"); original.value = "";
  const best = element("option",null,"目前採用的模型"); best.value = "best";
  select.append(original,best);
  if (state.config.policy_weights && state.config.policy_weights !== "best") {
    const custom = element("option",null,"既有自訂權重"); custom.value = "custom"; select.append(custom);
  }
  select.value = state.config.policy_weights === "best" ? "best" : state.config.policy_weights ? "custom" : "";
  select.disabled = state.read_only;
  const model = element("label",null,"決策模型");model.append(select);
  dialog("決策設定",[model,temperature,paragraph("實際權重：" + state.environment.policy.path)],
    "儲存設定",state.read_only ? null : async () => {
      if (select.value === "custom") throw new Error("請選擇預設模型或目前採用的模型。");
      await change("settings",{temperature:input.valueAsNumber,policy_weights:select.value || null},"已儲存決策設定。");
    });
};
document.addEventListener("visibilitychange", () => {
  document.body.classList.toggle("is-hidden",document.hidden);
  replay.active(page === "training" && !document.hidden);
  if (!document.hidden) {
    refreshState();
    if (page === "reports") refreshReports();
  }
});
// A browser profile may hand this window off to an already-running process.
// Session heartbeats remain active even while the heavier UI polling pauses.
let windowClient = crypto.randomUUID();
function heartbeat() {
  fetch(`/api/ping?client=${windowClient}`, {cache:"no-store",keepalive:true}).catch(() => {});
}
window.addEventListener("pageshow", event => {
  if (event.persisted) windowClient = crypto.randomUUID();
  heartbeat();
});
window.addEventListener("pagehide", () => {
  const body = JSON.stringify({client:windowClient});
  if (!navigator.sendBeacon("/api/ping", new Blob([body],{type:"application/json"}))) {
    fetch("/api/ping",{method:"POST",headers:{"Content-Type":"application/json"},body,keepalive:true}).catch(() => {});
  }
});
setInterval(heartbeat, 20000);
navigate();
refreshState();
setInterval(() => {if (!document.hidden) refreshState();}, 2500);
setInterval(() => {if (!document.hidden && page === "lobby") refreshLog();}, 750);
