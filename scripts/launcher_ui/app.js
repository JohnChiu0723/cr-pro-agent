"use strict";

const $ = (id) => document.getElementById(id);
const svgNS = "http://www.w3.org/2000/svg";
const pages = ["lobby", "training", "demo", "deck", "reports"];
const settingsDialog = $("dialog");
let state = null, page = "", deck = [], editing = false, cardMap = new Map();
let noticeTimer, dialogCallback, dialogFocus, pending = false, stateBusy = false, logBusy = false;
let matches = null, matchSignature = "", selected = null, matchBusy = false, currentJob, logOffset = 0, logText = "", logPreference = null;
let marking = false, rank = new Map(), checkAsked = false, checkSeen = null;
let deckSignature = "", lastHand = "", accessError = "";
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
function label(card) {
  return cardMap.get(card)?.zh || cardMap.get(card)?.name || (typeof card === "string" ? card.replaceAll("_", " ") : "未知卡牌");
}
function picture(card) {
  if (!card) return null;
  if (!cardMap.get(card)?.image) {
    const blank = element("span","no-art",label(card));
    blank.title = label(card);
    return blank;
  }
  const image = element("img");
  image.src = `/cards/${encodeURIComponent(card)}.png`;
  image.alt = label(card);
  image.decoding = "async";
  image.draggable = false;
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
const replay = new ArenaReplay({api, label, picture, notify, countText,
  card: (name) => cardMap.get(name),
  ready: () => cardMap.size,
  canWrite: () => !!state && !state.read_only,
  job: () => state?.jobs?.spectate,
  refresh: () => refreshState(),
  redraw: () => live.redraw()});
const live = new LiveGame({api, stage: () => state ? state.training.live?.stage : "wait", round: () => state?.training?.live?.iteration}, replay);
const training = new TrainingView({api, notify, ready: () => cardMap.size, picture, label});

function navigate() {
  const requested = location.hash.slice(1);
  const next = pages.includes(requested) ? requested : "lobby";
  if (next === page) return;
  page = next;
  for (const name of pages) {
    $(name).hidden = page !== name;
    $(name).classList.toggle("enter", page === name);
  }
  document.querySelectorAll(".nav a").forEach(a => a.dataset.page === page
    ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  replay.active(page, document.hidden);
  live.active(page, document.hidden);
  if (page === "deck") renderDeck();
  if (page === "reports" || page === "lobby") refreshReports();
  training.active(page, document.hidden);
  const link = document.querySelector(".nav a[aria-current]");
  $("nav-mark").style.transform = `translateX(${link.offsetLeft}px) scaleX(${link.offsetWidth / 100})`;
  if (page !== "lobby") $("notice").hidden = true;
}
window.addEventListener("hashchange", navigate);
document.addEventListener("keydown", event => {
  if (event.ctrlKey || event.altKey || event.metaKey || settingsDialog.open || event.target.closest?.("input,select")) return;
  const target = pages[Number(event.key) - 1];
  if (target) location.hash = target;
});

function drawHand() {
  const selected = state.config.deck || [];
  const sig = JSON.stringify([selected, state.cards_revision]);
  if (sig === lastHand) return;
  lastHand = sig;
  $("hand-title").textContent = selected.length ? "" : "未指定，對戰時自動辨識手牌。";
  $("hand").replaceChildren(...selected.map(id => {
    const card = element("a");
    card.href = "#deck";
    card.title = `${label(id)}　${cardMap.get(id)?.cost ?? "—"} 聖水`;
    card.append(picture(id));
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
    (key === "train" ? $(key) : $(key).firstElementChild).textContent = sim ? "訓練中" : "開始訓練";
  }
  for (const key of ["real","lobby-real"]) $(key).disabled = !writable || !!jobs.length || sim || !!state?.config_error;
  $("auto-deck").disabled = !writable || !!state?.config_error;
  $("save-deck").disabled = !writable || deck.length !== 8 || !editing || !!state?.config_error;
  $("settings").disabled = !state;
  $("mark-owned").disabled = !writable;
  $("check-cards").disabled = !writable || !!state?.card_check?.busy;
  $("confirm").disabled = !writable;
  replay.permissions();
}
function place(id, text, title) {
  const node = $(id);
  if (node.textContent !== text) node.textContent = text;
  if (title != null) node.title = title;
}
function renderState() {
  const tr = state.training, env = state.environment, g = state.gpu, ram = state.memory;
  place("access", state.read_only ? "唯讀" : "已連線");
  place("env-mumu", env.mumu == null ? "未查詢" : env.mumu ? "執行中" : "未開啟");
  place("env-detector", env.detector.exists ? "就緒" : "找不到權重", env.detector.path);
  const chosen = env.policy.path.match(/(account|lookahead_v1)\/round-(\d+)/);
  place("env-policy", !env.policy.exists ? "找不到權重" : chosen ? (chosen[1] === "account" ? `專練第 ${chosen[2]} 版` : `通用第 ${chosen[2]} 輪`) : state.config.policy_weights ? "自訂模型" : "預設模型", env.policy.path);
  place("env-gpu", g ? `${g.load}%　${g.temperature}°C` : "—");
  place("env-memory", g ? `${(g.used / 1024).toFixed(1)} / ${(g.total / 1024).toFixed(1)} GB` : "—");
  place("env-ram", ram ? `${(ram.used / 1024).toFixed(1)} / ${(ram.total / 1024).toFixed(1)} GB` : "—");
  $("env-ram").classList.toggle("red", !!ram && ram.used / ram.total > .9);
  training.update(state);
  live.home.busy = live.train.busy = replay.board.busy = state.training.running;
  $("train-stop").hidden = !tr.owned || !tr.job;
  $("train-stop").disabled = state.read_only || tr.job?.stopping;
  $("train-stop").textContent = tr.job?.stopping ? "正在停止" : "停止訓練";
  if (!editing) deck = [...(state.config.deck || [])];
  drawHand();
  controls();
  if (page === "deck") renderDeck();
  renderWork();
  for (const job of Object.values(state.jobs)) {
    if (job.exit && !job.stopping && !reported.has(job.id)) {
      reported.add(job.id);
      notify(`工作提早結束（代碼 ${job.exit}），原因請看輸出。`, true);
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
    const first = !state;
    if (first) fillFilters(next.cards);
    state = next;
    cardMap = new Map(state.cards.map(card => [card.id, card]));
    renderCheck();
    renderState();
    if (first) { matchSignature = ""; refreshReports(); }  // 卡名到齊後再畫紀錄
    if (page === "lobby") refreshLog();
  } catch (error) {
    if (!state) {
      $("access").textContent = "連線失敗";
      $("hand-title").textContent = "請用啟動器重新開啟視窗。";
    }
    if (error.message !== accessError) notify(error.message, true);
    accessError = error.message;
  } finally { stateBusy = false; }
}
function renderWork() {
  const job = activeJobs()[0] || (logPreference && Object.values(state.jobs).find(item => item.id === logPreference && item.exit && !item.stopping)) || null;
  $("live-view").hidden = !job;
  $("side-data").hidden = !!job;
  sceneMode();
  if (!job) { currentJob = null; return; }
  if (currentJob?.id !== job.id) {
    logOffset = 0;
    logText = "";
    $("live-log").textContent = "等待輸出";
  }
  currentJob = job;
  const names = {"real-train":"真實環境訓練","dry-run":"只看不點",live:"對戰中"};
  $("live-title").textContent = job.exit != null ? `提早結束（代碼 ${job.exit}）` : names[job.kind];
  $("live-clock").textContent = job.exit == null ? countText(Date.now() / 1000 - job.started) : "";
  $("live-stop").textContent = job.exit != null ? "關閉輸出" : job.stopping ? "正在停止" : "停止";
  $("live-stop").disabled = job.exit == null && (job.stopping || state.read_only || pending);
  if (job.kind !== "real-train") $("live-count").textContent = "";
  else if (!$("live-count").textContent) $("live-count").textContent = "候選模型要驗收通過才會採用";
}
// 場景視角跟著目前的工作走；游標停在按鈕上時先預覽那個模式。
let previewMode = null;
function sceneMode() {
  const running = {live:"play","dry-run":"watch","real-train":"real"}[activeJobs()[0]?.kind];
  live.home.setMode(previewMode || running || "idle");
}
for (const button of $("actions").children) {
  const show = () => { previewMode = button.dataset.view; sceneMode(); };
  const hide = () => { previewMode = null; sceneMode(); };
  button.addEventListener("mouseenter", show);
  button.addEventListener("mouseleave", hide);
  button.addEventListener("focus", () => button.matches(":focus-visible") && show());
  button.addEventListener("blur", hide);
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
    "候選模型要驗收通過才會採用"].filter(Boolean).join("，");
}
function fillFilters(cards) {
  const costs = [...new Set(cards.map(card => card.cost).filter(Number.isFinite))].sort((a,b)=>a-b);
  $("cost-filter").append(...costs.map(cost => {
    const option = element("option", null, `${cost} 聖水`);
    option.value = cost;
    return option;
  }));
}
// 新卡檢查：啟動器每小時查一次，這裡顯示結果並提示新找到的牌。
function renderCheck() {
  const check = state.card_check;
  const time = Number.isFinite(check.checked) ? new Date(check.checked * 1000).toLocaleString("zh-TW",
    {month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",hour12:false}) : "";
  $("card-check").textContent = check.busy ? "檢查中" : check.error || (time ? `${time} 檢查過` : "尚未檢查");
  $("card-check").title = $("card-check").textContent;
  if (check.busy) return;
  if (check.checked !== checkSeen) {
    const found = check.found.filter(id => cardMap.has(id)).map(label);
    if (found.length && (checkSeen !== null || localStorage.getItem("cards-seen") !== String(check.checked))) {
      notify(`發現新卡：${found.join("、")}`);
      localStorage.setItem("cards-seen", String(check.checked));
    } else if (checkAsked) notify("沒有新卡。");
    checkAsked = false;
  } else if (checkAsked && check.error) { notify(check.error, true); checkAsked = false; }
  checkSeen = check.checked;
}
$("check-cards").onclick = async () => {
  try { await api("check-cards",{}); checkAsked = true; $("card-check").textContent = "檢查中"; $("check-cards").disabled = true; setTimeout(refreshState,1500); }
  catch (error) { notify(error.message,true); }
};
$("mark-owned").onclick = () => {
  marking = !marking;
  $("mark-owned").setAttribute("aria-pressed",String(marking));
  $("mark-owned").textContent = marking ? "完成標記" : "標記已擁有";
  $("card-grid").classList.toggle("marking",marking);
  renderDeck();
};
async function markOwned(card) {
  try {
    await api("owned",{card:card.id,owned:!card.owned});
    await refreshState();
    [...$("card-grid").children].find(tile => tile.dataset.id === card.id)?.focus({preventScroll:true});
  } catch (error) { notify(error.message,true); }
}
function toggleCard(id, source) {
  if (state?.read_only) return;
  if (!deck.includes(id) && !cardMap.get(id)?.known) { notify("模型還不認識這張新卡，不能放進牌組。"); return; }
  const adding = !deck.includes(id);
  if (adding && deck.length >= 8) { notify("已選滿 8 張，先從上方移除一張。"); return; }
  const tile = [...$("card-grid").children].find(card => card.dataset.id === id);
  const from = (adding ? tile : $("deck-slots").children[deck.indexOf(id)])?.getBoundingClientRect();
  deck = adding ? [...deck, id] : deck.filter(card => card !== id);
  editing = true;
  renderDeck();
  if (adding) fly(id, from, $("deck-slots").children[deck.length - 1]);
  const node = source === "grid" ? [...$("card-grid").children].find(card => card.dataset.id === id)
    : [...$("deck-slots").children].find(card => !card.disabled);
  node?.focus({preventScroll:true});
}
// 選牌時，卡片從格子移到牌組的欄位。
function fly(id, from, slot) {
  if (!from || !slot || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const to = slot.getBoundingClientRect(), node = element("div","flyer");
  node.append(picture(id));
  Object.assign(node.style, {left:`${to.left}px`,top:`${to.top}px`,width:`${to.width}px`,height:`${to.height - 26}px`});
  document.body.append(node);
  node.animate([{transform:`translate(${from.left-to.left}px,${from.top-to.top}px) scale(${from.width/to.width})`},{transform:"none"}],
    {duration:240,easing:"cubic-bezier(.3,.7,.2,1)"}).onfinish = () => node.remove();
}
function renderDeck() {
  if (!state) return;
  const q = $("search").value.trim().toLowerCase().replaceAll("_"," ");
  const cost = $("cost-filter").value, type = $("type-filter").value, own = $("own-filter").value;
  const sig = JSON.stringify([deck,q,cost,type,own,marking,state.cards_revision,state.read_only]);
  controls();
  if (sig === deckSignature) return;
  deckSignature = sig;
  const deckCount = $("deck-count");
  deckCount.textContent = `${deck.length} / 8`;
  $("deck-average").textContent = `${deck.length ? (deck.reduce((total,id) => total + (cardMap.get(id)?.cost || 0),0)/deck.length).toFixed(1) : "—"}`;
  $("deck-slots").replaceChildren(...Array.from({length:8}, (_,i) => {
    const id = deck[i];
    const slot = element("button","deck-slot"+(id ? "" : " empty"));
    slot.disabled = state.read_only || !id;
    slot.type = "button";
    slot.setAttribute("aria-label", id ? `移除第 ${i+1} 張：${label(id)}` : `第 ${i+1} 張：未選`);
    slot.append(picture(id) || element("span",null,i + 1),element("span",null,id ? label(id) : ""));
    if (id) slot.onclick = () => toggleCard(id,"slot");
    return slot;
  }));
  const cards = state.cards.filter(card => (!card.removed || card.owned) && (!q || `${card.name} ${card.zh || ""}`.toLowerCase().includes(q))
    && (!cost || Number(cost) === card.cost) && (!type || type === card.type)
    && (!own || (own === "new" ? !card.known : card.owned === (own === "owned"))));
  // 已擁有的排前面，其次是新卡。標記時順序固定，卡片不會在點下去時跳走。
  if (!marking || !rank.size) rank = new Map(state.cards.map(card => [card.id, card.owned ? 0 : card.known ? 2 : 1]));
  cards.sort((a,b) => (rank.get(a.id) ?? 2) - (rank.get(b.id) ?? 2));
  $("card-count").textContent = `${cards.length} 張　已擁有 ${cards.filter(card => card.owned).length}`;
  $("card-empty").hidden = !!cards.length;
  $("card-grid").replaceChildren(...cards.map(card => {
    const tile = element("button","tile" + (card.owned ? "" : " missing"));
    tile.type = "button";
    tile.dataset.id = card.id;
    tile.disabled = state.read_only;
    tile.title = card.zh ? `${card.zh} · ${card.name}` : card.name;
    tile.setAttribute("aria-label",`${label(card.id)}，${card.cost ?? "不定"} 聖水，${card.owned ? "已擁有" : "未擁有"}`);
    tile.setAttribute("aria-pressed",String(marking ? card.owned : deck.includes(card.id)));
    const image = picture(card.id);
    if (image instanceof HTMLImageElement) image.loading = "lazy";
    tile.append(image, element("span","cost",card.cost ?? "?"), element("span","label",label(card.id)));
    if (!card.known) tile.append(element("span","fresh","新"));
    tile.onclick = () => marking ? markOwned(card) : toggleCard(card.id,"grid");
    return tile;
  }));
}
for (const filter of ["search","cost-filter","type-filter","own-filter"]) $(filter).addEventListener("input", renderDeck);

function resultFor(outcome) {
  if (["victory","win"].includes(outcome)) return ["win","勝利"];
  if (["defeat","loss"].includes(outcome)) return ["loss","戰敗"];
  if (outcome === "draw") return ["draw","平手"];
  if (outcome === "interrupted") return ["unknown","中斷"];
  return ["unknown","未判定"];
}
const matchDate = match => /^\d{4}-/.test(match.at || "") ? new Date(match.at).toLocaleString("zh-TW",
  {month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",hour12:false}) : "無時間紀錄";
async function refreshReports() {
  if (matchBusy || document.hidden) return;
  matchBusy = true;
  try {
    const data = await api("matches"), sig = JSON.stringify(data);
    if (sig === matchSignature) return;
    const known = new Set((matches || []).map(match => match.id)), chosen = selected;
    matchSignature = sig;
    matches = data.matches;
    $("match-count").textContent = `最近 ${matches.length} 場`;
    const fresh = match => known.size && !known.has(match.id) ? " fresh-row" : "";
    // 由舊到新排成一條，右邊是最近一場
    $("home-streak").replaceChildren(...matches.slice(0,20).reverse().map((match, i) => {
      const mark = element("i", resultFor(match.outcome)[0]);
      mark.title = `${matchDate(match)}　${resultFor(match.outcome)[1]}`;
      mark.style.setProperty("--delay", `${i * 25}ms`);
      return mark;
    }));
    $("home-matches").replaceChildren(...(matches.length ? matches.slice(0,6).map(match => {
      const row = element("a", fresh(match));
      row.href = "#reports";
      row.append(element("span",null,matchDate(match)),element("span",null,resultFor(match.outcome)[1]),element("span",null,`出牌 ${match.plays ?? "—"}`));
      row.onclick = () => selectMatch(match);
      return row;
    }) : [element("p","dim","尚無資料")]));
    renderTally(data.tally);
    if (!matches.length) { $("match-list").replaceChildren(element("p","dim","尚無資料")); return; }
    $("match-list").replaceChildren(...matches.map(match => {
      const [tone,name] = resultFor(match.outcome);
      const button = element("button",`match ${tone}${fresh(match)}`);
      button.append(element("span",null,matchDate(match)),element("span",null,match.version ? `第 ${match.version} 版` : ""),
        element("span","result",name),element("span",null,`出牌 ${match.plays ?? "—"}`));
      button.onclick = () => selectMatch(match);
      return button;
    }));
    selectMatch(matches.find(match => match.id === chosen) || matches[0]);
  } catch (error) { $("match-list").replaceChildren(element("p","dim",error.message)); }
  finally { matchBusy = false; }
}
// 各版本在實戰的勝敗。場數少時區間很寬，一併寫出來。
function renderTally(rows) {
  $("tally").replaceChildren(...(rows.length ? [...rows].reverse().map(row => {
    const win = row.victory || 0, loss = row.defeat || 0, draw = row.draw || 0, total = win + loss + draw, p = win / total;
    const z = 1.96 ** 2, mid = (p + z / (2 * total)) / (1 + z / total), wide = 1.96 * Math.sqrt(p * (1 - p) / total + z / (4 * total ** 2)) / (1 + z / total);
    const node = element("div"), bar = element("i"), won = element("b"), lost = element("u");
    won.style.width = `${p * 100}%`; lost.style.width = `${loss / total * 100}%`;
    bar.append(won, ...(loss ? [lost] : []));
    node.append(element("span",null,`第 ${row.version} 版`), bar, element("strong",null,`${win} 勝 ${loss} 敗${draw ? ` ${draw} 平` : ""}`),
      element("small",null,`勝率 ${Math.round(p * 100)}%，實際可能在 ${Math.round((mid - wide) * 100)}% 到 ${Math.round((mid + wide) * 100)}%`));
    return node;
  }) : [element("p","dim","尚無自動連打紀錄")]));
}
function selectMatch(match) {
  selected = match.id;
  [...$("match-list").children].forEach((item,i) => item.setAttribute("aria-pressed",String(matches[i] === match)));
  showMatch(match);
}
function showMatch(match) {
  const head = element("h2",null,"出牌");
  head.append(element("span",null,`${matchDate(match)}　${resultFor(match.outcome)[1]}　共 ${match.plays ?? "—"} 次`));
  const items = match.timeline || [];
  if (!items.length) { $("match-detail").replaceChildren(head,element("p","dim","這一場沒有出牌紀錄。")); return; }
  const table = element("table"), top = element("tr"), wrap = element("div","table timeline");
  for (const [name,cls] of [["時間"],["",""],["卡牌"],["出牌前聖水"],["","num"]]) top.append(element("th",cls,name));
  const body = element("tbody");
  for (const event of items) {
    const row = element("tr"), pic = element("td","pic"), gauge = element("td");
    if (event.card) pic.append(picture(event.card));
    const amount = Number(event.elixir), bar = svg("svg",{viewBox:"0 0 100 8","aria-hidden":"true"});
    bar.append(svg("path",{d:"M0 7.5H100",stroke:"#6a6a6a"}));
    if (Number.isFinite(amount) && event.elixir != null) bar.append(svg("rect",{width:Math.max(0,Math.min(100,amount*10)),height:7,fill:"#ededed"}));
    gauge.append(bar);
    row.append(element("td",null,Number.isFinite(event.t) ? `${event.t.toFixed(1)} 秒` : "—"),pic,element("td",null,label(event.card)),gauge,element("td","num",event.elixir ?? "—"));
    body.append(row);
  }
  const thead = element("thead");
  thead.append(top);
  table.append(thead,body);
  wrap.append(table);
  $("match-detail").replaceChildren(head,wrap);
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
// 會動到 MuMu 的工作一律先確認，並寫明現在開始會影響什麼。
async function confirmStart(action, body, title, lines, message) {
  let warnings;
  try { ({warnings} = await api(action,{...body,check:true})); }
  catch (error) { notify(error.message,true); return; }
  const show = reasons => dialog(title,[...lines.map(text => paragraph(text)),...reasons.map(text => paragraph(text,true))],
    reasons.length ? "仍要開始" : title, async () => {
      try { await change(action,{...body,confirm_training:reasons.length > 0},message); }
      catch (error) {
        if (error.code !== "confirm_training") throw error;
        show([error.message]);
        return false;
      }
    });
  show(warnings);
}
$("play").onclick = () => confirmStart("play",{mode:"live"},"開始對戰",
  ["請先在遊戲內進入訓練營或好友對戰。","確認後，程式會真的送出觸控。"],"已啟動對戰。");
$("watch").onclick = () => confirmStart("play",{mode:"dry-run"},"開始只看不點",
  ["程式會讀取 MuMu 畫面並顯示判斷，不會送出觸控。"],"已開始，不會送出觸控。");
function trainDialog() {
  const field = element("input");
  Object.assign(field,{type:"number",min:"0.01",max:"168",step:"any",value:"8",required:true});
  const lab = element("label",null,"訓練時數");
  lab.append(field);
  dialog("開始模擬訓練",[paragraph(`從第 ${state.training.iteration ?? 0} 輪接續，沿用上次的設定。關閉啟動器不會中斷這項工作。`),lab],
    "開始訓練",async () => {await change("train",{hours:field.valueAsNumber},"已啟動模擬訓練。"); location.hash = "training";});
}
$("train").onclick = $("lobby-train").onclick = trainDialog;
const startReal = () => confirmStart("real-train",{},"開始真實環境訓練",[
  "實驗功能，尚未實機驗證。",
  "請自行在 MuMu 進入訓練營，程式不會按遊戲大廳的按鈕。",
  "對戰中會真的送出觸控，每 5 場更新一次。",
  "產出的是候選模型，要驗收後才會採用。",
],"已啟動，請自行進入訓練營。");
$("real").onclick = $("lobby-real").onclick = startReal;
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
    notify(value ? "已儲存牌組。" : "已改回自動辨識手牌。");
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
  const motion = element("label",null,"動畫"), box = element("input");
  Object.assign(box,{type:"checkbox",checked:live.home.motion});
  box.onchange = () => { for (const scene of [live.home, live.train, replay.board]) scene.setMotion(box.checked); training.wake(); };
  motion.append(box);
  dialog("設定",[model,temperature,motion,paragraph("使用中的權重：" + state.environment.policy.path)],
    "儲存設定",state.read_only ? null : async () => {
      if (select.value === "custom") throw new Error("請選擇預設模型或目前採用的模型。");
      await change("settings",{temperature:input.valueAsNumber,policy_weights:select.value || null},"已儲存設定。");
    });
};
document.addEventListener("visibilitychange", () => {
  replay.active(page, document.hidden);
  live.active(page, document.hidden);
  training.active(page, document.hidden);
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
setInterval(() => {if (page === "lobby" || page === "reports") refreshReports();}, 20000);
window.addEventListener("resize", () => { const link = document.querySelector(".nav a[aria-current]"); $("nav-mark").style.transform = `translateX(${link.offsetLeft}px) scaleX(${link.offsetWidth / 100})`; });
