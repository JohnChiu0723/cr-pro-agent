# 啟動 UI 規格（Claude 規劃，GPT 實作）

目標：把 `啟動.bat` 的黑底文字選單換成一個極度精美的繁體中文桌面啟動介面。
使用者是單一玩家，每天打開它做三件事：開戰、看 AI 練得怎樣、調整牌組。

## 硬性限制
- 只在目前這個 git worktree 內改檔。訓練正在 `C:/Users/USER/cr-pro-agent` 主資料夾跑：那裡只能「讀」，不可寫入、切分支、停止任何程序。
- 不可執行 run_live.py、train_lookahead.py、不可載入 torch、不可碰 MuMu 或 GPU。測試時用假命令。
- 不可用 git commit / push。
- 不新增任何 pip/npm 依賴，不用 CDN、不連外網。Python 3.12 標準函式庫 + 手寫 HTML/CSS/JS。Python 用 `py -3.12`。
- 沿用 `scripts/start.py` 的函式（設定、牌組驗證、命令組裝、訓練狀態、find_running_trainer），不要重寫一份邏輯。`start.py` 既有 CLI 與文字選單必須照舊可用，既有測試不可壞。
- 不改 ObservationV1/ActionV1、模型、訓練程式。

## 架構
- `scripts/launcher_ui.py`：`ThreadingHTTPServer` 綁 127.0.0.1 隨機埠，再用 Edge（找不到用 Chrome）`--app=` 開獨立視窗，`--user-data-dir=<root>/runs/ui/browser-profile`、`--window-size=1280,820`、`--no-first-run`。等瀏覽器程序結束後關閉伺服器。都找不到就用預設瀏覽器開，伺服器跑到 Ctrl+C。
- 參數：`--root PATH`（資料與命令的根目錄，預設專案根）、`--read-only`（所有會啟動程序或寫檔的 API 一律 403，UI 顯示「唯讀預覽」且按鈕停用）、`--no-window`、`--port N`。
- `scripts/launcher_child.py`：工作包裝程式。`launcher_child.py --stop-file F [--parent-pid P] -- scripts/run_live.py ...`，用 `sys.executable` 執行，runpy 跑目標腳本（sys.argv、sys.path[0] 與直接執行一致）。背景執行緒每 0.3 秒看停止檔（或父程序消失），出現就 `signal.raise_signal(signal.SIGINT)`，讓目標走原本的 KeyboardInterrupt 收尾（放開觸控、記錄 interrupted）；15 秒沒結束再 `taskkill /T /F` 自己的 PID。命令列要保留 `train_lookahead.py` 與 `--out`，find_running_trainer 才認得。
- 啟動命令：取 start.py 組好的命令，去掉前面的直譯器部分，換成上述包裝。子程序 CREATE_NO_WINDOW，stdout/stderr 寫 `<root>/runs/ui/jobs/<時間>-<類型>.log`，PYTHONUTF8=1、PYTHONUNBUFFERED=1。
- 工作規則：實戰／觀戰同時只能一個；UI 關閉時實戰／觀戰會停（帶 --parent-pid）；訓練不會停（不帶）。訓練工作把 pid、stop-file 記在 `<root>/runs/ui/train-job.json`，重開 UI 仍可停自己開的訓練，但要核對該 PID 的命令列確實含同一個 stop-file。不是 UI 開的訓練只能顯示「由其他視窗啟動」，不提供停止，API 也要拒絕。
- 靜態檔放 `scripts/launcher_ui/`（index.html、style.css、app.js，可拆多檔）。卡圖由 `/cards/<name>.png` 讀 `assets/cards/`，檔名必須在卡表內，防路徑穿越。

## 安全（本機服務能啟動程序，必做）
- 啟動時產生隨機 token，放在首頁網址，首頁換成 HttpOnly SameSite=Strict cookie 後轉址去掉。所有 `/api/*` 都要驗 token。
- 檢查 Host 必須是 127.0.0.1:port；POST 檢查 Origin 與 `Content-Type: application/json`，限制 body 大小。
- 回應加 CSP `default-src 'self'`（不用 inline script）、nosniff、no-store。
- API 只收固定動作與驗證過的參數，不收命令、不收路徑。

## API
- `GET /api/state`：設定、卡表摘要、環境檢查（MuMu 是否執行中、偵測權重、決策權重是否存在及實際會用哪個）、顯示卡（nvidia-smi 查詢使用率／顯存／溫度，失敗給 null）、訓練狀態（start.training_status 加上是否執行中、pid、是否由 UI 啟動）、目前工作。昂貴查詢（程序清單、nvidia-smi）在背景執行緒以 5 秒以上間隔更新並快取，請求不可卡住，視窗隱藏時前端停止輪詢。
- 訓練進行中的回合細節：讀最新 `round-N/.<stage>-*/child.log` 尾端的 `1600/8028 states` 這種進度；沒有就不顯示百分比，絕對不要編數字。
- `POST /api/play {mode: "live"|"dry-run", confirm_training?: bool}`：訓練中啟動實戰且未確認，回 409 與說明。
- `POST /api/train {hours}`（0 < hours <= 168）、`POST /api/stop {job}`、`POST /api/deck {deck: [8]|null}`、`POST /api/settings {temperature, policy_weights: "best"|null}`。
- `GET /api/log?job=...&offset=...`：增量讀取工作輸出。
- `GET /api/matches`：最近的 `runs/live/*/metrics.jsonl`，取 kind=match 的結果與出牌數（只讀、壞行略過）。

## 畫面（單一視窗，1280×820 為主，最小 960×640，不出現整頁捲軸）
設計概念：**開戰前的競技場大廳**。不是後台儀表板，不要卡片格子堆疊、不要紫藍漸層、不要玻璃擬態、不要 emoji 當圖示。
- 色彩：夜色石板底 `#111827`→`#1A2540` 一帶的實色與細微石紋；羊皮白 `#F4EAD5` 文字；皇冠金 `#F4B73F` 只留給主要動作與勝利；聖水桃紫 `#E052C8` 只代表訓練能量；藍方 `#4A90E2`、紅方 `#E0524D` 代表陣營與勝負。
- 字體：標題 "Noto Serif TC" 900，內文 "Noto Sans TC"、"Microsoft JhengHei UI"；數字 tabular-nums。字級對比要大膽。
- 首頁主角：八張牌組像手牌一樣在下方扇形展開（真卡圖，加石質／金屬卡框、聖水費用滴），滑過時該牌升起；上方是夜間競技場的 SVG／CSS 場景（河道、兩座橋、公主塔與國王塔剪影、月光、火把微光），正中是巨大金色「開戰」按鈕，要有厚度、按下的物理感。旁邊次要「只看不點」。沒設定牌組時顯示八張牌背與「自動辨識手牌」，不要假裝有牌組。
- 招牌元素：**聖水條**＝訓練進度。一格一格的聖水槽，填滿比例取自真實回合進度，流動感要精緻。訓練中時在首頁也看得到，附階段中文名、第幾輪、採用第幾輪。
- 分頁（頂部或側邊，窄而安靜）：大廳、練兵場（訓練）、牌組、戰報。
  - 練兵場：大聖水槽＋每輪驗收勝率圖（SVG，畫 95% 區間、50% 基準線、採用／未採用標記，對目前最佳與對起始模型分開），以及開始訓練（時數選擇）／停止。數據很小幅就照實呈現，不誇大。
  - 牌組：全部卡片格牆，可搜尋（中英文）、依費用／類型篩選，點選放入八個槽、可移除，顯示平均聖水、儲存、改回自動辨識。未滿 8 張不可存。補一份 `configs/card_names_zh.json` 台灣繁中正式卡名；沒把握的卡用英文名，不要亂翻。
  - 戰報：最近對戰結果列表，點開看該場出牌時間軸（卡圖＋秒數＋聖水）。
- 開戰流程：按下後先出現確認層，說明「請先在遊戲內進入訓練營或好友對戰，程式會真的送出觸控」；訓練中時加上「會和訓練搶顯示卡，兩邊都會變慢」。執行中大廳切換為對戰狀態：已進行時間、即時輸出、明顯的「停止」。
- 出錯要用白話說發生什麼和怎麼解。每個狀態（載入、空白、錯誤、停用、執行中）都要有設計。
- 動效：開場一次性編排（門開／塔燈亮／手牌依序發出，總長 1.2 秒內），其後安靜。持續動畫只用 transform／opacity，數量少，因為顯示卡要留給訓練；視窗隱藏時全部暫停；支援 prefers-reduced-motion。
- 鍵盤可操作、焦點清楚、對比符合 AA、圖片有替代文字、對話框會鎖焦點且 Esc 可關。

## 入口
- `啟動.bat`：改為開 UI；`啟動.bat 文字` 或 UI 啟動失敗時，退回原本的文字選單。注意 bat 用 chcp 65001，保持現有換行風格。`start.py` 加子命令 `ui`。
- README「怎麼啟動」補上 UI 說明。

## 測試
`tests/test_launcher_ui.py`：token／Host／Origin 拒絕、唯讀拒絕、路徑穿越、牌組與設定寫入（tmp root）、命令包裝、409、外部訓練不可停止、停止檔真的讓假腳本走 KeyboardInterrupt 收尾、進度解析、壞的 metrics 行。全部用 tmp_path 與假腳本，不碰真的 runs。
跑：`py -3.12 -m pytest tests/test_launcher_ui.py tests/test_start.py -q`。

視覺自查：用已安裝的 Python Playwright（瀏覽器用系統 Edge，`channel="msedge"`，headless，`--disable-gpu`）以 `--read-only --root C:/Users/USER/cr-pro-agent` 截圖四個分頁於 1280×820 與 960×640，看圖後自己修到精緻為止。截圖存 `runs/ui_shots/`（在本 worktree）。
唯讀模式絕不可在 --root 下建立任何檔案（含 play.json、browser-profile）。

---
# 修訂 1（使用者 12/23 追加，和上文衝突時以此為準）

使用者原話：「我裡面需要 訓練過程可視化 然後有開始訓練按鈕 開始真實環境訓練按鈕 等等之類的 都要繁中 更多功能你自己想 沒有必要的可以不用做」，並附上 crforge 回放檢視器的截圖：左側雙方聖水與手牌、事件紀錄；中間是格子戰場，塔有血條與等級、單位有名稱與血量；右側疊圖開關；下方是時間軸。

## A. 訓練過程可視化（練兵場的主角）
兩部分：
1. **戰場直播**：看 AI 在模擬器裡實際打一局。
   - 新增 `scripts/launcher_spectate.py`：用 `training.crforge_rl` 既有的 open_engine、convert_observation、BatchedFirstLight、DeckRowCache（參考 duel._play_batch）跑「單一環境」，雙方都用目前採用的模型，牌組由 decks.py 的隨機牌組產生。每個決策步（5 tick）輸出一列 JSON 到 `<root>/runs/ui/spectate/<id>/frames.jsonl`：tick、秒數、雙方聖水、手牌與下一張、六座塔血量／上限、單位（id、名稱、陣營、x、y、血量比例、是否空中／建築）、本步出牌事件、皇冠。一局結束寫結果；預設連續打下一局，舊局只留最近 5 局。
   - 只能用 CPU：在 import torch 前設 `CUDA_VISIBLE_DEVICES=-1`，torch.set_num_threads(2)，程序優先權 BELOW_NORMAL。以遊戲速度節流（1x/2x/4x），不要全速跑。不修改任何 training/ 檔案。
   - 模型來源：讀 state.json 的 best_round，載入 `round-<N>/policy.pt`（寫好後不會再變動）。**不要開 `best.pt`**：Windows 上訓練程式替換它時若有人開著會失敗並讓訓練中止。找不到就用 `runs/crforge/base/everlight_sharp.pt`。
   - 引擎路徑：duel 模組以自己的檔案位置算 external/，本 worktree 沒有 external/，所以要能用 `--assets-root` 指到主資料夾（在 spectate 腳本內覆寫模組變數，不改 duel.py）。
   - 誠實標示：畫面固定寫「示範對局：目前採用的模型（第 N 輪）自己對打」。這不是訓練中正在跑的那些局，不可寫成訓練畫面本身。
   - 前端用 canvas 畫 18×32 競技場（草地格、河道、兩座橋、六座塔），單位用圓形卡圖頭像＋陣營色環＋血條＋中文名，幀間以 track id 內插平滑移動，出牌有落點波紋與法術範圍提示，塔受擊閃一下。左右是雙方聖水條、四張手牌、下一張；事件紀錄用中文（「藍方出 騎士」）。控制：播放／暫停、1x/2x/4x、下一局、時間軸拖曳回看已錄的部分、疊圖開關（名稱、血量、格線）。遠比截圖那個工程介面精美。
2. **訓練流程**：把一輪畫成五站路線：收集局面 → 學習出法 → 更新局面評分 → 對目前最佳驗收 → 對起始模型驗收，亮出現在在哪一站、已花時間、實際進度與由實測速度算的預估剩餘（沒有依據就不顯示）。下方是各輪勝率圖與一句白話解讀（例：「第 2 輪對上一版勝率 52.2%，達到 52% 門檻，已採用」）。

## B. 按鈕
- **開始訓練**（模擬器）：沿用原規格。已在訓練中則顯示狀態，不可重複啟動。
- **開始真實環境訓練**：在 MuMu 裡一邊真打一邊學。
  - 用 `scripts/auto_rl_train.py --mode training-camp --policy firstlight --firstlight-init models/firstlight/everlight.pt --firstlight-out runs/real_training/<時間>/candidate.pt`。
  - 為該腳本新增 `--capture {window,mumu}`、`--driver mumu`（沿用 run_live.py 既有 MuMu 連線作法，擷取與觸控同一實例，以及 `--detector`、`--deck`）與 `--manual-lobby`（程式完全不點大廳，只在對戰中操作；由玩家自己進訓練營）。新增 `--checkpoint-root` 讓檢查點也寫在同一個 runs/real_training/<時間>/。預設值不變，舊行為不變。UI 一律帶 mumu、mumu、manual-lobby。
  - 絕不寫入 models/，產生的候選權重不自動採用。UI 寫明「候選模型，要驗收後才會採用」。
  - 模擬訓練或實戰進行中一律 409 拒絕（顯示卡記憶體不夠），提示先停訓練；反過來真實訓練中也不可啟動模擬訓練或實戰。
  - 確認層寫明：會真的送出觸控、要自己進訓練營、每 5 場更新一次、標示「實驗功能，尚未實機驗證」。
  - 畫面顯示：已打場數、更新次數、最近輸出（只取輸出裡真的有的數字）。
- 大廳保留「開戰」為主按鈕，「只看不點」「開始訓練」「開始真實環境訓練」為清楚的次要按鈕，不要平均用力。
- 不要再加其他功能。

## C. 讀訓練檔案的規則（重要，會影響正在跑的訓練）
Windows 上只要有人開著 state.json、eval-*.json，訓練程式的 os.replace 就會失敗，整個訓練會中止。所以：以 mtime 快取，檔案沒變就不重開；變了才一次讀進記憶體立刻關閉。測試要驗證「沒變就不重讀」。start.training_status 每次都會重讀全部檔案，必須包一層快取後才能輪詢。

## D. 測試用資料
**不要把 --root 指到 C:/Users/USER/cr-pro-agent。** 已備好快照 `runs/ui_fixture`，UI 截圖一律 `--read-only --root runs/ui_fixture`；程式碼與卡圖資源仍從本 worktree 讀。
唯一例外是產生戰場直播的示範影格：可用 `launcher_spectate.py --assets-root C:/Users/USER/cr-pro-agent`（只讀 external、models、round-2/policy.pt，CPU，一次一個程序），輸出寫到本 worktree 的 `runs/ui_fixture/runs/ui/spectate/`，用真實影格做截圖。跑完確認程序已結束。
這條取代上文「不可載入 torch」與「--root 指到主資料夾」。
