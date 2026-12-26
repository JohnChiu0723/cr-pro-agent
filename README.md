# cr-pro-agent 使用說明

Windows 上的皇室戰爭視覺決策與操作工具。用 MuMu 模擬器（直式 720×1280）擷取畫面、辨識盤面，再依權重決定是否出牌。

## 怎麼啟動

雙擊專案根目錄的 **`啟動.bat`**，會開啟繁體中文啟動器，也可執行 `py -3.12 scripts/start.py ui`。「主控台」可開始對戰、只看不點或開始訓練，另有「訓練」「示範」「牌組」「紀錄」分頁，可用數字鍵 1 到 5 切換。

「訓練」頁會自動找到正在跑的訓練，換牌組或換資料夾都不用改設定；沒有在訓練、挑選起點、正式比較也會分別寫明。中間的戰場和「主控台」的戰場，同步播放訓練當下正在打的其中一場（藍方是正在學的 AI），打完就接下一場，並標明輪數與倍速；不存檔，也不重播。訓練程式只在這兩頁開著時才把場面送過來（`training/crforge_rl/live_view.py`，只在本機傳送）。AI 在學習、考試或沒有訓練時，畫面會停住或清空並寫明原因。勝率曲線合併最近 20 輪，虛線處換過訓練設定，前後不能直接比高低。「示範」頁可手動再錄一場。「紀錄」頁含自動連打，並依模型版本統計勝敗。有訓練在跑時，畫面只在對局有新場面時更新，視角也不自動轉動；設定裡也可關閉動畫。

「牌組」頁會列出全部卡牌，已擁有的顯示彩色，未擁有的顯示黑白；按「標記已擁有」後點卡片即可切換。啟動器開著時每小時從 Clash Royale Wiki 查一次新卡，也可按「檢查新卡」。查到的卡與標記存在 `runs/ui/cards/`，不會改動 `configs/cards.yaml` 或 `assets/`，所以新卡只會顯示，模型支援前不能放進牌組。

會用到 MuMu 的按鈕（開始對戰、只看不點、真實環境訓練）都會先跳確認；若有其他程式正連著 MuMu，或模擬訓練正在用顯示卡，會寫明原因。啟動器的「開始訓練」會接續上次看到的訓練，沿用同一組設定；還沒看過任何訓練時會說明無法接續。其他工作若要保留 MuMu，可把用途寫進 `runs/ui/mumu-hold.txt`，30 分鐘內有效。

關閉視窗會停止啟動器開啟的對戰與示範，不會停止模擬訓練。真實環境訓練屬實驗功能，尚未實機驗證；請自行進入訓練營，程式會真的送出觸控。產生的候選權重留在 `runs/real_training/`，不會自動採用。

雙擊時不保留黑色主控台。啟動器已經開著時再雙擊，會把原本的視窗叫到前面，視窗已關就重新開一個。若視窗無法啟動，會顯示原因並另開文字選單；也可直接執行 `啟動.bat 文字`。在專案根目錄亦可執行：
```
py -3.12 scripts/start.py
```

不進選單、直接跑某個選項：

```
py -3.12 scripts/start.py play       # 實戰
py -3.12 scripts/start.py watch      # 只看不點
py -3.12 scripts/start.py train      # 繼續訓練（會問時數，預設 8）
py -3.12 scripts/start.py status     # 看訓練成績
py -3.12 scripts/start.py deck       # 設定牌組
```

在 `play`、`watch`、`train` 後面加 `--print-command`，只印出將執行的命令，不會真的啟動。

## 選單選項

1. **實戰**：用 `--capture mumu --driver mumu`，透過 MuMu 內建 SDK 的同一條實例連線擷取及送觸控，不依賴 Windows 視窗顯示。若 `runs/detector_real/detector_v5.pt` 存在就當偵測權重；決策權重、溫度、牌組讀 `configs/play.json`。每場的 metrics log 存在 `runs/live/<時間>/metrics.jsonl`。請先在遊戲裡自己進入訓練營或好友對戰，程式不會幫你按大廳按鈕。按 `Ctrl+C` 可停止。
2. **只看不點**：同樣用 `--capture mumu`，但以 `--mode dry-run` 只顯示辨識與預覽，不送觸控。
3. **繼續訓練**：詢問時數（預設 8 小時），呼叫 `scripts/train_lookahead.py`，輸出到 `runs/crforge/lookahead_v1`。同一局面會試多種出法，往後模擬 15 秒比較結果，再學習較好的出法；每輪用新對局分別和目前最佳、起始模型驗收，贏過目前最佳才採用。若同一個輸出目錄已有訓練程序，會拒絕重複啟動。
4. **看訓練成績**：讀取 `state.json`、`supervisor.log`、兩種驗收 JSON 和各輪的 `policy.metrics.json`，用白話列出輪數、階段、採用版本及局數、勝率與 95% 區間；檔案尚未產生時會提示。只讀檔案，不載入模型。
5. **設定牌組**：輸入 8 張卡名（逗號或空白分隔），依 `configs/cards.yaml` 驗證（可用別名）後寫入 `configs/play.json`。直接按 Enter 會改回自動辨識。

請先啟動 MuMu 並把 Android 遊戲畫面設成直式 **720×1280**。若有多個運行中的實例，選單會嘗試用名稱 `Android Device` 比對；選不出唯一實例時，使用 `--print-command` 取得命令，再加入 `--mumu-index 編號`。非預設安裝位置可加 `--mumu-root "安裝根目錄"`。直接呼叫 `run_live.py` 仍預設 `--capture window --driver sendinput`；舊視窗模式仍需要 `--window-title`。

直接執行 `run_live.py --mode live` 時，請將 `--capture mumu --driver mumu` 一起指定，避免擷取與觸控選到不同實例。

畫面連續約 3 秒全黑或近單色會警告；連續約 20 秒辨識不到對戰畫面會提醒。每次持續異常只提示一次。

## 設定與權重放哪

`configs/play.json` 不存在時會用預設值建立：

```json
{
  "policy_weights": null,
  "temperature": 0.0,
  "deck": null
}
```

- `policy_weights`：決策權重檔，相對專案根目錄的路徑；`null` 代表 `models/firstlight/everlight.pt`。
- `policy_weights` 設為 `"best"` 時，依序使用 `runs/crforge/lookahead_v1/best.pt`、`runs/crforge/base/everlight_sharp.pt`；兩者都沒有才退回官方 everlight，並強制溫度為 0、印出說明。
- `temperature`：`0` 為確定性 argmax；大於 `0` 才做溫度採樣。
- `deck`：自己的 8 張卡名；`null` 代表自動辨識手牌。

決策權重放在 `models/firstlight/`（正式預設是 `everlight.pt`，並搭配同目錄的 `catalog_bundle.pt`）。偵測權重放在 `models/detector.pt`（正式）或選單預設使用的 `runs/detector_real/detector_v5.pt`。也可以在 `run_live.py` 直接用 `--firstlight-weights PATH` 指定某一個決策權重檔，會覆蓋 `--firstlight-model` 的路徑解析；檔案不存在會直接報錯。

## 訓練怎麼接續

訓練產物與驗收紀錄都放在 `runs/crforge/lookahead_v1/`，不會覆蓋 `models/` 的正式權重。再次執行選項 3 會從該目錄的狀態接續；每輪對局驗收 200 組配對，只有勝過當時最佳模型才更新 `best.pt`。實戰設定可將 `policy_weights` 設為 `"best"`，自動選用可用的最佳權重。

## 已知限制

- 新卡的實機畫面辨識還不支援：目前單位偵測與手牌卡面只在既有卡表範圍內有效，新卡可能被誤認或辨識不到。
- 需要先用手動方式讓遊戲進入對戰畫面；程式不控制大廳、開房或配對。
- 實戰模式會真的送出觸控，請先確認選到正確的 MuMu 實例與遊戲狀態。

## 目前的決策權重

`configs/play.json` 預設用 `runs/crforge/base/everlight_sharp.pt`、溫度 1。它是原本的 Everlight 把出牌隨機度調低後的版本，在模擬器用隨機牌組對原設定約贏 69%。權重不在 Git 裡，遺失時這樣重建：

```
py -3.12 scripts/sharpen_policy.py --weights models/firstlight/everlight.pt --out runs/crforge/base/everlight_sharp.pt --gate-temperature 0.6 --action-temperature 0.3
```
