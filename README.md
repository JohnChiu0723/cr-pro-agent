# cr-pro-agent 使用說明

Windows 上的皇室戰爭視覺決策與操作工具。用 MuMu 模擬器（直式 720×1280）擷取畫面、辨識盤面，再依權重決定是否出牌。

## 怎麼啟動

雙擊專案根目錄的 **`啟動.bat`**，會開啟繁體中文選單。也可以在專案根目錄執行：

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

1. **實戰**：用 `--capture mumu --driver mumu`，透過 MuMu 內建 SDK 的同一條實例連線擷取及送觸控，不依賴 Windows 視窗顯示。若 `runs/detector_real/detector_v2.pt` 存在就當偵測權重；決策權重、溫度、牌組讀 `configs/play.json`。每場的 metrics log 存在 `runs/live/<時間>/metrics.jsonl`。請先在遊戲裡自己進入訓練營或好友對戰，程式不會幫你按大廳按鈕。按 `Ctrl+C` 可停止。
2. **只看不點**：同樣用 `--capture mumu`，但以 `--mode dry-run` 只顯示辨識與預覽，不送觸控。
3. **繼續訓練**：詢問時數（預設 8 小時），呼叫 `scripts/train_overnight.py`，輸出到 `runs/crforge/overnight`，參數見 `scripts/start.py` 的 `TRAIN_EXTRA`。每 10 輪會和起始模型對打 400 局測勝率。
   若同一個 `--out` 的 `train_overnight.py` 已在執行，會拒絕重複啟動，不會去動既有程序。
4. **看訓練成績**：讀 `runs/crforge/overnight` 的 `metrics.jsonl` 與 `eval-random-*.json`，列出目前輪數、最近一輪時間，以及每份評估的局數、勝率、95% 區間。只讀 JSON，不載入模型。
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
- `temperature`：`0` 為確定性 argmax；大於 `0` 才做溫度採樣。
- `deck`：自己的 8 張卡名；`null` 代表自動辨識手牌。

決策權重放在 `models/firstlight/`（正式預設是 `everlight.pt`，並搭配同目錄的 `catalog_bundle.pt`）。偵測權重放在 `models/detector.pt`（正式）或選單預設使用的 `runs/detector_real/detector_v2.pt`。也可以在 `run_live.py` 直接用 `--firstlight-weights PATH` 指定某一個決策權重檔，會覆蓋 `--firstlight-model` 的路徑解析；檔案不存在會直接報錯。

## 訓練怎麼接續

訓練與評估都寫在 `runs/crforge/overnight/`，不會覆蓋 `models/` 的正式權重。直接再跑一次選項 3（或 `py -3.12 scripts/train_overnight.py --out runs/crforge/overnight --hours 8`），`train_overnight.py` 會用 `--resume` 從 `runs/crforge/overnight/latest.pt` 接續，每 20 輪做一次對隨機對手的評估，產生 `eval-random-<輪數>.json`。要先確認目前沒有同一個 `--out` 的訓練在跑；選項 3 會擋掉重複啟動。

## 已知限制

- 新卡的實機畫面辨識還不支援：目前單位偵測與手牌卡面只在既有卡表範圍內有效，新卡可能被誤認或辨識不到。
- 需要先用手動方式讓遊戲進入對戰畫面；程式不控制大廳、開房或配對。
- 實戰模式會真的送出觸控，請先確認選到正確的 MuMu 實例與遊戲狀態。

## 目前的決策權重

`configs/play.json` 預設用 `runs/crforge/base/everlight_sharp.pt`、溫度 1。它是原本的 Everlight 把出牌隨機度調低後的版本，在模擬器用隨機牌組對原設定約贏 69%。權重不在 Git 裡，遺失時這樣重建：

```
py -3.12 scripts/sharpen_policy.py --weights models/firstlight/everlight.pt --out runs/crforge/base/everlight_sharp.pt --gate-temperature 0.6 --action-temperature 0.3
```
