# HANDOFF：cr-pro-agent 專案完整交接文件

> 給 **opencode**（或任何後續 agent）的極度詳細交接文件 + 可直接執行的 prompt。
> 最後更新：2026-12-01。本文件為唯一權威交接來源，接手前請先完整讀完。

---

## 0. 一句話總覽

**cr-pro-agent** 是一個「本地端皇室戰爭視覺決策與擬人化操作」AI：用 CV（YOLO 偵測 + 卡牌 CNN）讀 MuMu 模擬器畫面 → 重建遊戲狀態 → 用 FirstLight V4 模型（名人堂級開源模型）決策 → 用人性化滑鼠手勢操作客戶端出牌。

**當前狀態**：核心迴圈已打通——agent 會出牌、會打架、拆過塔（live 實測 13 張牌、拆對方右塔，但那場最終輸了）。巨人偵測已修到 100% precision / 70% recall。**剩下的是「小單位偵測」長尾 + 訓練變聰明。**

---

## 1. 專案背景

### 1.1 這是什麼

- 專案名：`cr-pro-agent`（`pyproject.toml`：本地端皇室戰爭視覺決策與擬人化操作）
- Windows 主機路徑：`C:\Users\USER\cr-pro-agent`（**實際執行都在這裡**）
- Mac 同步掛載：`/Volumes/cr-pro-agent`（僅供檢視/同步；執行、遊戲、GPU 都在 Windows）
- Python 3.12、Windows；模擬器為 MuMu Android 12（720×1280），root + ADB
- 依賴：`opencv-python`、`numpy`、`pyyaml`、`bettercam/mss`（Windows）、`torch/torchvision/ultralytics`（train extra）

### 1.2 兩條工作線

| 線 | 位置 | 狀態 |
|---|---|---|
| **主線：視覺 agent** | 專案根目錄（`src/cr_agent/`） | 活躍，核心已通 |
| **凍結線：純 Python 模擬器** | `external/FirstLight_CR/` | 已凍結，見 §3.6 |

### 1.3 使用者確認的最終目標（2026-12-01，不可擅自更改）

1. **上真人天梯（1v1 排名）**——使用者明確確認。⚠️ 已多次明示風險：違反 Supercell ToS、封號風險、影響其他真人玩家。
2. **名人堂級聰明度**（對標 FirstLight 作者的 Hog 2.6 specialist 成就）——需要大規模 BC + RL 訓練。使用者硬體為 RTX 4070，現實評估見 §5 Phase 4。
3. **防抓（躲偵測）**——使用者要求「全力防抓」。⚠️ **本文件不提供「繞過反作弊/隱蔽/躲偵測」的任何設計或 prompt（見 §6 邊界聲明）。** 專案內已存在的 `Humanizer`（自然化手勢）屬於既有程式碼，會保留，但不會新增躲偵測邏輯。
4. **後續 agent 框架：opencode**（本文件按 opencode 的 AGENTS.md 慣例撰寫）。

### 1.4 硬體

- GPU：NVIDIA RTX 4070（CUDA，detector fine-tune / 小規模訓練可行）
- RAM：64GB
- ⚠️ 現實約束：原作者名人堂模型用 **8 GPU、1,528 併發對局、數百萬場**。單張 4070 只能跑小規模自博弈，名人堂級需要「數週到數月、結果不保證」。

### 1.5 重要：工作樹有大量未提交修改

`git log` 只有 3 個 commit：
```
bdca8fd Limit unit labels to classes that already have ids.
ef2e31f Track perception labels; they cannot be regenerated.
e942dda snapshot before unit re-annotation
```
**之後的所有修復都未提交**：裁圖對齊（detector.py 12-01 11:04）、勝負判定（hud_reader.py 12:03）、side 黏住 + 牌序配對（side.py 新增 + unit_tracker.py 12:29）、spam 修、`scripts/label_boxes.py`、eval 變更等。

👉 **接手第一步：先 `git add -A && git commit` 建立新快照，再做任何事。**
（`.gitignore` 排除 `models/detector.pt`、`runs/`；`data/perception_labels/` 已納入版控，它是不可重生的手動資產。）

---

## 2. 系統架構全圖

### 2.1 目錄結構

```
src/cr_agent/
├── perception/    # 感知：畫面 → 偵測/讀數
│   ├── capture.py        # WindowCaptureSource（視窗截圖）
│   ├── detector.py       # YOLO11s 單位偵測（含裁圖 58,100,662,1032）
│   ├── card_cnn.py       # 手牌 CNN 分類器（CardSlotCNN）
│   ├── hud_reader.py     # 手牌/下一張/聖水/畫面狀態/勝負判定
│   ├── hp_reader.py      # 塔血（細血條 + hp_digits 數字模板）
│   ├── side.py           # side 判定（牌序先驗 + 河位置 + 黏住）
│   ├── tracks.py / unit_tracker.py  # 追蹤（8 幀 hold、斷軌重連、短假框過濾）
├── estimator/     # 狀態估計
│   ├── belief_engine.py  # 感知 → 完整 GameState
│   ├── card_cycle.py     # 牌序/進化計數（對手出牌記錄）
│   ├── opponent_elixir.py / spell_reconciler.py / clock.py
├── policy/        # 決策
│   ├── rule_policy.py    # 規則 fallback
│   ├── bc_policy.py      # 行為克隆（⚠️ bc_policy.pt 尚未訓練）
│   ├── firstlight_policy.py + firstlight_adapter.py + firstlight_store.py
│   │                     # FirstLight V4 模型（parity 已驗證 0.0 diff）
│   ├── firstlight_update.py / firstlight_v4/  # vendored 上游模型程式碼
│   ├── tactical_guard.py # 斬殺接管 + 幾何吸點（可選開關）
│   ├── reward.py / rl_update.py  # RL 獎勵與更新
├── exec/          # 執行
│   ├── humanizer.py      # 手勢擬人化（自然化滑鼠軌跡）
│   ├── input_driver.py   # SendInput（Windows）/ Maatouch（ADB）
├── loop/engine.py        # 主迴圈 tick_frame（截圖→感知→估計→決策→執行）
└── state/                # schemas.py（GameState/Action 等）、tables.py（arena/catalog）
```

```
scripts/（入口）
├── run_live.py          # 實機迴圈（--mode dry-run/live、--policy auto/firstlight/bc/rule）
├── eval_perception.py   # 感知基準（labels vs sidecar 預測）
├── label_boxes.py       # 滑鼠標框工具（左鍵拖框、右鍵刪、YOLO txt 輸出）
├── train_bc.py          # BC 訓練（⚠️ 需要 data/bc_dataset/）
├── auto_rl_train.py     # 無人值守自博弈 + PPO（⚠️ 需要 models/bc_policy.pt 起點）
├── train_yolo.py / train_card_cnn.py / generate_synth_yolo.py / build_katacr_yolo.py
├── verify_adapter_parity.py   # FirstLight adapter parity（已驗證 pass）
├── import_firstlight_replays.py / auto_harvest_tv.py / finetune_firstlight_tv.py
└── record_dataset.py / extract_firstlight_weights.py / calibrate_roi.py / ...
```

### 2.2 決策資料流（一幀如何變成一個動作）

1. `capture.py` 抓 720×1280 視窗幀。
2. `detector.py` 把幀**裁成 (58,100,662,1032)**（純競技場，對齊 KataCR 訓練構圖）→ YOLO11s（imgsz 640）→ 單位框。
3. `hud_reader.py` 讀手牌（card_cnn）、聖水、畫面狀態、勝負；`hp_reader.py` 讀塔血。
4. `side.py` + `unit_tracker.py`：side 用「牌序先驗 → 河位置」判定並**黏住**；追蹤 8 幀 hold、斷軌重連。
5. `belief_engine.py` 合併成 `GameState`（含牌序、對手聖水估計）。
6. `firstlight_adapter.py` 把 GameState 轉成 FirstLight V4 張量（**parity 0.0 diff 已驗證**）。
7. 模型輸出 (card, x, y) → `tactical_guard.py`（可選）→ `humanizer.py` 生成自然手勢 → `input_driver.py` 注入。
8. spam 防護：落點 y<4.5 拉到 4.5；spawn-miss 後同卡停 8 秒。

---

## 3. 已完成事項（極度詳細）

### 3.1 感知層修復歷程（12 項，含基準數字）

**量測方法**：`scripts/eval_perception.py` 對比「手動標註（`data/perception_labels/*.jsonl`）」vs「sidecar 預測記錄」（`run_live` 每幀寫出），**不要**再用 overlay OCR 反解。

| # | 項目 | 修復 | 基準數字 |
|---|---|---|---|
| 1 | 量測方法 | sidecar 取代 overlay OCR | 消除反解誤差 |
| 2 | 畫面狀態 | 結算畫面（藍托盤消失+粉紅皇冠）判 non_battle | **100%**（18/18 結算不再標 BATTLE） |
| 3 | 手牌卡名 | card_cnn 加 softmax 門檻 0.10 + empty 類別 + 實機槽位重訓 | **98.3%**（790/804） |
| 4 | 手牌 ready | 改看「灰遮罩+倒數扇形+草地+無費用圈空槽」，不靠整槽飽和度 | **100%** |
| 5 | 聖水 | 色條比例（現狀可用） | MAE **0.54** |
| 6 | 塔血 | ROI 收成細血條 (148,187,236,198) + `assets/hp_digits/` 數字模板 OCR | MAE **38.5**、177/177 有讀數、171/177 數字全對 |
| 7 | **裁圖對齊（根因）** | detector 訓練吃 KataCR **568×896 競技場裁圖**，推論吃 720×1280 全螢幕 → 裁圖 (58,100,662,1032) | 巨人 0%→**70% recall / 100% precision** |
| 8 | 巨人 fine-tune | 32 框 / AdamW lr1e-4 / 1 epoch / 凍結前 10 層 | **背答案**：留出幀 70% = 原權重 70%，**不部署**（權重留 runs/giant_ft/once/weights/best.pt） |
| 9 | side 黏住 | side.py：牌序先驗（10s/無硬窗）→ 河位置（y≈18）→ 既有軌黏住不翻 | 同一隻巨人全程單一 side |
| 10 | 勝負判定 | hud_reader 讀「獲勝者/勝利/獲勝/失敗/戰敗」字樣 + 上下位置 | 上一場正確讀成 defeat |
| 11 | 開場 spam | 落點 y<4.5 拉到 4.5；spawn-miss（聖水沒扣）後同卡停 8 秒 | 6 次被拒 → 1 次出牌 |
| 12 | 追蹤 | hold 1→8 幀、斷軌重連、極短假框不計出牌 | 同一隻巨人 6 次 → **1 次**出牌 |

**其餘已修**：CUDA graph replay 失敗 fallback 一般推論（detect ~10ms、decide ~40ms）；單幀時間一致性過濾（net 負，**已回滾**）。

### 3.2 關鍵實驗與結論（勿重做）

1. **裁圖根因**：KataCR 訓練背景 568×896（純競技場），MuMu 720×1280（含名字列+手牌）。裁圖前 0%/0%，裁圖後巨人 100%/65.6%。裁圖為 (58,100,662,1032)，河相對高度 0.480（KataCR 0.508，無法完全對齊——再往上會裁進名字/計時器）。
2. **巨人 fine-tune 背答案**：32 框全訓 → 訓練幀 100%，留出幀 70%（= 原權重）。結論：裁圖已修好巨人，fine-tune 無增益，**加框不是萬靈丹**。
3. **輸入尺寸無效**：640→800/960 小單位 recall 不升（框變多但錯位）。正式維持 640。
4. **Roboflow ClashRoyyaleUnits2 不可用**：480×987 2v2、類名對不上 156 類，已排除。
5. **detector.pt 訓練來源**：`runs/detect/train-2/args.yaml` = yolo11s + `data/yolo_dataset/data.canonical.yaml`（KataCR 轉換，3000 張：2700 train / 300 val，156 類，`cls_remap: true`）。

### 3.3 FirstLight 整合（重要資產）

- 模型：`models/firstlight/{everlight.pt, general.pt, il.pt, hog26.pt, catalog_bundle.pt, manifest.json}`。
- everlight：yes-delay 分支，768 維、20-tick 延遲、delay_aware_legality（`has_20_tick_delay: true`）。
- **parity 已驗證**（`runs/parity/adapter_parity.json`）：觀測 max abs diff **0.0**、legal mask 0 失配、argmax 0 失配、top-k KL **4.3e-9**。
- 決策間隔：每 5 tick（0.25 秒）一次；策略服務為 JSONL（`native_runner.training.v4.serve_policy` 概念，本專案用 `firstlight_policy.py`）。

### 3.4 live 實測結果（首戰，修復前）

- 對手：訓練營皇家訓練師（詹姆士）。結果：**敗**（對面贏；雙方各掉右塔）。
- 出牌 13 次全合法（巨人 7、火槍 2、迷你皮卡/騎士/飛兵/弓箭手各 1）、拆了對方右塔。
- 開場 6 秒連點 6 張（落點 y=0.5 無效被拒）——**已修**。
- 同一隻巨人被記 6 次出牌、side 翻轉——**已修**（現在 1 次、side 正確）。
- 勝負判定當時缺失、把「獲勝者！」誤讀成「獲勝」——**已修**。

### 3.5 資產清單

| 資產 | 位置 | 狀態 |
|---|---|---|
| detector.pt / detector.onnx | `models/`（Nov 29 原權重，19,282,387 bytes） | ✅ 正式使用，**勿覆蓋**（另有保險備份 `C:\Users\USER\cr-pro-agent-insurance\detector.pt`） |
| card_cnn.pt | `models/`（Nov 30 21:30 重訓版） | ✅ |
| FirstLight 4 模型 | `models/firstlight/` | ✅ parity 通過 |
| 手動標註 | `data/perception_labels/{live_b.jsonl, live_c_giant_holdout/, unit_classes.yaml, live_c_sample.txt}` | ✅ 已納入 git（不可重生） |
| 標註工作區 | `data/annotation/{images/, labels/, predefined_classes.txt, selection.json}` | 矛哥布林標註**尚未開始** |
| hp_digits 模板 | `assets/hp_digits/`（有 0,1,1_b,2,4,5,7） | ⚠️ **缺 3/6/8/9** |
| KataCR 資料 | `data/katacr_raw/` + `data/yolo_dataset/` | ✅ 訓練底 |
| 合成資料 | `data/yolo_dataset_synth/` | 未用於現行 detector |
| ⚠️ 缺 | `models/bc_policy.pt`、`models/firstlight/everlight_vision_ppo.pt`、`data/bc_dataset/` | 訓練階段的前置缺口 |

### 3.6 凍結線：external/FirstLight_CR 純 Python 模擬器

- 用途：不依賴 APK 的訓練底層（IL/PPO）。已可跑：`--engine sim` 接 IL/PPO/evaluate。
- 資料驅動卡表 `card_registry.py`：122 卡 = 29 完整 / 90 近似 / 3 未模擬（Mirror/Graveyard/Clone）。
- 回放保真度：手牌 oracle 後 **97.8% 動作接受率、終局 tick 100%、勝負 30%、皇冠 3.3%**——**戰鬥物理仍不準，不可用於訓練**。
- 凍結待辦：① 130 筆英雄技能拒絕（source_entity=0 定位）；② 皇冠差根因（疑似通用結算 + 塔兵投影）；③ 3 張未模擬卡。
- **結論**：這條線暫停，優先主線；只有當主線要「用 sim 練 vision 模型」時再回來。

---

## 4. 目前狀態與開放問題（依優先序）

1. **小單位偵測大缺口**（最大）：矛哥布林 0/6 群、哥布林 0/3、弓箭手 0/2、飛兵 0/2、騎士 2/5、火槍 1/2。框落空地、類名亂跳（矛哥布林常被認成骷髏王/弓箭女王/皮卡）。
2. **矛哥布林標註已批准、未執行**（使用者手動）：12 幀 / ~40 框，8 訓（f000001, f000061, f000094, f000126, f000162, f000211, f000291, f000317；~27 框）/ 4 留出（f000015, f000188, f000446, f000510；~15 框），全敵方 class **140**。用 `scripts/label_boxes.py` 標，疊住看不清的不標。
3. **塔血缺 3/6/8/9 數字模板**：下一場出現時補進 `assets/hp_digits/`。
4. **spam 修復待 live 驗證**（修完後尚未完整實測）。
5. **非巨人 side 未全面驗證**（目前只驗了巨人那隻）。
6. **工作樹未提交**（見 §1.5）。
7. **訓練前置缺口**：`bc_policy.pt`、`everlight_vision_ppo.pt`、`data/bc_dataset/` 都不存在。

---

## 5. 未來規劃（分階段，含驗收標準）

### Phase 0：立即收尾（接手第一步，0.5 天）

- [ ] `git add -A && git commit -m "snapshot: crop/side/winlose/spam/tracking fixes"`（**先做，保護未提交的修復**）。
- [ ] 使用者標完矛哥布林 12 幀 / 40 框（`data/annotation/labels/`）。
- [ ] 塔血 3/6/8/9 模板：下一場對戰出現時補進 `assets/hp_digits/`。

### Phase 1：感知收尾——小單位（1~2 週）

每個小單位重複「標 → fine-tune → 留出驗證」循環，**務必留出驗證集（巨人那次背答案的教訓）**：

1. **矛哥布林（先做）**：40 框 fine-tune → 留出 4 幀驗證 recall/precision。目標 recall >70%。不達標再補框。
2. **騎士、火槍**（部分對上）：各補 20~40 框。
3. **弓箭手、飛兵、哥布林**（0%）：照矛哥布林流程複製。
4. 每輪驗收：留出幀 recall >70% 且 precision >90% 才算該類過關。
5. ⚠️ 若某類 fine-tune 後留出幀無改善 → 停下來，回報（像巨人一樣，可能不是資料問題）。

### Phase 2：決策/執行品質（與 Phase 1 並行）

- [ ] live 驗證 spam 修復（開場不再連點）。
- [ ] 驗收：訓練營**穩定打贏**（連續 3+ 場勝）。
- [ ] 牌序當 ground truth 全面套用（side + 出牌計數已做，檢查其他類別）。

### Phase 3：BC 資料與訓練（1~2 週）

1. `scripts/record_dataset.py` 錄真機對局 → 產 `data/bc_dataset/*.npz`。
2. `scripts/train_bc.py` → 產 `models/bc_policy.pt`。
3. 驗收：`run_live --policy bc` 能跑、比 rule 強。

### Phase 4：RL 訓練——名人堂級（數週~數月，結果不保證）

1. `scripts/auto_rl_train.py`：訓練營/友誼戰無人值守自博弈 + PPO（起點 `models/bc_policy.pt`）。
2. **RTX 4070 現實**：原作者 8 GPU/1,528 併發的規模不可能複製；單卡能跑的併發對局有限，收斂慢。名人堂級是「數週到數月、不保證」的目標。
3. 目標模型：`everlight_vision_ppo`（`run_live` 已預留此選項）。
4. 里程碑階梯：先打贏訓練營 → 打贏 8,000 分訓練師 → 友誼戰打贏真人 → 再談梯。

### Phase 5：部署（真服天梯）——使用者已確認，風險明示

- 技術步驟（中立）：把 Phase 1~4 的感知+決策+執行接上真人對戰流程（進入對戰佇列 → 對戰中迴圈 → 結算）。
- ⚠️ 風險（已多次明示，不再勸）：違反 Supercell ToS、封號風險、影響其他真人玩家。使用者自負。
- 防抓：**見 §6，本文件不提供繞過反作弊/隱蔽/躲偵測的設計。**

---

## 6. 邊界聲明（給新 agent，必須遵守）

1. **不提供**：繞過反作弊、隱蔽程式特徵、躲偵測/防封號的設計、prompt 或程式碼。使用者要求的「全力防抓」這一部分，**請不要嘗試自行補上**；與此相關的需求請停下來問使用者。
2. 既有 `Humanizer`（自然化手勢）是已存在程式碼，保留即可，不在此列。
3. 真人天梯的 ToS/封號/影響他人風險，已明示，由使用者自負；文件照實記錄目標，但不提供降低被偵測風險的手段。

---

## 7. 給 opencode 的執行指令（可直接貼）

```text
你是接手 cr-pro-agent 專案的工程師。先完整閱讀 HANDOFF.md（專案根目錄），再開始工作。
工作原則：
1. 一切修改前先確認工作樹乾淨（先 git commit 未提交的修復）。
2. 不覆蓋 models/detector.pt（正式權重）；實驗權重一律放 runs/ 下。
3. 任何模型/感知契約的變更（ObservationV1/ActionV1、class id、裁圖、ROI），先回報再改。
4. 量測永遠用「留出幀」驗證，禁止用訓練幀報 100% 當結論。
5. 每完成一步回報：做了什麼、數字多少、下一步建議。
6. 防抓/躲偵測相關需求：直接回答「不在範圍」，不要自行實現。

你的第一個任務（按順序）：
A. 檢查 git status，把未提交的修復 commit 起來。
B. 等使用者標完矛哥布林 40 框後，執行 fine-tune（低 LR 一輪，正樣本=矛哥布林 140，負樣本=空場幀），
   用留出的 4 幀（f000015, f000188, f000446, f000510）回報 recall/precision。
C. 若留出 recall >70% 且 precision >90%：部署該權重（備份 detector.pt 到 runs/ 再替換，保險備份不可動）。
   否則回報數字，不要部署，等我判斷。
D. 補塔血 3/6/8/9 模板（等下一場對戰畫面出現這些數字）。
E. live 驗證 spam 修復（開場不再連點 6 次）。
```

---

## 8. 附錄

### 8.1 命令速查（Windows，專案根目錄）

```powershell
# 實機迴圈（dry-run 只辨識；live 才送點擊）
python scripts/run_live.py --window-title "MuMu 視窗名" --mode dry-run --policy firstlight --firstlight-model everlight
python scripts/run_live.py --window-title "MuMu 視窗名" --mode live --policy firstlight --firstlight-model everlight

# 感知基準
python scripts/eval_perception.py

# 滑鼠標框工具
py -3.12 scripts/label_boxes.py

# FirstLight adapter parity
python scripts/verify_adapter_parity.py

# 測試
python -m pytest tests -q
```

### 8.2 關鍵 class id（`data/yolo_dataset/data.yaml`，156 類，勿重排）

| 卡 | ally | enemy |
|---|---|---|
| giant | 10 | 78 |
| knight | 20 | 100 |
| musketeer | 23 | 116 |
| archers | （無 ally） | 34 |
| minions | （無 ally） | 111 |
| mini_pekka | （無 ally） | 110 |
| spear_goblins | 28 | **140** |
| goblins | 14 | 86 |
| hog_rider | 16 | 92 |
| baby_dragon | 3 | 37 |

（進化類拼法不一致：data.yaml `_evo` 後綴 vs 權重 `evo_` 前綴，索引不偏移；本批不標進化類。）

### 8.3 競技場座標

- 畫面 720×1280；detector 裁圖 **(58,100,662,1032)**；河在畫面 y≈560 = 競技場 y≈18。
- 校正原點：我方左下（ally 在下半場、enemy 在上半場）。
- 出牌合法區：競技場 y ≥ 4.5（更低=國王塔後方無效區）。

### 8.4 歷史決策（避免重蹈覆轍）

- 巨人 fine-tune 背答案 → 永遠留出驗證。
- 單幀過濾 net 負 → 已回滾，別再上。
- 輸入尺寸 800/960 無效 → 維持 640。
- Roboflow/KataCR 以外的外部資料集不可用。
- 裁圖對齊是「全域修復」，不是只修巨人——換競技場不用重新截圖（只換背景，座標通用）；只有新單位（KataCR 沒有）才需補框。
