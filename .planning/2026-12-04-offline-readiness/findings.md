# 關鍵發現

## 結算（Phase 2）

- 現有 `is_settlement_screen` 在實務上恆回 False（tray_blue 門檻 4000 對完整結算的 10474 過低），
  真正產生勝負的是 `detect_screen_state` 裡**未受約束的 `read_match_outcome`**——任何 non_battle 畫面都會跑 OCR。
- 完整結算版面結構（像素實測）：
  - 上段色帶 y320–420、上列皇冠 y150–330；下段色帶 y640–800、下列皇冠 y550–700。
  - 皇冠圖示是**金皇冠**（遊戲固定 sprite），色帶（紅=敵/藍=我）只辨認版面與隊伍方向，不單獨決定勝負。
  - 大廳上下帶都同時含藍+紅（左右分半）；VS 下藍上無紅；皇冠動畫中段單皇冠無下藍帶。
- 皇冠數 = 金皇冠模板（crown_template.png，灰階）在皇冠列做 TM_CCOEFF_NORMED 局部極大，門檻 0.80。
  實測：e000002 紅2/藍1 → defeat；after_fail 紅1/藍0 → defeat；無皇冠純色帶 0==0 → unknown。
- 勝負 = 紅列皇冠數 vs 藍列皇冠數（不等才報）；不假設勝方在上排。
- 全專案搜尋**無真實勝局結算原圖**（ending 目錄、檔名、metrics 尾幀、raw/overlay 抽樣掃描均無）。
- 候選需新增正式 ROI（皇冠列 ×2、色帶 ×2）+ 皇冠模板資產 → 屬契約變更，不合併。

## 塔血（Phase 3，沿用 tower_ocr_holdout）

- 我方塔數字在血條**下方**（y≈798–812），現行 `digit_band_roi` 只取上方 → 結構性切不到。
- 1512 失敗在**模板匹配**步（glyph「1」0.455 < 0.50），非裁片／字元切分。
- C 的候選「6」模板過擬合（自開發幀 637 抽），留出 882→662 誤讀。

## 停牌（Phase 4）

- raw fNNNNNN ≈ decision frame NNNNNN（f000592 slot2=rage 與 decision frame 592 slot2=rage 對齊驗證）。
- 最後 PLAY frame 592 / t=97.269；後 478 battle 幀全 WAIT，433 幀近滿水＋合法候選。
- 停牌期兩項已證實錯誤都存在：slot2 arrows→rage、ally_right 3052(真值 637)。
- 無法歸因：模型在 4 張 ready＋4 合法候選＋滿水下仍 WAIT，屬策略決策；無 sidecar 的 units/towers/opponent 循環記憶，不能重建固定 GameState 做受控對照。
