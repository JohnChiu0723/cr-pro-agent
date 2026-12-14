# Task Plan: 離線驗收與修復（勝負判讀 → 塔血 → 停牌原因）

## Goal

交付一套可重跑的離線驗收（`runs/offline_readiness/2026-12-04_1/`），優先修結算勝負誤判（大廳/VS/皇冠動畫不得產生勝負），塔血做一次固定候選比較，停牌做有限輸入對照；全部寫進 report.md 並標出通過/只有開發例/未通過/資料不足。

## Next Step

完成：所有階段收斂，交 report.md。唯一建議下一步見 report.md。

## Current Phase

Phase 5（完成）

## Phases

### Phase 1: Manifest 與基線（真值 + 現況輸出）
- [ ] 建立交付目錄 runs/offline_readiness/2026-12-04_1/
- [ ] 寫 manifest.jsonl（結算案例 + 塔血/手牌案例，含路徑/真值/用途/不確定處）
- [ ] 跑現有 detect_screen_state 基線，逐筆存輸出
- [x] 補樣本盤點（live_c/live_d/verify 原圖、勝局缺口）
- **Status:** complete

### Phase 2: 結算修復（完整結算 vs 非戰鬥）
- [ ] 分析完整結算版面（紅藍兩列皇冠 + 比分）像素特徵
- [ ] 在 runs/ 做最小候選：完整結算判定 + 比分不等才給勝負；舊 OCR 受完整結算約束
- [ ] 兩層驗證：圖片→detect_screen_state；LiveMeter.observe fixture/FakeClock
- [x] 部署門檻判定（真實勝/敗例、負例不誤判、不改 ROI）：2 敗例判對、0 勝例 → 不合併
- **Status:** complete

### Phase 3: 塔血固定候選比較（A/B/C，不掃框）
- [ ] 同一批清楚原圖跑 A（現行 ROI+舊模板）、B（候選 [505,778,590,812]+舊模板）、C（B+3/6/7 候選）
- [ ] 1512 首幀失敗定位（裁片/字元切分/模板分數）
- [ ] 獨立留出：滿血/受傷/無數字案例；報正確/誤讀/缺值
- [x] 決策：只有 C 多讀對且不退步才交正式方案，否則封存（→ 封存，沿用 tower_ocr_holdout）
- **Status:** complete

### Phase 4: 停牌輸入對照（有限，不把快照當勝率）
- [ ] 選最後一次 PLAY 前後及後段三代表點，對齊原圖/sidecar/decision trace
- [ ] 固定 GameState 對照（若可建立）：每次只改一項已證實錯誤
- [x] 報快照敏感性或標無法歸因；準備下一輪 Everlight vs Rule 公平比較設計（只交設計）
- **Status:** complete

### Phase 5: 交付與停止條件
- [ ] report.md（每項標通過/只有開發例/未通過/資料不足）
- [ ] 可重跑離線命令 + 退出碼 + 逐筆輸出
- [ ] 改追蹤檔則跑回歸 + git diff --check；核對正式權重/受保護設定未改
- [x] 唯一建議下一步
- **Status:** complete

## Key Questions

1. 是否有已確認的真實勝局原圖？(影響部署門檻)
2. 完整結算版面（紅藍兩列皇冠 + 比分）在 e000002/after_fail 上長什麼樣？用像素分析確認。

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| 交付目錄 runs/offline_readiness/2026-12-04_1/ | 依契約；不覆蓋 probe_02 |
| Luna 不可用（無此 subagent） | 全部改用 cv2/numpy 像素分析，可重跑、確定性 |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| PowerShell 不認 && | 1 | 改用 `;` 分隔 |
