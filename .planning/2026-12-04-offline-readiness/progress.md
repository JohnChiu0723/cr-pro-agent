# 執行記錄

## 2026-12-04

- 工作樹原本乾淨（僅 .DS_Store，未動）；無需 commit。
- Phase 1：建 manifest.jsonl（9 筆）、probe_baseline.py → baseline_output.jsonl。
- Phase 2：candidate/settle_candidate.py + run_acceptance.py（6/6）+ test_settle_candidate.py（8 通過）；
  既有 test_ending/test_screen_guard 23 passed，零回歸。
- Phase 2 修訂（依回饋）：候選改為「數皇冠」——色帶只辨認版面/隊伍，金皇冠模板數皇冠，
  紅列 vs 藍列不等才報勝負；加反例測試（無皇冠純色帶 → non_battle）；全專案搜尋無真實勝局。
- Phase 3：重跑 validate.py 複現 tower_ocr_holdout 結果 → 封存。
- Phase 4：probe_stall.py + probe_frames.py → 最後 PLAY t=97.269、478 幀 WAIT、433 幀滿水＋合法候選 → 無法歸因。
- Phase 5：report.md；git diff --check 乾淨；受保護檔案未動。

## 測試結果

| 命令 | 退出碼 | 結果 |
|---|---|---|
| run_acceptance.py | 0 | 6/6 結算相符 |
| test_settle_candidate.py | 0 | 8 passed（含反例） |
| pytest test_ending test_screen_guard | 0 | 23 passed |
| tower_ocr_holdout/validate.py | 0 | 複現既有結果（封存） |

## 錯誤

| Error | Attempt | Resolution |
|-------|---------|------------|
| PowerShell 不認 && | 1 | 改用 `;` |
| console cp950 無法編碼 ≥/中文 | 1 | `sys.stdout.reconfigure(encoding="utf-8")` |
| hsv_channels 吃 2D block | 1 | 不 reshape，直接傳 3D block |

## 2026-12-04_2（收尾勝負判讀，把候選做成正式修復）

- 假勝重現：e000002 遮 `image[165:319,92:445]=0`，v1 誤回 victory，v2 回 None。
- 修法：每列三槽三態分類（crown/unclear/empty），遮擋與模板載入失敗都算 unclear 不當空墊；
  只有完整結算＋兩列確認＋不等才報勝負；移除舊 OCR 補勝負。
- 補遮擋反例（灰 128、棕 (120,70,20)）：改用「均勻性」取代「近黑/無彩度」，
  平坦像素比例 ≥0.70 判遮擋（顏色無關）；黑/灰/棕皆判 unclear。
- 驗證：run_acceptance 6/6、test_settle_candidate 16 passed（exit 0）、compare_v1_v2 黑/灰/棕對照。
- 全專案掃描（9 資料夾）：0 個完整結算；overlay/ending 僅 e000001 動畫 + e000002 敗。
  缺真實勝局＋獨立敗局留出。正式 ROI/模板獲有條件核准，未合併。
- capture_holdout.py 改 WindowCaptureSource（PrintWindow/mss，不需 adb）；大廳試抓 720×1280、
  Luna 確認是皇室戰爭主畫面、無桌面、無 overlay → 擷取就緒。
- 留出樣本：勝利（藍3/紅1）＋敗局（藍0/紅3）由使用者停在結算畫面、我唯讀擷取＋Luna 目視確認，
  run_holdout_acceptance 2/2（未調參）。
- 正式路徑接入 hud_reader.py：數皇冠取代舊 OCR（read_match_outcome 移除）；保留 Engine 非戰鬥保護；
  新增 tests/test_settlement.py 整合測試；回歸 202 passed（扣 2 個既有 GPU 計時 flaky）；commit ae8045c。

## 測試結果（2026-12-04_2）

| 命令 | 退出碼 | 結果 |
|---|---|---|
| run_acceptance.py (v2 候選) | 0 | 6/6 相符 |
| test_settle_candidate.py (v2) | 0 | 16 passed |
| compare_v1_v2.py | 0 | 黑/灰/棕假勝重現＋修好對照 |
| scan_all_settlements.py | 0 | 9 資料夾 0 完整結算 |
| capture_holdout.py --test | 0 | 720×1280 大廳，Luna 確認無桌面 |
| run_holdout_acceptance.py | 0 | 2/2（勝利＋敗局留出） |
| run_formal_acceptance.py | 0 | 11 例全對（6 原例＋2 留出＋3 反例） |
| pytest test_ending test_screen_guard | 0 | 23 passed |
| pytest test_settlement.py | 0 | 7 passed |
| pytest tests（扣 2 flaky） | 0 | 202 passed |
