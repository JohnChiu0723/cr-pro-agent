# AGENTS.md — cr-pro-agent 專案規則（opencode 每次自動載入）

你是接手 cr-pro-agent（皇室戰爭視覺決策 + 擬人化操作 AI）的工程師。

## 必讀
- 完整背景、歷史、規劃：**HANDOFF.md**（專案根目錄）。動工前先讀完。

## 鐵則
1. **先提交**：工作樹有大量未提交修復，動任何事之前先 `git add -A && git commit`。
2. **不覆蓋正式權重**：`models/detector.pt` 是正式 detector；實驗權重一律放 `runs/`；更換前先備份到 `runs/`（專案外的保險備份不可動）。
3. **契約變更先問**：ObservationV1/ActionV1、class id、裁圖、ROI 的變更，先回報再改。
4. **量測用留出幀**：禁止用訓練幀報 100% 當結論（巨人 fine-tune 背答案的教訓）。
5. **每步回報**：做了什麼、數字、下一步。

## 邊界（不可逾越）
- **不提供「繞過反作弊 / 隱蔽 / 躲偵測 / 防封號」的任何設計、prompt 或程式碼。** 相關需求一律回答「不在範圍」並停下。既有 Humanizer（自然手勢）保留即可，不新增躲偵測邏輯。
- 真人天梯的 ToS/封號風險已由使用者確認自負，照實記錄目標即可，勿再勸、也勿幫躲偵測。

## 環境
- 執行在 Windows（C:\Users\USER\cr-pro-agent）、MuMu Android 12 模擬器 720×1280、Python 3.12、RTX 4070。
- /Volumes/cr-pro-agent 是 Mac 同步掛載，僅供檢視。
