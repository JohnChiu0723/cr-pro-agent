# 交接（2026-12-27）

舊版在 [docs/HANDOFF-2026-12-01.md](docs/HANDOFF-2026-12-01.md)，只當歷史。規則看 [AGENTS.md](AGENTS.md)。`runs/`、模型和錄影不進 Git，只在 Windows 主機。

## 目標
讓 AI 在模擬器裡高速對打、自己學會出牌，再用 MuMu 打天梯驗證。不寫死什麼時候該出什麼牌，也不給特定牌加分。

## 現況
- 牌組：野豬騎士、骷髏兵、加農砲、電擊、火球、閃電精靈、火槍手、女武神。
- 現用的決策模型：重練版 `runs/crforge/deck_hog/ppo_v4/block-5.pt`。模擬大考比第四段多贏 8.0 ±5.4 個百分點（帶實機誤差，350 組），沒有誤差時 +1.3 ±3.7（700 組）。改了三件事：看得到飛行中的法術、照實機量到的誤差練、建築要整塊 3×3 可放。實機要開 `--full-view`，不給塔的等級。**實機 60 場還沒打完。**
- 上一版：第四段 `runs/crforge/deck_hog/ppo_v3/block-4.pt`，實機 60 場 25 勝 35 敗。
- 實機偵測模型：`runs/detector_real/detector_v5.pt`。`models/detector.pt` 是舊的正式權重，不可覆蓋。

## 程式在哪裡
| 部分 | 位置 |
|---|---|
| 訓練 | `training/crforge_rl/train_ppo.py`、`rollout.py` |
| 分段大考 | `training/crforge_rl/arena.py --staged` |
| 只當成績單的考卷 | `training/crforge_rl/exam.py`，裡面的對手不可拿來訓練 |
| 模擬實機誤差 | `training/crforge_rl/vision_noise.py`、`live_conditions.py` |
| 實機連打 | `scripts/auto_battle.py`、`run_live.py`、`src/cr_agent/loop/engine.py` |
| 手牌讀取檢查 | `scripts/check_hand_reading.py` |

- 主線分支 `claude/project-thread-ko6841`；實機程式較新的修正在 `claude/project-thread-9kx8kq`，還沒全部合併。
- 訓練存檔 `latest.pt` 可以用原設定加 `--resume` 接著練，輪數和優化器都會接上。等一輪存好再停，練好的輪數不會少。

## 已知問題
- 出野豬的時機比訓練起點更不像真人（0.67 對 0.80，±0.02），落點反而更像。還不能說這是輸球原因。數字在 `runs/verify/human_gap_20261227.md`。
- 火球實機約 90% 的時間在手上，60 場只出 34 次，原因未明。
- 第四段輸的 35 場有 29 場是我方先掉塔；其中 5 場是領先一座塔後停手，又被追回。
- 偵測還認不好英雄牌、進化牌、敵方飛行中的火球和箭雨；自己的牌在手時約 0.3% 讀不到，不是問題。

## 接下來
1. 重練版實機先 3 場確認正常，再打滿 60 場；判定線在 `runs/verify/live60_standard_ppo_v4.md`（37 勝以上可能變強，23 勝以下停下來查）。
2. 下一次訓練先查「領先一座塔後不出牌」在模擬裡是不是真的吃虧：是就先練這種局面，不是就把 20% 的練習對手換成巨人版。再不行才試真人示範。一次只改一樣，標準在 `runs/verify/retrain_standard_20261227.md`。
3. 訓練、考試、實機開跑前自動核對設定，實機每場打完檢查停打條件。
4. 重練偵測模型。新偵測和新決策模型不同時換上。
