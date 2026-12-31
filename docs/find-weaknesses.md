# 自動找弱點：現況（2027-01-01）

已用 12/31 的 120 場真實紀錄驗過：勝負 120 場全部和 `matches.jsonl` 一致，抽 8 場對錄影。抓到三處算錯並修好（`tests/test_weakness_events.py`）：
血條被特效蓋住當成掉血、十字弩和迫擊砲的射程、放出來的兵算到別張牌。修之前算的塔血數字不能拿來比。

還粗略的地方：塔血是照塔邊的敵人平分；野蠻人約一成是別的牌放出來的；「有關」不是「造成」。

- `scripts/weakness_events.py`：從一場紀錄抽出每一項有沒有出現。
- `scripts/find_weaknesses.py`：算少贏多少、有多確定，寫出弱點表。
- `configs/weakness_tried.json`：每個弱點試過什麼。

第一批實機（在 Windows 主機的實機工作區跑）：

    py -3.12 scripts/find_weaknesses.py --last 120

模擬考試：

    py -3.12 scripts/find_weaknesses.py --sim <arena.py 或 exam.py 的報告.json>

結果在 `runs/weakness/weaknesses.md` 和 `.json`；模擬的是 `weaknesses-sim`。

## 未完成
1. 兩路進攻、花光聖水兩項還沒逐一對錄影。
2. 還沒接進中途考試。實機每 20 場會自動算，結果在 `runs/weakness/live/`。
3. 模擬報告沒有逐次紀錄，防守、進攻、法術等項目量不到；要補記的欄位列在輸出最後一節。
