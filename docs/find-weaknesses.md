# 自動找弱點：現況（2026-12-31）

只寫好程式，**還沒寫測試，也沒用真實紀錄驗過**。驗過之前，表上的數字不能拿來決定補什麼。

- `scripts/weakness_events.py`：從一場紀錄抽出每一項有沒有出現。
- `scripts/find_weaknesses.py`：算少贏多少、有多確定，寫出弱點表。
- `configs/weakness_tried.json`：每個弱點試過什麼。

第一批實機（在 Windows 主機的實機工作區跑）：

    py -3.12 scripts/find_weaknesses.py --last 120

模擬考試：

    py -3.12 scripts/find_weaknesses.py --sim <arena.py 或 exam.py 的報告.json>

結果在 `runs/weakness/weaknesses.md` 和 `.json`；模擬的是 `weaknesses-sim`。

## 未完成
1. 用 `run_live.py` 真正的寫檔函式產生假對局，寫 `tests/test_find_weaknesses.py`。
2. 用真實的 120 場跑一次，挑 5 場對錄影，核對塔血原因、主攻手傷害、兩路進攻。
3. 核對勝負場數和 `matches.jsonl` 一致。
4. 還沒接進每 20 場自動跑，也沒接進中途考試。
5. 模擬報告沒有逐次紀錄，防守、進攻、法術等項目量不到；要補記的欄位列在輸出最後一節。
