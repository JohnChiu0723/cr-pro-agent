# 路線 B：殘缺視覺 PPO

離線自我博弈的程式只放在這個目錄。`src/cr_agent/` 不 import 這裡，也不 import `native_runner`。練完的權重是標準 V4 `state_dict`，實機用 `FirstLightPolicy` 載入。

## 1. 先看這台機器缺什麼

在 `cr-pro-agent` 根目錄：

```powershell
py -3.12 training/vision_ppo/check_sandbox_env.py
```

`MISSING` 就是還沒就緒的項目。高速引擎要有 yes-delay 樹、`everlight.pt`、CUDA、獨立模擬器的 ADB，以及已經建好的離線 APK。JDK、NDK、build-tools、MuMu 路徑寫在 yes-delay 的 `.env`。

## 2. 用獨立實例啟動離線引擎

不要用正在跑實戰迴圈的那台模擬器。yes-delay 工作樹裡：

```powershell
./native_runner/start_offline.ps1
```

這台實例只負責 20 Hz 的離線對戰。實機感知仍走 `scripts/run_live.py`，兩者不要共用同一個 ADB 裝置。

## 3. 訓練

熱啟動固定是 `models/firstlight/everlight.pt`。對手池包含凍結的 `everlight.pt`、`hog26.pt`、`general.pt`，以及訓練中寫進 `runs/vision_ppo/league/` 的歷史快照。`--kl-coef` 從初始值線性退火到 0。

Actor 吃的是退化後的觀測：沒曝光的對手手牌改成 Unknown、對手聖水用區間中位數再加 ±0.35、單位有漏框與座標／血量雜訊。上帝視角只進訓練期的價值頭，匯出時丟掉。20 tick 的出牌延遲留在環境裡，在途倒數欄清成 0。

```powershell
py -3.12 training/vision_ppo/train_vision_ppo.py --self-check
py -3.12 training/vision_ppo/train_vision_ppo.py --updates 20 --kl-coef 0.05 --kl-anneal-steps 1000 --export-every 10
```

環境沒就緒時，更新會停住，不會從隨機權重開練，也不會覆寫 `everlight.pt`。

## 4. 接回實機

匯出檔是 `models/firstlight/everlight_vision_ppo.pt`，`manifest.json` 會多一筆 `everlight_vision_ppo`。

```powershell
py -3.12 scripts/run_live.py --window-title "模擬器標題" --policy firstlight --firstlight-model everlight_vision_ppo
```

`--policy firstlight` 預設是純模型：網路的 `(kind, card_slot, target_x, target_y)` 直接進 Humanizer。要舊的斬殺與吸點才加 `--use-tactical-guard`。
