# YOLO 資料集

把對戰畫面標成 Ultralytics / Roboflow 用的 `data.yaml`。KataCR 那種「一類一張卡」的匯出也可以，只要類別名稱對得上 `configs/cards.yaml`。

`scripts/train_yolo.py` 會用 `resolve_card_name` 檢查每個類別：

- `ally_`、`enemy_` 前綴會拿掉，敵我靠偵測框的前綴，不另建卡名。
- `evo_` 前綴或 `_evo` 後綴代表進化型，對回原卡。
- `log` 會收成 `the_log`，`skellies` 會收成 `skeletons`。

目錄：

```
data/yolo_dataset/
  data.yaml
  images/train/
  images/val/
  labels/train/
  labels/val/
```

`data.yaml` 例：

```yaml
path: data/yolo_dataset
train: images/train
val: images/val
names:
  0: hog_rider
  1: enemy_musketeer
  2: ally_skeletons_evo
  3: log
```

標註是 YOLO 正規化的 `class cx cy w h`，一行一個框。圖放進 `images/`，同名 txt 放進 `labels/`。

訓練（RTX 4070，`device=0`）：

```
py -3.12 scripts/train_yolo.py --epochs 50 --batch 16 --imgsz 640
```

缺少套件時腳本會印安裝指令，不會自己開始訓練。匯出的 FP16 引擎寫到 `models/detector.engine`。
