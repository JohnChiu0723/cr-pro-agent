# FirstLight Parquet 重播

Hugging Face 資料集 [VanguardX101/IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay) 有 252,238 場、17,836,160 個動作。下載時保留 `replays/` 與 `actions/` 兩個子目錄，放到這個資料夾（或任意 `--input-dir`）：

```text
huggingface-cli download VanguardX101/IL_Replay --repo-type dataset --local-dir data/firstlight_parquet
```

轉成與 `scripts/train_bc.py`、TV Royale `tv_*.npz` 相同的特徵分片：

```text
py -3.12 scripts/import_firstlight_replays.py --input-dir data/firstlight_parquet --output-dir data/bc_dataset --require-card hog_rider --max-matches 100 --stride 4
```

`--require-card` 可重複。`--stride` 只稀釋沒有出牌的 `wait` 幀，出牌幀會全部留下。產出的 `fl_*.npz` 可與 `tv_*.npz` 放在同一個 `data/bc_dataset` 裡一起訓練。
