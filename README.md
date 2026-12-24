# COVID-19 疫苗反對推文的多標籤分類

自然語言處理課程作業：判斷一則反對 COVID-19 疫苗的推文提到了哪些理由。每則推文可以同時屬於多個標籤，共 12 類，以 Macro-F1 評分。

標籤：`ineffective`、`unnecessary`、`pharma`、`rushed`、`side-effect`、`mandatory`、`country`、`ingredients`、`political`、`none`、`conspiracy`、`religious`。

## 結果

驗證集（987 則）上的 Macro-F1：

| 模型 | 固定閾值 0.5 | 每個標籤各自調整閾值 |
|---|---:|---:|
| BiLSTM + Multi-Head Attention | 0.4407 | 0.4591 |
| CT-BERT v2 + ASL | 0.6624 | 0.7209 |

調整閾值用的就是同一份驗證集，所以右欄偏樂觀；比較模型時請看左欄。

資料很不平衡：`side-effect` 佔訓練集 38.28%，`religious` 只有 0.65%。處理方式是正樣本加權、Asymmetric Loss 和逐標籤調整閾值。方法與消融實驗見 [HW1_112550043.md](HW1_112550043.md)。

## 使用方式

```bash
pip install -r requirements.txt
```

前處理、訓練、推論都在 `HW1_112550043.py`。前處理結果和一個訓練好的 BiLSTM 已經放在 repo 裡，可以直接試跑：

```bash
# 重新評估附上的 BiLSTM
python HW1_112550043.py metrics \
  --checkpoint artifacts/formal_bilstm/best_model.pt \
  --threshold-file artifacts/formal_bilstm/thresholds.json

# 產生提交檔
python HW1_112550043.py predict \
  --checkpoint artifacts/formal_bilstm/best_model.pt \
  --threshold-file artifacts/formal_bilstm/thresholds.json \
  --output-file submission.csv
```

從頭開始：

```bash
python HW1_112550043.py preprocess --strict-label-order
python HW1_112550043.py train --model-type bilstm --output-dir artifacts/my_bilstm
```

CT-BERT 需要 GPU，完整參數見 [README_BERT.md](README_BERT.md)。它的 checkpoint 太大，沒有放進 repo。

`LLM.py` 是另外的實驗，用 Gemini 或 Grok API 直接分類，需要自己的 API key。

## 檔案

| 路徑 | 內容 |
|---|---|
| `HW1_112550043.py` | 完整流程，子指令 `preprocess`、`train`、`predict`、`metrics` |
| `LLM.py` | LLM API 分類實驗 |
| `train.json`、`val.json`、`test.json` | 原始資料（6,956 / 987 / 1,976 則） |
| `preprocessed/` | 前處理後的 CSV 與統計 |
| `artifacts/` | BiLSTM 的 checkpoint 與訓練紀錄 |

| 文件 | 內容 |
|---|---|
| [HW1_112550043.md](HW1_112550043.md) | 作業報告 |
| [README_PREPROCESSING.md](README_PREPROCESSING.md) | 資料前處理 |
| [README_LSTM.md](README_LSTM.md) | BiLSTM 訓練 |
| [README_BERT.md](README_BERT.md) | CT-BERT 訓練 |
| [FINAL_TRAINING_LOG_2026-03-30.md](FINAL_TRAINING_LOG_2026-03-30.md) | 最終訓練紀錄（內含的 `train.py`、`predict.py` 指令是整併前的寫法） |
