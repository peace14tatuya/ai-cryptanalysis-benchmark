# スペースの有無による比較実験（2026-12）

論文の「Enigma の識別精度が97%を超えた」という結果が、暗号化されないスペースの漏れで説明できるかを確かめた実験です。
結果の表と読み取れることは [README の「確認実験」](../../README.md#スペースによる情報の漏れの確認実験) にあります。

## 実行したコマンド

```bash
COMMON="--models Attn_Seq2Seq Transformer --train-samples 8000 --test-samples 1000 --epochs 10 --disc-samples 1000"
python -m cryptobench --ciphers Vigenere Enigma_1 Enigma_3 $COMMON --output-dir abl_spaces
python -m cryptobench --ciphers Vigenere Enigma_1 Enigma_3 SimpleRSA $COMMON --no-spaces --output-dir abl_no_spaces
```

- 環境：TensorFlow 2.22（CPU）、Python 3.13、シード42、1回だけ
- `runs_spaces.csv`：スペースあり（v1 と同じ条件）
- `runs_no_spaces.csv`：スペースなし

この実験のあとで、比較用の「e だけ答える」文字正解率（`majority_baseline_char`）を結果ファイルに足したため、
この2つのCSVにはその列がありません。同じ条件で別に計算した値はスペースありで12.5%、スペースなしで13.4%です。
