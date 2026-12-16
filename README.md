# AI vs. Cryptography Benchmark (v2)

[![CI](https://github.com/<your-account>/ai-cryptanalysis-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-account>/ai-cryptanalysis-benchmark/actions/workflows/ci.yml)

ニューラルネットワークは、暗号文だけを見て平文を当てられるようになるのか。
古典暗号から現代暗号（簡易RSA）まで6種類の暗号と、4種類のモデルを組み合わせて調べるベンチマークです。

国際会議 CoDIT 2026 で発表した論文
**"Exploring the Limits of AI Cryptanalysis with Semantic Discrimination Evaluation: From Enigma to RSA"**
（[DOI: 10.1109/CoDIT70676.2026.11630745](https://doi.org/10.1109/CoDIT70676.2026.11630745)）の研究時の実装（v1）を、
**再現できること・検証できること**を目標に作り直したものです。

> **注意**
> - v1 は整理前のコードのため、このリポジトリには含めていません。v1 にあった問題点と、v2 での直し方は下にまとめています。
> - v2 は v1 の不具合を直しているため、**v2 の数値は論文の数値と一致しません**。論文の規模での再計測は今後の課題です。
> - v1 の設定（サンプル数など）は、論文本文の記述と一部異なります。v2 は v1 の設定をもとにしています。

## 何を調べるのか

| 暗号 | 鍵 | 性質 |
|---|---|---|
| SimpleSubstitution（単一換字） | 全サンプル共通で固定 | 1文字→1文字の固定の対応 |
| Vigenere | 全サンプル共通で固定（`lemon`） | 位置によってずらす量が変わる |
| Enigma_1 / 2 / 3 | **サンプルごとにランダム**（ローターの初期位置） | 1文字ごとに対応表が変わる |
| SimpleRSA | 公開鍵は固定、**1文字ごとに乱数パディング** | 同じ文字でも毎回ちがう暗号文になる |

モデルは Seq2Seq（LSTM）、Attention 付き Seq2Seq、CNN、Transformer の4つです。

評価指標は2つあります。

- **文字正解率**：平文の文字をどれだけ当てられたか（スペースは暗号化しないので数えない）。
- **識別精度**：「本物の平文」と「ランダムに選んだ別の平文」のどちらがこの暗号文に合うかを、モデルの確信度で当てられた割合。偶然なら50%。

## 使い方

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 動作確認（数十秒）
python -m cryptobench --quick

# 暗号やモデルを選んで実行
python -m cryptobench --ciphers Vigenere Enigma_1 --models CNN Transformer

# シードを変えて3回実行（平均 ± 標準偏差）
python -m cryptobench --runs 3

# 平文からスペースを取り除いて実行（スペースの位置から情報が漏れない条件）
python -m cryptobench --no-spaces
```

結果は `results/` に出力されます。

- `runs.csv`：1回の実行ごとの結果（シード、エポック数、学習時間も含む）
  - `majority_baseline_char`：比較用の「どこでも一番多い文字（e）と答えるモデル」の文字正解率（約13%）。
    モデルの文字正解率がこれを超えていなければ、暗号を解いているとは言えない。
  - `space_baseline_disc`：比較用の「スペースの位置を写すだけで何も復号しないモデル」の識別精度。
    モデルの識別精度がこれを超えていなければ、スペースの漏れ以上のことは学べていない。
- `summary.csv`：暗号×モデルごとの平均・標準偏差
- `char_accuracy.png`、`disc_accuracy.png`：グラフ

主なオプション：`--train-samples`、`--test-samples`、`--epochs`、`--runs`、`--seed`、`--no-spaces`、`--deterministic`（TensorFlow の計算も決定的にする。遅くなる）。

## v1（研究時の実装）の問題点と、v2 での修正

暗号・鍵・モデルの構造・評価指標は v1 と同じにして、**不具合の修正と再現性の改善**を行いました。詳しくは [CHANGELOG.md](CHANGELOG.md) にあります。

| v1 の問題 | v2 での対応 |
|---|---|
| 簡易RSAの暗号文で「0」の桁が空文字になって消え、**鍵を持っていても復号できない**ブロックがあった（約35%） | 28進数7桁の固定長で表し、桁を1つも消さない。復号できることをテストで確認 |
| EarlyStopping の判断に**テストデータ**を使っていた（データリーク） | 訓練データの10%を検証データに分け、テストデータは最後の評価だけに使う |
| 乱数のシードを固定しておらず、**実行のたびに結果が変わった** | サンプルごとに `(seed, 用途, 番号)` から乱数を決める。同じシードなら同じ結果になることを確認 |
| Transformer の位置埋め込みが**学習されていなかった**（Keras 3 で確認） | 学習される層 `PositionEmbedding` にした。テストで確認 |
| 暗号化の失敗を `except: return None` で黙って捨てていた | 並列処理をやめ、エラーはそのまま表に出す |
| 実行は1回だけで、エラーバーに意味がなかった | `--runs` で複数回実行し、平均 ± 標準偏差を出す |
| モデルごとに別のデータを作っていた | 暗号ごとにデータを1回だけ作り、4モデルを同じデータで比べる |
| 何も復号しないモデルとの比較がなかった | 比較用モデル2つの成績を毎回記録する（上の `runs.csv` の説明） |
| 1ファイル449行に全処理が入っていた | 暗号・データ・モデル・評価・実行に分けたパッケージにした |

## 確認実験：スペースによる情報の漏れ

v1 と論文の実験では、**スペースを暗号化していません**。そのため、暗号文を見ればスペースの位置（単語の長さ）がわかります。
識別タスクの「偽物」は別の英文なので、スペースの位置が本物とは違います。

実際に、**スペースの位置を写すだけで何も復号しないモデル**でも、換字・ヴィジュネル・エニグマの識別精度は100%になりました
（テスト `test_space_positions_alone_give_high_discrimination`）。
論文で Enigma の識別精度が97%を超えたことは、「英語の意味を理解した」ことの証拠にはならず、この漏れで説明できてしまいます。

そこで `--no-spaces` を追加し、スペースあり（v1 と同じ）となしの2条件で比べました。
訓練8,000件・10エポック・1回だけの中規模の実験なので、参考値です（条件と生データは [`experiments/space_ablation/`](experiments/space_ablation/)）。

| 暗号 | 条件 | Transformer 文字正解率 | Transformer 識別精度 | 比較用：e だけ答える（文字正解率） | 比較用：スペースを写すだけ（識別精度） |
|---|---|---|---|---|---|
| Vigenere | スペースあり | 46.3% | 100% | 12.5% | 100% |
| Vigenere | スペースなし | 94.6% | 100% | 13.4% | 46.9% |
| Enigma_1 | スペースあり | 13.7% | 100% | 12.5% | 100% |
| Enigma_1 | スペースなし | 11.5% | 55.7% | 13.4% | 46.9% |
| Enigma_3 | スペースあり | 11.9% | 100% | 12.5% | 100% |
| Enigma_3 | スペースなし | 11.0% | 48.9% | 13.4% | 46.9% |
| SimpleRSA | スペースなし | 7.8% | 48.2% | 13.4% | （使えない） |

読み取れること：

- **Enigma の識別精度は、スペースを取り除くと100%から偶然（約50%）に下がった。** この規模では、Enigma から平文の情報を取り出せているとは言えない。
- Enigma の文字正解率（11〜14%）は、「どこでも e と答える」比較用モデルとほぼ同じで、復号できていない。
- Vigenere はスペースを取り除いても解ける。鍵の位置が文字の位置だけで決まるので、むしろ解きやすくなった（46% → 95%）。
- 簡易RSAは、スペースなしでも識別精度は偶然と同じ。
- Attn_Seq2Seq はこの規模では学習が進まず、どの条件でも比較用モデルと同じくらいだった（表には載せていない。生データにある）。

規模を大きくし、シードを変えて複数回測ると結果が変わる可能性があるので、それが次の課題です。

## テスト

```bash
ruff check .
pytest
```

GitHub Actions で、push のたびに lint・テスト・小さな実験（`--quick`）が自動で走ります。

テストで確かめていることの例：

- エニグマ：同じ初期位置でもう一度暗号化すると元に戻る／どの文字も自分自身には変換されない
- 簡易RSA：秘密鍵で必ず復号できる／暗号文の長さが常に一定／同じ文字でも暗号文が変わる
- v1 の RSA の表し方では暗号文の長さがそろわないこと（不具合の再現）
- 同じシードなら同じデータセットができる
- 評価指標：スペースとPADを数えない／完全に当てるモデルは識別精度100%になる
- スペースの位置だけで識別精度が高くなってしまうこと（漏れの再現）

## 構成

```
src/cryptobench/
  config.py     設定値と文字↔IDの対応
  ciphers.py    6種類の暗号
  dataset.py    コーパスの読み込みとデータセット作成
  models.py     4種類のモデル
  evaluate.py   評価指標・比較用モデル・集計・グラフ
  cli.py        実験の実行
tests/          pytest のテスト
experiments/    確認実験の条件と生データ
```

## 制限

- エニグマは簡略版です（プラグボード、リング設定、ダブルステップなし）。
- 簡易RSAは鍵が小さく（n は約25億）、1文字ずつ暗号化する教育用の実装です。実際のRSAの安全性を評価するものではありません。
- コーパスは NLTK の Gutenberg コーパス（英語の古典文学）です。
- スペースは、`--no-spaces` を付けない限り暗号化しません（v1 と同じ）。上の確認実験のとおり、識別精度はこの漏れを含んだ値になります。

## 引用

```bibtex
@inproceedings{yusa2026cryptanalysis,
  title     = {Exploring the Limits of AI Cryptanalysis with Semantic Discrimination Evaluation: From Enigma to RSA},
  author    = {Yusa, Kazuya and Nakamura, Akihito},
  booktitle = {Proceedings of the International Conference on Control, Decision and Information Technologies (CoDIT)},
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/CoDIT70676.2026.11630745}
}
```

## ライセンス

[MIT](LICENSE)
