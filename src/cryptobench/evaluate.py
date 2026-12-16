"""評価指標（文字正解率と識別精度）と、結果の集計・グラフ。

指標の定義はv1と同じ。変えたのは次の2点。
- 識別タスクのサンプル選びに、シード付きの乱数を使う（再現できるようにする）。
- 複数回の実行結果を「平均 ± 標準偏差」でまとめる。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PAD_ID, SPACE_ID, VOCAB_SIZE


def char_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """文字正解率（%）。PADとスペースは暗号化されないので、数えない（v1と同じ）。"""
    mask = y_true > SPACE_ID
    if not mask.any():
        return 0.0
    return float((y_true[mask] == y_pred[mask]).mean() * 100)


def choose_pairs(
    n_total: int, n_eval: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """識別タスク用に、評価するサンプルと、それぞれの「偽物の平文」の番号を選ぶ。"""
    if n_total < 2:
        raise ValueError("識別タスクには2件以上のテストサンプルが必要です")
    indices = rng.choice(n_total, size=min(n_total, n_eval), replace=False)
    fakes = np.empty_like(indices)
    for k, i in enumerate(indices):
        j = int(rng.integers(n_total))
        while j == i:
            j = int(rng.integers(n_total))
        fakes[k] = j
    return indices, fakes


def sequence_loss(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """モデルの出力確率から見た、平文 y の「ありえなさ」（交差エントロピーの合計）。"""
    p = np.take_along_axis(probs, y[..., None], axis=-1)[..., 0]
    loss = -np.log(np.clip(p, 1e-7, 1.0))
    return (loss * (y > PAD_ID)).sum(axis=1)


def discrimination_accuracy(probs: np.ndarray, y_true: np.ndarray, y_fake: np.ndarray) -> float:
    """本物の平文のほうが「ありえる」と判断できた割合（%）。2択なので偶然なら50%。"""
    return float((sequence_loss(probs, y_true) < sequence_loss(probs, y_fake)).mean() * 100)


def letter_frequencies(y: np.ndarray) -> np.ndarray:
    """訓練データの平文に出てくる、各トークンの割合（PADは0にする）。"""
    counts = np.bincount(y.ravel(), minlength=VOCAB_SIZE).astype(float)
    counts[PAD_ID] = 0
    return counts / counts.sum()


def majority_letter_accuracy(y_train: np.ndarray, y_test: np.ndarray) -> float:
    """比較用：どの位置でも「訓練データで一番多い文字」（英語なら e）と答えたときの文字正解率（%）。

    モデルの文字正解率がこれを超えていなければ、暗号を解いているとは言えない。
    """
    freq = letter_frequencies(y_train)
    freq[SPACE_ID] = 0
    return char_accuracy(y_test, np.full_like(y_test, int(freq.argmax())))


def space_baseline_probs(x: np.ndarray, freq: np.ndarray) -> np.ndarray:
    """何も復号しない「比較用のモデル」の出力確率。

    暗号文がスペースの位置では「スペース」と答え、それ以外の位置では英語の文字の出現頻度を答える。
    このモデルの識別精度が高ければ、識別タスクはスペースの位置だけで解けてしまうことを意味する。
    暗号文の1トークンが平文の1文字に対応する暗号（古典暗号）でだけ使える。
    """
    eps = 1e-3
    letters = freq.copy()
    letters[SPACE_ID] = 0
    letters = letters / letters.sum()
    at_space = np.full(VOCAB_SIZE, eps / VOCAB_SIZE)
    at_space[SPACE_ID] += 1 - eps
    elsewhere = letters * (1 - eps) + eps / VOCAB_SIZE
    return np.where((x == SPACE_ID)[..., None], at_space, elsewhere)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """暗号×モデルごとに、複数回の実行結果を平均と標準偏差にまとめる。"""
    return (
        runs.groupby(["spaces", "cipher", "model"], sort=False)[["char_accuracy", "disc_accuracy"]]
        .agg(["mean", "std", "count"])
        .reset_index()
    )


MODEL_COLORS = {
    "Seq2Seq": "#1f77b4",
    "Attn_Seq2Seq": "#ff7f0e",
    "CNN": "#2ca02c",
    "Transformer": "#d62728",
}


def plot_metric(
    runs: pd.DataFrame, metric: str, title: str, path: str, chance: float | None = None
):
    """暗号ごとにモデルを並べた棒グラフ。実行が2回以上なら標準偏差のエラーバーを付ける。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ciphers = list(dict.fromkeys(runs["cipher"]))
    models = list(dict.fromkeys(runs["model"]))
    stats = runs.groupby(["cipher", "model"])[metric].agg(["mean", "std"])
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(14, 6))
    for k, model in enumerate(models):
        means = [stats.loc[(c, model), "mean"] if (c, model) in stats.index else 0 for c in ciphers]
        stds = [stats.loc[(c, model), "std"] if (c, model) in stats.index else 0 for c in ciphers]
        stds = np.nan_to_num(stds)  # 1回だけの実行では std が NaN になるので 0 にする
        xs = np.arange(len(ciphers)) + (k - (len(models) - 1) / 2) * width
        ax.bar(xs, means, width, yerr=stds, capsize=3, label=model, color=MODEL_COLORS.get(model))
    if chance is not None:
        ax.axhline(chance, color="gray", linestyle="--", linewidth=1, label="Random chance")
    ax.set_xticks(np.arange(len(ciphers)), ciphers)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
