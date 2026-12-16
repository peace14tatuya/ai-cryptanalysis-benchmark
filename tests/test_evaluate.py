"""評価指標のテスト。"""

import numpy as np
import pandas as pd

from cryptobench.evaluate import (
    char_accuracy,
    choose_pairs,
    discrimination_accuracy,
    summarize,
)


def test_char_accuracy_ignores_pad_and_space():
    y_true = np.array([[2, 3, 1, 0, 0]])
    y_pred = np.array([[2, 9, 9, 9, 9]])  # スペースとPADの位置は間違っていても数えない
    assert char_accuracy(y_true, y_pred) == 50.0


def test_choose_pairs_never_pairs_with_itself():
    idx, fake = choose_pairs(10, 10, np.random.default_rng(0))
    assert len(set(idx)) == 10
    assert np.all(idx != fake)


def test_choose_pairs_is_reproducible():
    a = choose_pairs(100, 20, np.random.default_rng(1))
    b = choose_pairs(100, 20, np.random.default_rng(1))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def one_hot(y, vocab=28, p=0.99):
    probs = np.full(y.shape + (vocab,), (1 - p) / (vocab - 1))
    np.put_along_axis(probs, y[..., None], p, axis=-1)
    return probs


def test_discrimination_perfect_and_uniform():
    rng = np.random.default_rng(0)
    y_true = rng.integers(2, 28, size=(50, 20))
    y_fake = rng.integers(2, 28, size=(50, 20))
    # 正解を知っているモデル → 本物を必ず選べる
    assert discrimination_accuracy(one_hot(y_true), y_true, y_fake) == 100.0
    # 何も知らないモデル（全部同じ確率）→ 差がつかないので正解にならない
    uniform = np.full((50, 20, 28), 1 / 28)
    assert discrimination_accuracy(uniform, y_true, y_fake) == 0.0


def test_summarize_mean_std():
    runs = pd.DataFrame(
        {
            "spaces": ["yes", "yes"],
            "cipher": ["A", "A"],
            "model": ["CNN", "CNN"],
            "char_accuracy": [10.0, 20.0],
            "disc_accuracy": [50.0, 70.0],
        }
    )
    s = summarize(runs)
    assert s[("char_accuracy", "mean")].iloc[0] == 15.0
    assert s[("disc_accuracy", "count")].iloc[0] == 2


def test_space_positions_alone_give_high_discrimination():
    """スペースは暗号化されないので、スペースの位置を写すだけで識別タスクはほぼ解ける。

    何も復号しない「モデル」（暗号文がスペースの位置ではスペース、それ以外は一様）でも
    識別精度が100%近くになることを確かめる。結果を読むときの注意点として残しておくテスト。
    """
    import random
    import string

    from cryptobench.ciphers import get_cipher
    from cryptobench.config import SPACE_ID, VOCAB_SIZE
    from cryptobench.dataset import build_dataset

    r = random.Random(0)
    words = ["".join(r.choices(string.ascii_lowercase, k=r.randint(1, 9))) for _ in range(5000)]
    text = " ".join(words)
    x, y = build_dataset(text, get_cipher("Enigma_3"), 300, 100, seed=0, split="test")

    space_prob = np.full(VOCAB_SIZE, 0.01 / VOCAB_SIZE)
    space_prob[SPACE_ID] += 0.99
    letter_prob = np.full(VOCAB_SIZE, 1 / VOCAB_SIZE)
    probs = np.where((x == SPACE_ID)[..., None], space_prob, letter_prob)

    idx, fake = choose_pairs(len(y), 300, np.random.default_rng(0))
    assert discrimination_accuracy(probs[idx], y[idx], y[fake]) > 95


def test_space_baseline_without_spaces_is_near_chance():
    """スペースを取り除くと、比較用モデルは手がかりを失い、識別精度は偶然（50%）付近に下がる。"""
    import random
    import string

    from cryptobench.ciphers import get_cipher
    from cryptobench.dataset import build_dataset
    from cryptobench.evaluate import letter_frequencies, space_baseline_probs

    r = random.Random(1)
    text = "".join(r.choices(string.ascii_lowercase, k=40000))
    x, y = build_dataset(text, get_cipher("Enigma_3"), 300, 100, seed=0, split="test")
    probs = space_baseline_probs(x, letter_frequencies(y))
    idx, fake = choose_pairs(len(y), 300, np.random.default_rng(0))
    assert 35 < discrimination_accuracy(probs[idx], y[idx], y[fake]) < 65


def test_majority_letter_accuracy():
    from cryptobench.evaluate import majority_letter_accuracy

    y_train = np.array([[6, 6, 6, 3, 1]])  # 一番多い文字は ID 6（e）
    y_test = np.array([[6, 3, 1, 6, 0]])  # 文字は 6,3,6 の3つ。そのうち2つが e
    assert abs(majority_letter_accuracy(y_train, y_test) - 200 / 3) < 1e-9
