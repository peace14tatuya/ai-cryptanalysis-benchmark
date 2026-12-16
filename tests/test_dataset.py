"""データ作成の再現性と、訓練・テストが混ざらないことを確かめるテスト。"""

import numpy as np
import pytest

from cryptobench.ciphers import get_cipher
from cryptobench.dataset import (
    build_dataset,
    clean_text,
    make_windows,
    split_corpus,
    split_train_val,
)

TEXT = ("the quick brown fox jumps over the lazy dog and keeps running " * 200).strip()


def test_clean_text():
    assert clean_text("Hello, World!\n123 abc") == "hello world abc"


def test_make_windows_stride_and_length():
    windows = make_windows("abcdefghij" * 3, seq_len=10)
    assert all(len(w) == 10 for w in windows)
    assert windows[1] == "fghijabcde"  # 半分（5文字）ずつずれる


def test_make_windows_max():
    assert len(make_windows(TEXT, 100, max_windows=7)) == 7


@pytest.mark.parametrize("name", ["SimpleSubstitution", "Enigma_3", "SimpleRSA"])
def test_build_dataset_shapes(name):
    cipher = get_cipher(name)
    x, y = build_dataset(TEXT, cipher, n_samples=20, seq_len=100, seed=0, split="train")
    assert x.shape == (20, 100 * cipher.tokens_per_char)
    assert y.shape == (20, 100)
    assert x.dtype == np.int32 and y.dtype == np.int32


@pytest.mark.parametrize("name", ["Enigma_2", "SimpleRSA"])
def test_build_dataset_is_reproducible(name):
    cipher = get_cipher(name)
    a = build_dataset(TEXT, cipher, 20, 100, seed=3, split="train")
    b = build_dataset(TEXT, cipher, 20, 100, seed=3, split="train")
    c = build_dataset(TEXT, cipher, 20, 100, seed=4, split="train")
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])


def test_train_and_test_corpus_do_not_overlap():
    words = [f"w{i}" for i in range(5000)]
    text = clean_text(" ".join(words).replace("w", "x"))  # 英字だけにする
    train, test = split_corpus(text, 0.9)
    assert train + test == text
    assert len(train) == int(len(text) * 0.9)


def test_split_train_val():
    x = np.arange(100).reshape(50, 2)
    y = np.arange(50)
    x_tr, y_tr, x_val, y_val = split_train_val(x, y, 0.1)
    assert len(x_val) == 5 and len(x_tr) == 45
    assert set(y_tr).isdisjoint(set(y_val))


def test_clean_text_without_spaces():
    assert clean_text("Hello, World!", keep_spaces=False) == "helloworld"


def test_no_space_dataset_has_no_space_tokens():
    from cryptobench.config import SPACE_ID

    text = clean_text(TEXT, keep_spaces=False)
    x, y = build_dataset(text, get_cipher("Enigma_1"), 20, 100, seed=0, split="test")
    assert not (x == SPACE_ID).any() and not (y == SPACE_ID).any()
