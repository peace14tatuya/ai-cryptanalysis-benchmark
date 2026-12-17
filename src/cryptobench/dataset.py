"""コーパスの読み込みと、学習・テスト用データの作成。

v1から変えたのは次の2点。
- 暗号化に使う乱数をサンプルごとに「シード・用途・番号」から決める。
  → 何度実行しても、同じサンプルには同じ鍵（エニグマの初期位置など）が使われる。
- 並列処理（ProcessPoolExecutor）をやめて、順番に処理する。
  → 乱数の管理が単純になり、エラーも握りつぶさずにそのまま表に出る。
コーパスの読み込み方、窓の切り出し方、サンプル数の決め方はv1と同じ。
"""

from __future__ import annotations

import random
import string
import zlib

import numpy as np

from .ciphers import Cipher
from .config import CHAR_TO_ID

LETTERS = set(string.ascii_lowercase)
VALID_CHARS = LETTERS | {" "}


def clean_text(raw: str, keep_spaces: bool = True) -> str:
    """小文字にして、a-zとスペース以外の文字（改行や記号）を取り除く（v1と同じ）。

    keep_spaces=False のときはスペースも取り除く（"hello world" → "helloworld"）。
    スペースは暗号化されないので、残すと暗号文から単語の区切りがわかってしまう。
    """
    allowed = VALID_CHARS if keep_spaces else LETTERS
    return "".join(c for c in raw.lower() if c in allowed)


def load_corpus(target_len: int, keep_spaces: bool = True) -> str:
    """NLTKのGutenbergコーパスから、合計 target_len 文字を超えるまで本を読み込む。"""
    import nltk
    from nltk.corpus import gutenberg

    try:
        nltk.data.find("corpora/gutenberg")  # すでにあればダウンロードしない
    except LookupError:
        if not nltk.download("gutenberg", quiet=True):
            raise RuntimeError(
                "NLTKのgutenbergコーパスをダウンロードできませんでした。"
                "python -m nltk.downloader gutenberg を実行してから、もう一度試してください。"
            ) from None
    chunks: list[str] = []
    total = 0
    for file_id in gutenberg.fileids():
        if total >= target_len:
            break
        cleaned = clean_text(gutenberg.raw(file_id), keep_spaces)
        chunks.append(cleaned)
        total += len(cleaned)
    return "".join(chunks)


def split_corpus(text: str, train_ratio: float) -> tuple[str, str]:
    """コーパスの前半を訓練用、後半をテスト用に分ける。同じ文が両方に入らない。"""
    split_idx = int(len(text) * train_ratio)
    return text[:split_idx], text[split_idx:]


def make_windows(text: str, seq_len: int, max_windows: int | None = None) -> list[str]:
    """seq_len 文字の窓を半分（stride）ずつずらしながら切り出す。"""
    stride = seq_len // 2
    windows = []
    for i in range(0, len(text) - seq_len, stride):
        windows.append(text[i : i + seq_len])
        if max_windows is not None and len(windows) >= max_windows:
            break
    return windows


def sample_rng(seed: int, split: str, index: int) -> random.Random:
    """サンプルごとの乱数。同じ (seed, split, index) なら、いつ実行しても同じ乱数列になる。"""
    return random.Random(f"{seed}:{split}:{index}")


def encrypt_windows(
    windows: list[str], cipher: Cipher, seed: int, split: str
) -> tuple[np.ndarray, np.ndarray]:
    """平文の窓を暗号化して、X（暗号文のトークン）と Y（平文のトークン）の配列にする。"""
    if not windows:
        raise ValueError("windows が空です。コーパスが短すぎる可能性があります。")
    seq_len = len(windows[0])
    x = np.zeros((len(windows), seq_len * cipher.tokens_per_char), dtype=np.int32)
    y = np.zeros((len(windows), seq_len), dtype=np.int32)
    for i, text in enumerate(windows):
        tokens = cipher.encrypt_tokens(text, sample_rng(seed, split, i))
        if len(tokens) != x.shape[1]:
            raise ValueError(f"暗号文の長さが想定と違います: {len(tokens)} != {x.shape[1]}")
        x[i] = tokens
        y[i] = [CHAR_TO_ID[c] for c in text]
    return x, y


def build_dataset(
    text: str, cipher: Cipher, n_samples: int, seq_len: int, seed: int, split: str
) -> tuple[np.ndarray, np.ndarray]:
    """v1と同じく、窓を最大 n_samples*2 個作り、そこからランダムに n_samples 個選ぶ。"""
    windows = make_windows(text, seq_len, max_windows=n_samples * 2)
    rng = np.random.default_rng([seed, zlib.crc32(split.encode())])
    order = rng.permutation(len(windows))[:n_samples]
    return encrypt_windows([windows[i] for i in order], cipher, seed, split)


def split_train_val(
    x: np.ndarray, y: np.ndarray, val_ratio: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """訓練データの一部を検証データに回す。テストデータは EarlyStopping に使わない。"""
    n_val = max(1, int(len(x) * val_ratio))
    return x[n_val:], y[n_val:], x[:n_val], y[:n_val]
