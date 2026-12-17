"""6種類の暗号の実装。

v1から変えたのは次の2点。
1. 乱数は呼び出し側から rng（random.Random）として受け取る。
   サンプルごとに決まったシードの rng を渡せば、何度実行しても同じ暗号文になる。
   （v1はプロセスごとに os.urandom でシードを入れていたので、再現できなかった）
2. 簡易RSAの暗号文を1桁も消さない固定長で出力する。
   （v1は0の桁が空文字になって消え、鍵を持っていても復号できない場合があった）

暗号の中身（鍵、ローター配線、RSAのパラメーター）はv1と同じ。
"""

from __future__ import annotations

import random
import string
from abc import ABC, abstractmethod

from .config import CHAR_TO_ID, ID_TO_CHAR, VOCAB_SIZE

ALPHABET = string.ascii_lowercase


class Cipher(ABC):
    """すべての暗号に共通する形。"""

    name: str = ""
    # モデルの入力側の語彙数。RSAだけは古典暗号と違う。
    input_vocab_size: int = VOCAB_SIZE
    # 平文1文字が暗号文の何トークンになるか。RSAだけは1ではない。
    tokens_per_char: int = 1

    @abstractmethod
    def encrypt_tokens(self, text: str, rng: random.Random) -> list[int]:
        """平文（a-zとスペース）をモデルに入れるトークンIDの列に変換する。"""


class ClassicalCipher(Cipher):
    """1文字を1文字に置き換える暗号（換字、ヴィジュネル、エニグマ）の共通部分。"""

    @abstractmethod
    def encrypt(self, text: str, rng: random.Random) -> str:
        """平文を暗号文の文字列にする。スペースは暗号化せずにそのまま残す。"""

    def encrypt_tokens(self, text: str, rng: random.Random) -> list[int]:
        return [CHAR_TO_ID[c] for c in self.encrypt(text, rng)]


class SimpleSubstitution(ClassicalCipher):
    """単一換字暗号。鍵（置換表）は全サンプルで固定。"""

    name = "SimpleSubstitution"

    def __init__(self, key_seed: int = 42) -> None:
        # v1の random.seed(42) → random.shuffle(...) と同じ置換表になる
        shuffled = list(ALPHABET)
        random.Random(key_seed).shuffle(shuffled)
        self.table = dict(zip(ALPHABET, shuffled, strict=True))

    def encrypt(self, text: str, rng: random.Random) -> str:
        return "".join(self.table.get(c, c) for c in text)


class Vigenere(ClassicalCipher):
    """ヴィジュネル暗号。鍵は全サンプルで固定（v1と同じ "lemon"）。

    スペースでは鍵の位置を進めない（v1と同じ）。
    """

    name = "Vigenere"

    def __init__(self, key: str = "lemon") -> None:
        self.shifts = [ALPHABET.index(k) for k in key]

    def encrypt(self, text: str, rng: random.Random) -> str:
        out = []
        key_pos = 0
        for c in text:
            if c == " ":
                out.append(c)
                continue
            shift = self.shifts[key_pos % len(self.shifts)]
            out.append(ALPHABET[(ALPHABET.index(c) + shift) % 26])
            key_pos += 1
        return "".join(out)


class Enigma(ClassicalCipher):
    """1〜3ローターのエニグマ（簡略版）。

    鍵（ローターの初期位置）はサンプルごとにランダム。
    プラグボード、リング設定、ダブルステップは実装していない（v1と同じ）。
    """

    ROTORS = [
        "ekmflgdqvzntowyhxuspaibrcj",  # ローターI
        "ajdksiruxblhwtmcqgznpyfvoe",  # ローターII
        "bdfhjlcprtxvznyeiwgakmusqo",  # ローターIII
    ]
    REFLECTOR = "yruhqsldpxngokmiebfzcwvjat"  # リフレクターB

    def __init__(self, n_rotors: int) -> None:
        if n_rotors not in (1, 2, 3):
            raise ValueError(f"n_rotors must be 1, 2 or 3 (got {n_rotors})")
        self.name = f"Enigma_{n_rotors}"
        # 配線を「文字」ではなく「番号」の表にしておく（毎回 index() で探さずに済む）
        self.forward = [[ALPHABET.index(c) for c in r] for r in self.ROTORS[:n_rotors]]
        self.backward = []
        for table in self.forward:
            inverse = [0] * 26
            for i, v in enumerate(table):
                inverse[v] = i
            self.backward.append(inverse)
        self.reflector = [ALPHABET.index(c) for c in self.REFLECTOR]

    def random_positions(self, rng: random.Random) -> list[int]:
        return [rng.randint(0, 25) for _ in self.forward]

    @staticmethod
    def _step(pos: list[int]) -> None:
        """一番目のローターを1つ進め、一周して0に戻ったら次のローターも進める。"""
        pos[0] = (pos[0] + 1) % 26
        for i in range(len(pos) - 1):
            if pos[i] == 0:
                pos[i + 1] = (pos[i + 1] + 1) % 26
            else:
                break

    def encrypt(self, text: str, rng: random.Random, positions: list[int] | None = None) -> str:
        pos = list(positions) if positions is not None else self.random_positions(rng)
        n = len(pos)
        out = []
        for c in text:
            if c == " ":
                out.append(c)
                continue
            self._step(pos)
            idx = ALPHABET.index(c)
            for i in range(n):  # 行き：ローター1 → ローターn
                idx = (self.forward[i][(idx + pos[i]) % 26] - pos[i]) % 26
            idx = self.reflector[idx]  # リフレクターで折り返す
            for i in reversed(range(n)):  # 帰り：ローターn → ローター1
                idx = (self.backward[i][(idx + pos[i]) % 26] - pos[i]) % 26
            out.append(ALPHABET[idx])
        return "".join(out)


class SimpleRSA(Cipher):
    """乱数パディング付きの簡易RSA。平文1文字を1ブロックとして暗号化する。

    パラメーター（p, q, e, パディングの範囲）はv1と同じ。
    変えたのは暗号文の表し方だけ。
      暗号文 c（0 ≦ c < n）を28進数の7桁で表し、各桁 d をトークン d+1 にする。
      0の桁も消さないので、鍵があれば必ず元に戻せる（decrypt_tokens で確認できる）。
    """

    name = "SimpleRSA"
    BASE = 28
    DIGITS = 7
    tokens_per_char = DIGITS
    input_vocab_size = BASE + 1  # 桁の値 0〜27 をトークン 1〜28 にする。0 はPAD用に空けておく

    def __init__(self, p: int = 49999, q: int = 49993, e: int = 65537, max_pad: int = 999) -> None:
        self.n = p * q
        self.e = e
        self.d = pow(e, -1, (p - 1) * (q - 1))  # 秘密鍵（テストで復号できることを確かめるのに使う）
        self.max_pad = max_pad
        if self.BASE**self.DIGITS <= self.n:
            raise ValueError("28進数7桁では暗号文を表しきれない")
        if (max_pad + 1) * self.BASE > self.n:
            raise ValueError("パディング後の値が n 以上になる")

    def _encrypt_char(self, char: str, rng: random.Random) -> int:
        m = CHAR_TO_ID[char]
        pad = rng.randint(1, self.max_pad)
        return pow(pad * self.BASE + m, self.e, self.n)

    def _to_digits(self, c: int) -> list[int]:
        digits = []
        for _ in range(self.DIGITS):
            digits.append(c % self.BASE)
            c //= self.BASE
        return digits[::-1]  # 上の桁から順に並べる

    def encrypt_tokens(self, text: str, rng: random.Random) -> list[int]:
        tokens: list[int] = []
        for char in text:
            tokens.extend(d + 1 for d in self._to_digits(self._encrypt_char(char, rng)))
        return tokens

    def decrypt_tokens(self, tokens: list[int]) -> str:
        """秘密鍵で復号する。暗号文の情報が欠けていないことを確かめるために使う。"""
        chars = []
        for start in range(0, len(tokens), self.DIGITS):
            c = 0
            for t in tokens[start : start + self.DIGITS]:
                c = c * self.BASE + (t - 1)
            m_padded = pow(c, self.d, self.n)
            chars.append(ID_TO_CHAR[m_padded % self.BASE])
        return "".join(chars)


def get_cipher(name: str) -> Cipher:
    if name == "SimpleSubstitution":
        return SimpleSubstitution()
    if name == "Vigenere":
        return Vigenere()
    if name.startswith("Enigma_"):
        return Enigma(int(name.split("_")[1]))
    if name == "SimpleRSA":
        return SimpleRSA()
    raise ValueError(f"Unknown cipher: {name}")
