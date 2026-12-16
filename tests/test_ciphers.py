"""暗号の実装が正しいかを確かめるテスト。"""

import random
import string

import pytest

from cryptobench.ciphers import Enigma, SimpleRSA, SimpleSubstitution, Vigenere, get_cipher
from cryptobench.config import CHAR_TO_ID, CIPHERS, ID_TO_CHAR

TEXT = "the quick brown fox jumps over the lazy dog"


def rng(seed=0):
    return random.Random(seed)


# --- 単一換字 ---------------------------------------------------------------


def test_substitution_is_bijection():
    table = SimpleSubstitution().table
    assert sorted(table) == list(string.ascii_lowercase)
    assert sorted(table.values()) == list(string.ascii_lowercase)


def test_substitution_matches_v1_key():
    # v1: random.seed(42); random.shuffle(alpha) で作った置換表と同じになること
    alpha = list(string.ascii_lowercase)
    shuffled = alpha.copy()
    random.seed(42)
    random.shuffle(shuffled)
    assert SimpleSubstitution().table == dict(zip(alpha, shuffled, strict=True))


# --- ヴィジュネル ------------------------------------------------------------


def test_vigenere_known_answer():
    # 鍵 lemon、スペースでは鍵を進めない
    assert Vigenere("lemon").encrypt("attack at dawn", rng()) == "lxfopv ef rnhr"


# --- エニグマ ----------------------------------------------------------------


@pytest.mark.parametrize("n_rotors", [1, 2, 3])
def test_enigma_is_self_reciprocal(n_rotors):
    # 同じ初期位置なら、暗号化をもう一度かけると元に戻る（エニグマの性質）
    enigma = Enigma(n_rotors)
    pos = enigma.random_positions(rng(1))
    cipher_text = enigma.encrypt(TEXT, rng(), positions=pos)
    assert enigma.encrypt(cipher_text, rng(), positions=pos) == TEXT


@pytest.mark.parametrize("n_rotors", [1, 2, 3])
def test_enigma_never_maps_letter_to_itself(n_rotors):
    enigma = Enigma(n_rotors)
    text = string.ascii_lowercase * 40
    for seed in range(20):
        out = enigma.encrypt(text, rng(seed))
        assert all(a != b for a, b in zip(text, out, strict=True))


def test_enigma_keeps_spaces_and_is_deterministic():
    enigma = Enigma(3)
    a = enigma.encrypt(TEXT, rng(5))
    b = enigma.encrypt(TEXT, rng(5))
    assert a == b
    assert [i for i, c in enumerate(a) if c == " "] == [i for i, c in enumerate(TEXT) if c == " "]


def test_enigma_random_key_changes_ciphertext():
    enigma = Enigma(3)
    outputs = {enigma.encrypt(TEXT, rng(seed)) for seed in range(10)}
    assert len(outputs) > 1


def test_enigma_rejects_bad_rotor_count():
    with pytest.raises(ValueError):
        Enigma(4)


# --- 簡易RSA -----------------------------------------------------------------


def test_rsa_roundtrip():
    # 鍵を持っていれば必ず元に戻せる = 暗号文の情報が欠けていない
    rsa = SimpleRSA()
    for seed in range(50):
        tokens = rsa.encrypt_tokens(TEXT, rng(seed))
        assert rsa.decrypt_tokens(tokens) == TEXT


def test_rsa_fixed_length_and_token_range():
    rsa = SimpleRSA()
    tokens = rsa.encrypt_tokens(TEXT, rng())
    assert len(tokens) == len(TEXT) * rsa.DIGITS
    assert all(1 <= t <= rsa.BASE for t in tokens)  # 0 はPAD用なので出てこない
    assert max(tokens) < rsa.input_vocab_size


def test_rsa_is_probabilistic():
    # 乱数パディングがあるので、同じ文字でも毎回ちがう暗号文になる
    rsa = SimpleRSA()
    outputs = {tuple(rsa.encrypt_tokens("a", rng(seed))) for seed in range(30)}
    assert len(outputs) > 1


def test_v1_rsa_encoding_loses_digits():
    """v1の表し方では、0の桁が空文字になって暗号文が短くなることを再現する。

    v1 のコードはこのリポジトリに含めていないので、該当部分（_num_to_text）だけをここに写して確かめる。
    """
    n, e, base = 49999 * 49993, 65537, 28
    v1_id_to_char = dict(ID_TO_CHAR)  # v1と同じく 0 → ''

    def v1_num_to_text(val, block_size=8):
        chars = []
        for _ in range(block_size):
            chars.append(v1_id_to_char.get(val % base, "a"))
            val //= base
        return "".join(reversed(chars))

    r = rng(0)
    lengths = []
    for _ in range(2000):
        m = CHAR_TO_ID[r.choice(string.ascii_lowercase)]
        c = pow(r.randint(1, 999) * base + m, e, n)
        lengths.append(len(v1_num_to_text(c)))
    # 8桁で表すと最上位の桁は必ず0なので、どのブロックも8文字にならない
    assert max(lengths) < 8
    # 長さがそろわない＝ブロックの区切りがわからなくなる
    assert len(set(lengths)) > 1


# --- 共通 --------------------------------------------------------------------


@pytest.mark.parametrize("name", CIPHERS)
def test_get_cipher_output_length(name):
    cipher = get_cipher(name)
    assert cipher.name == name
    tokens = cipher.encrypt_tokens(TEXT, rng())
    assert len(tokens) == len(TEXT) * cipher.tokens_per_char


def test_get_cipher_unknown():
    with pytest.raises(ValueError):
        get_cipher("Caesar")
