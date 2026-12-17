"""4種類のニューラルネットワーク。構造（層の種類と大きさ）はv1と同じ。

v1から変えたのは次の2点。
1. 入力側の語彙数を引数にした（v2のRSAの暗号文は語彙数が29になるため）。
2. Transformerの位置埋め込みをモデルの中で学習される層（PositionEmbedding）にした。
   v1の `layers.Embedding(input_len, 64)(tf.range(input_len))` という書き方では、
   位置埋め込みがモデルの層として登録されず、学習されない固定の乱数になっていた。
   （TensorFlow 2.22 / Keras 3 で、学習対象の重みに含まれないことを確認）
"""

from __future__ import annotations

import keras
from keras import layers

from .config import SEQ_LEN, VOCAB_SIZE


@keras.saving.register_keras_serializable(package="cryptobench")
class PositionEmbedding(layers.Layer):
    """「何文字目か」を表すベクトルを学習し、文字の埋め込みに足す層。"""

    def __init__(self, length: int, dim: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.length = length
        self.dim = dim
        self.embedding = layers.Embedding(length, dim)

    def call(self, x):
        positions = keras.ops.arange(self.length)
        return x + self.embedding(positions)

    def get_config(self) -> dict:
        return {**super().get_config(), "length": self.length, "dim": self.dim}


def build_seq2seq(input_len: int, input_vocab: int, seq_len: int, out_vocab: int) -> keras.Model:
    inp = keras.Input(shape=(input_len,))
    # mask_zero=True はv1のまま。v2の入力には PAD(0) が入らないので、実際には何も隠さない。
    # （Keras 3 では「decoder の LSTM は mask を使えない」という警告が出るが、結果には影響しない）
    e = layers.Embedding(input_vocab, 64, mask_zero=True)(inp)
    enc_out, h, c = layers.LSTM(256, return_state=True)(e)
    rep = layers.RepeatVector(seq_len)(enc_out)
    dec_out = layers.LSTM(256, return_sequences=True)(rep, initial_state=[h, c])
    out = layers.Dense(out_vocab, activation="softmax")(dec_out)
    return keras.Model(inp, out, name="Seq2Seq")


def build_attn_seq2seq(
    input_len: int, input_vocab: int, seq_len: int, out_vocab: int
) -> keras.Model:
    inp = keras.Input(shape=(input_len,))
    e = layers.Embedding(input_vocab, 64)(inp)
    enc_out, h, c = layers.LSTM(256, return_sequences=True, return_state=True)(e)
    rep = layers.RepeatVector(seq_len)(h)
    dec_out = layers.LSTM(256, return_sequences=True)(rep, initial_state=[h, c])
    context = layers.Attention()([dec_out, enc_out])  # 内積型のアテンション
    concat = layers.Concatenate()([dec_out, context])
    out = layers.Dense(out_vocab, activation="softmax")(concat)
    return keras.Model(inp, out, name="Attn_Seq2Seq")


def build_cnn(input_len: int, input_vocab: int, seq_len: int, out_vocab: int) -> keras.Model:
    inp = keras.Input(shape=(input_len,))
    x = layers.Embedding(input_vocab, 64)(inp)
    pooled = []
    for k_size in (3, 4, 5):
        c = layers.Conv1D(128, k_size, activation="relu", padding="same")(x)
        pooled.append(layers.GlobalMaxPooling1D()(c))
    x = layers.Concatenate()(pooled)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dense(seq_len * out_vocab)(x)
    x = layers.Reshape((seq_len, out_vocab))(x)
    out = layers.Activation("softmax")(x)
    return keras.Model(inp, out, name="CNN")


def build_transformer(
    input_len: int, input_vocab: int, seq_len: int, out_vocab: int
) -> keras.Model:
    inp = keras.Input(shape=(input_len,))
    x = layers.Embedding(input_vocab, 64)(inp)
    x = PositionEmbedding(input_len, 64)(x)
    att = layers.MultiHeadAttention(num_heads=2, key_dim=64)(x, x)
    x = layers.LayerNormalization()(x + att)
    ffn = keras.Sequential([layers.Dense(128, activation="relu"), layers.Dense(64)])
    x = layers.LayerNormalization()(x + ffn(x))
    x = layers.Dense(seq_len * out_vocab)(layers.Flatten()(x))
    x = layers.Reshape((seq_len, out_vocab))(x)
    out = layers.Activation("softmax")(x)
    return keras.Model(inp, out, name="Transformer")


BUILDERS = {
    "Seq2Seq": build_seq2seq,
    "Attn_Seq2Seq": build_attn_seq2seq,
    "CNN": build_cnn,
    "Transformer": build_transformer,
}


def build_model(
    name: str,
    input_len: int,
    input_vocab: int,
    seq_len: int = SEQ_LEN,
    out_vocab: int = VOCAB_SIZE,
) -> keras.Model:
    if name not in BUILDERS:
        raise ValueError(f"Unknown model: {name}")
    return BUILDERS[name](input_len, input_vocab, seq_len, out_vocab)
