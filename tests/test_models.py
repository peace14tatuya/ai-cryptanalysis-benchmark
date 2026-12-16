"""4つのモデルが組み立てられ、出力の形が正しいことを確かめるテスト。"""

import numpy as np
import pytest

keras = pytest.importorskip("keras")

from cryptobench.config import MODELS  # noqa: E402
from cryptobench.models import build_model  # noqa: E402


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("input_len,input_vocab", [(20, 28), (70, 29)])
def test_output_shape(name, input_len, input_vocab):
    model = build_model(name, input_len, input_vocab, seq_len=10)
    x = np.random.default_rng(0).integers(1, input_vocab, size=(3, input_len))
    out = model.predict(x, verbose=0)
    assert out.shape == (3, 10, 28)
    np.testing.assert_allclose(out.sum(axis=-1), 1.0, rtol=1e-4)  # 各位置の確率の合計は1


def test_transformer_position_embedding_is_trainable():
    # v1では位置埋め込みがモデルの重みに入らず、学習されていなかった
    model = build_model("Transformer", 20, 28, seq_len=10)
    names = [w.path for w in model.trainable_weights]
    assert any("position_embedding" in n for n in names), names
