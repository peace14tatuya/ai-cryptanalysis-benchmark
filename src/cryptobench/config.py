"""実験の設定値と、文字とIDの対応表。

値はすべて v1（研究時の実装）と同じにしてある。
v2で増やしたのは、乱数シード（SEED）と検証データの割合（VAL_RATIO）だけ。
"""

import string

# --- 文字とIDの対応（v1と同じ） ---
# 0 = PAD（長さをそろえるための詰め物）、1 = スペース、2〜27 = a〜z
PAD_ID = 0
SPACE_ID = 1
CHAR_TO_ID: dict[str, int] = {" ": SPACE_ID}
CHAR_TO_ID.update({c: i + 2 for i, c in enumerate(string.ascii_lowercase)})
ID_TO_CHAR: dict[int, str] = {i: c for c, i in CHAR_TO_ID.items()}
ID_TO_CHAR[PAD_ID] = ""

# 平文側の語彙数（PAD + スペース + 26文字）。古典暗号は暗号文側も同じ。
VOCAB_SIZE = 28

CIPHERS = ["SimpleSubstitution", "Vigenere", "Enigma_1", "Enigma_2", "Enigma_3", "SimpleRSA"]
MODELS = ["Seq2Seq", "Attn_Seq2Seq", "CNN", "Transformer"]

# --- 実験の規模（v1と同じ） ---
SEQ_LEN = 100  # 1サンプルの平文の長さ
N_TRAIN_SAMPLES = 30000  # 訓練用コーパスから取るサンプル数（ここから検証用を分ける）
N_TEST_SAMPLES = 4000  # テスト用コーパスから取るサンプル数
BATCH_SIZE = 128
EPOCHS = 15
EARLY_STOPPING_PATIENCE = 5
N_DISC_EVAL = 1000  # 識別タスクで使うテストサンプル数
CORPUS_SPLIT_RATIO = 0.9  # コーパスの前90%を訓練用、後ろ10%をテスト用にする

# --- v2で追加 ---
VAL_RATIO = 0.1  # 訓練サンプルのうち、検証（EarlyStoppingの判断）に回す割合
SEED = 42


def learning_rate_for(cipher_name: str) -> float:
    """v1と同じ学習率。エニグマとRSAは学習が難しいので小さめにする。"""
    if cipher_name.startswith("Enigma") or cipher_name == "SimpleRSA":
        return 3e-4
    return 5e-4
