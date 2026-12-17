"""実験を実行するコマンド（CLI）。

使い方の例:
  python -m cryptobench --quick                      # 動作確認（数分）
  python -m cryptobench --ciphers Vigenere --models CNN Transformer
  python -m cryptobench --runs 3                     # v1 のコードと同じ規模で3回実行

v1から実行の流れを次のように変えた。
- 1回の実行ごとにシードを決め、Python・NumPy・TensorFlowの乱数をすべて固定する。
- 暗号ごとにデータを1回だけ作り、同じデータで4つのモデルを比べる。
- EarlyStopping の判断にはテストデータではなく検証データを使う。
- --runs で複数回実行し、平均と標準偏差を出す。
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from . import config
from .ciphers import get_cipher
from .dataset import build_dataset, load_corpus, split_corpus, split_train_val
from .evaluate import (
    char_accuracy,
    choose_pairs,
    discrimination_accuracy,
    letter_frequencies,
    majority_letter_accuracy,
    plot_metric,
    space_baseline_probs,
    summarize,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AI vs. Cryptography benchmark (v2)")
    p.add_argument("--ciphers", nargs="+", default=config.CIPHERS, choices=config.CIPHERS)
    p.add_argument("--models", nargs="+", default=config.MODELS, choices=config.MODELS)
    p.add_argument("--train-samples", type=int, default=config.N_TRAIN_SAMPLES)
    p.add_argument("--test-samples", type=int, default=config.N_TEST_SAMPLES)
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--disc-samples", type=int, default=config.N_DISC_EVAL)
    p.add_argument(
        "--runs", type=int, default=1, help="同じ条件で何回実行するか（シードを1ずつ変える）"
    )
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument(
        "--deterministic", action="store_true", help="TensorFlowの計算も決定的にする（遅くなる）"
    )
    p.add_argument("--output-dir", default="results")
    p.add_argument(
        "--no-spaces",
        action="store_true",
        help="平文からスペースを取り除く（スペースの位置から情報が漏れない条件で測る）",
    )
    p.add_argument("--quick", action="store_true", help="動作確認用の小さな設定で実行する")
    args = p.parse_args(argv)
    if args.quick:
        args.train_samples, args.test_samples = 400, 100
        args.epochs, args.disc_samples = 1, 50
    return args


def run_one(args, run: int, seed: int, train_text: str, test_text: str) -> list[dict]:
    """1回分の実行。全部の暗号×モデルを試して、結果の行を返す。"""
    import keras
    import tensorflow as tf

    from .models import build_model

    rows = []
    for cipher_name in args.ciphers:
        cipher = get_cipher(cipher_name)
        x_all, y_all = build_dataset(
            train_text, cipher, args.train_samples, config.SEQ_LEN, seed, "train"
        )
        x_train, y_train, x_val, y_val = split_train_val(x_all, y_all, config.VAL_RATIO)
        x_test, y_test = build_dataset(
            test_text, cipher, args.test_samples, config.SEQ_LEN, seed, "test"
        )
        print(
            f"[run {run}] {cipher_name}: train={len(x_train)} val={len(x_val)} "
            f"test={len(x_test)} input_len={x_train.shape[1]}"
        )

        # 識別タスクで使うサンプルの組。4つのモデルで同じ組を使う。
        idx, fake = choose_pairs(len(y_test), args.disc_samples, np.random.default_rng(seed))
        # スペースの位置を写すだけで何も復号しない比較用モデルの識別精度
        if cipher.tokens_per_char == 1:
            base_probs = space_baseline_probs(x_test[idx], letter_frequencies(y_train))
            baseline = discrimination_accuracy(base_probs, y_test[idx], y_test[fake])
        else:
            baseline = float("nan")  # RSAは暗号文のトークンが文字に対応しないので使えない
        majority = majority_letter_accuracy(y_train, y_test)
        print(
            f"  baselines: majority-letter char_acc={majority:.2f}%, space-copy disc_acc={baseline:.2f}%"
        )

        for model_name in args.models:
            keras.backend.clear_session()
            keras.utils.set_random_seed(seed)  # Python・NumPy・TensorFlowの乱数をまとめて固定
            model = build_model(model_name, x_train.shape[1], cipher.input_vocab_size)
            model.compile(
                optimizer=keras.optimizers.Adam(
                    learning_rate=config.learning_rate_for(cipher_name)
                ),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            early_stop = keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=config.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
            )
            start = time.perf_counter()
            history = model.fit(
                x_train,
                y_train,
                validation_data=(x_val, y_val),  # テストデータは使わない
                batch_size=args.batch_size,
                epochs=args.epochs,
                callbacks=[early_stop],
                verbose=2,
            )
            train_time = time.perf_counter() - start

            probs = model.predict(x_test, batch_size=256, verbose=0)
            char_acc = char_accuracy(y_test, probs.argmax(axis=-1))
            disc_acc = discrimination_accuracy(probs[idx], y_test[idx], y_test[fake])
            print(f"  {model_name}: char_acc={char_acc:.2f}% disc_acc={disc_acc:.2f}%")

            rows.append(
                {
                    "spaces": "no" if args.no_spaces else "yes",
                    "run": run,
                    "seed": seed,
                    "cipher": cipher_name,
                    "model": model_name,
                    "char_accuracy": round(char_acc, 4),
                    "disc_accuracy": round(disc_acc, 4),
                    "majority_baseline_char": round(majority, 4),
                    "space_baseline_disc": round(baseline, 4),
                    "epochs_trained": len(history.history["loss"]),
                    "train_time_sec": round(train_time, 1),
                    "n_train": len(x_train),
                    "n_val": len(x_val),
                    "n_test": len(x_test),
                    "tensorflow": tf.__version__,
                }
            )
            del model
    return rows


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.deterministic:
        import tensorflow as tf

        tf.config.experimental.enable_op_determinism()

    # v1と同じく、サンプル数×長さ×2 文字を超えるまで本を読み込む
    corpus = load_corpus(
        target_len=args.train_samples * config.SEQ_LEN * 2, keep_spaces=not args.no_spaces
    )
    train_text, test_text = split_corpus(corpus, config.CORPUS_SPLIT_RATIO)
    print(f"corpus: {len(corpus):,} chars (train {len(train_text):,} / test {len(test_text):,})")

    rows = []
    for run in range(args.runs):
        rows += run_one(args, run, args.seed + run, train_text, test_text)

    os.makedirs(args.output_dir, exist_ok=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(args.output_dir, "runs.csv"), index=False)
    summary = summarize(runs)
    summary.to_csv(os.path.join(args.output_dir, "summary.csv"), index=False)
    plot_metric(
        runs,
        "char_accuracy",
        "Decryption Accuracy (Character Match)",
        os.path.join(args.output_dir, "char_accuracy.png"),
    )
    plot_metric(
        runs,
        "disc_accuracy",
        "Discrimination Accuracy (Judged by AI Confidence)",
        os.path.join(args.output_dir, "disc_accuracy.png"),
        chance=50,
    )
    print(summary.to_string(index=False))
    print(f"saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
