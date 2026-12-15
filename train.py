"""Train a Keras regressor, test both candidates, and save a replay artifact."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np

from traffic import CalendarAverage, calendar_features, chronological_split, error_metrics, load_traffic, one_row_per_hour

SEED = 42


def train(raw_path: Path | None, output: Path) -> dict:
    hours, audit = one_row_per_hour(load_traffic(raw_path))
    return run_experiment(chronological_split(hours), audit, output)


def run_experiment(splits, audit: dict, output: Path) -> dict:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    train_rows, val_rows, test_rows = splits
    base = CalendarAverage(train_rows)
    scale = max(float(train_rows["traffic_volume"].mean()), 1.0)
    network = tf.keras.Sequential([
        tf.keras.Input(shape=(11,)),
        tf.keras.layers.Dense(48, activation="relu"),
        tf.keras.layers.Dense(24, activation="relu"),
        tf.keras.layers.Dense(1, activation="softplus"),
    ])
    network.compile(optimizer=tf.keras.optimizers.Adam(0.003), loss="mae")

    def dataset(rows, shuffle=False):
        x = calendar_features(rows["date_time"])
        y = rows["traffic_volume"].to_numpy(dtype="float32").reshape(-1, 1) / scale
        data = tf.data.Dataset.from_tensor_slices((x, y))
        if shuffle:
            data = data.shuffle(len(rows), seed=SEED, reshuffle_each_iteration=True)
        opts = tf.data.Options()
        opts.threading.private_threadpool_size = 1
        return data.batch(128).with_options(opts)

    history = network.fit(
        dataset(train_rows, True), validation_data=dataset(val_rows),
        epochs=50, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
    )

    def forecast(rows):
        x = calendar_features(rows["date_time"])
        return {"baseline": base.predict(rows["date_time"]), "keras": network(x, training=False).numpy().ravel().astype(float) * scale}

    def scores(rows, predictions):
        return {name: error_metrics(rows["traffic_volume"], pred) for name, pred in predictions.items()}

    val = scores(val_rows, forecast(val_rows))
    # Freeze the choice before looking at test errors. Prefer simplicity on ties.
    selected = "keras" if val["keras"]["mae"] < val["baseline"]["mae"] else "baseline"
    test_predictions = forecast(test_rows)
    test = scores(test_rows, test_predictions)
    result = {
        "seed": SEED, "data_audit": audit, "selected_model": selected,
        "selected_by": "lower validation MAE",
        "split_rows": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
        "split_ranges": {
            name: [str(rows["date_time"].min()), str(rows["date_time"].max())]
            for name, rows in [("train", train_rows), ("validation", val_rows), ("test", test_rows)]
        },
        "validation": val, "test": test, "epochs_ran": len(history.history["loss"]),
        "near_tie_margin_vehicles": round(val[selected]["mae"]),
        "target_scale": scale, "tensorflow_version": tf.__version__,
    }

    frame = test_rows[["date_time", "traffic_volume"]].rename(columns={"traffic_volume": "actual"}).copy()
    frame["baseline"] = test_predictions["baseline"]
    frame["keras"] = test_predictions["keras"]
    frame["forecast"] = test_predictions[selected]
    output.mkdir(parents=True, exist_ok=True)
    network.save(output / "calendar_model.keras")
    frame.to_csv(output / "replay.csv", index=False, float_format="%.3f")
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, help="Optional local UCI .csv or .csv.gz")
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.out), indent=2))
