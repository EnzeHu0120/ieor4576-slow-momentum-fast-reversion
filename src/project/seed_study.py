"""Retrain the two validation-selected networks under paired initialization seeds."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .features import config


def build_network(hp, input_size):
    """Identical architecture for validation training and frozen-weight inference."""
    import keras_tuner as kt
    from mom_trans.deep_momentum_network import LstmDeepMomentumNetworkModel

    network = object.__new__(LstmDeepMomentumNetworkModel)
    network.time_steps, network.input_size, network.output_size = 63, input_size, 1
    parameters = kt.HyperParameters()
    for key, value in hp.items():
        if key != "batch_size":
            parameters.Fixed(key, value)
    return network.model_builder(parameters)


def validation_callback(tf, valid, settings):
    """Select each refit independently, using only its validation calendar."""
    val_dates = valid["date"].reshape(-1)
    active = val_dates != ""
    _, day = np.unique(val_dates[active], return_inverse=True)

    class SelectOnValidation(tf.keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            self.best, self.best_epoch, self.weights, self.history = (
                -np.inf,
                0,
                None,
                [],
            )

        def on_epoch_end(self, epoch, logs=None):
            pos = self.model(valid["inputs"], training=False).numpy()
            pnl = (pos * valid["outputs"]).reshape(-1)[active]
            daily = np.bincount(day, weights=pnl) / len(settings["universe_codes"])
            score = float(np.sqrt(252) * daily.mean() / np.sqrt(daily.var() + 1e-9))
            if not np.isfinite([score, logs["loss"]]).all():
                raise ValueError("Non-finite training or validation metric.")
            self.history.append((epoch + 1, float(logs["loss"]), score))
            if score > self.best + 1e-4:
                self.best, self.best_epoch = score, epoch + 1
                self.weights = self.model.get_weights()
            if epoch + 1 - self.best_epoch >= settings["patience"]:
                self.model.stop_training = True

    return SelectOnValidation()


def fit_pair(seed, output=None):
    # Set before importing TensorFlow. Phase 1 used its legacy Keras frontend.
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    import tensorflow as tf

    sys.path.insert(0, str(Path(__file__).parent / "author_code"))
    from run_wrds_panel24 import BASE, batches, read_table

    settings = config()
    if seed not in settings["seed_study"]["seeds"]:
        raise ValueError("Seed outside configured paired experiment.")
    source = paths.PROCESSED / "features_cpd.csv"
    expected = json.loads((paths.RUNS / "cpd/CPD_COMPLETE.json").read_text())["cpd_features_sha256"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError("Feature cache differs from the signed-off experiment.")
    frame = read_table(source)
    common = pd.read_csv(
        paths.RUNS / "cpd_seed67" / "asset_comparison_2019_2020.csv",
        usecols=["segment", "target_date"],
        parse_dates=["target_date"],
    )
    folder = (output or paths.FITS) / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    tf.config.experimental.enable_op_determinism()

    for name, family, selection in [
        ("lstm", "lstm", "lstm"),
        ("lstm_cpd_validated", "cpd", "lstm_cpd"),
    ]:
        choice = json.loads(
            (paths.RUNS / f"{family}_seed67" / "SELECTED_USING_VALIDATION_ONLY.json").read_text()
        )[selection]
        hp = choice["parameters"]
        cols = list(BASE)
        if choice["lookback"]:
            cols += [f"{prefix}_{choice['lookback']}" for prefix in ("cp_score", "cp_rl")]
        train, valid = batches(frame, cols)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        model = build_network(hp, len(cols))

        selector = validation_callback(tf, valid, settings)
        model.fit(
            train["inputs"],
            train["outputs"],
            sample_weight=train["active_entries"],
            batch_size=hp["batch_size"],
            epochs=settings["max_epochs"],
            shuffle=True,
            verbose=0,
            callbacks=[selector],
        )
        model.set_weights(selector.weights)
        test = batches(frame, cols, test=True)
        positions = np.concatenate(
            [
                model(chunk, training=False).numpy()[:, -1, 0]
                for chunk in np.array_split(test["inputs"], 96)
            ]
        )
        endpoints = pd.DataFrame(
            {
                "segment": test["identifier"][:, -1, 0],
                "target_date": pd.to_datetime(test["date"][:, -1, 0]),
                "position": positions,
            }
        )
        panel = endpoints.merge(
            frame[["segment", "target_date", "target_returns", "daily_vol"]],
            validate="one_to_one",
        ).sort_values(["segment", "target_date"])
        exposure = panel.position * 0.15 / (panel.daily_vol * np.sqrt(252))
        panel["turnover"] = exposure.groupby(panel.segment).diff().abs().fillna(0.0)
        panel["gross"] = panel.position * panel.target_returns
        matched = common.merge(panel, how="left", validate="one_to_one")
        if (
            matched[["gross", "turnover"]].isna().any().any()
            or not matched.groupby("target_date").size().eq(24).all()
        ):
            raise ValueError("Missing held-out prediction or incomplete common panel.")
        daily = matched.groupby("target_date")[["gross", "turnover"]].mean()
        daily.to_csv(folder / f"{name}_daily.csv")
        pd.DataFrame(selector.history, columns=["epoch", "loss", "validation_sharpe"]).to_csv(
            folder / f"{name}_history.csv", index=False
        )
        # Keep only the validation winner locally. No 2021 data entered this fit.
        checkpoint = folder / f"{name}_weights.npz"
        np.savez(checkpoint, *selector.weights)
        evidence = {
            "weights_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "seed": seed,
            "model": name,
            "parameters": hp,
            "cpd_lookback": choice["lookback"],
            "best_epoch": selector.best_epoch,
            "validation_sharpe": selector.best,
            "epochs_run": len(selector.history),
            "test_intervals": len(daily),
            "feature_sha256": expected,
            "tensorflow": tf.__version__,
            "full_search_repeated": False,
        }
        (folder / f"{name}_fit.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print(f"SEED_FIT_OK {seed} {name} {len(selector.history)} epochs", flush=True)


def refit_all():
    """Isolate each pair in a fresh CPU process with the original thread settings."""
    env = os.environ.copy()
    env.update(
        TF_NUM_INTRAOP_THREADS="2",
        TF_NUM_INTEROP_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="-1",
        TF_USE_LEGACY_KERAS="1",
    )
    script = paths.ROOT / "scripts/refit_seeds.py"
    for seed in config()["seed_study"]["seeds"]:
        subprocess.run(
            [sys.executable, str(script), "--seed", str(seed)], env=env, cwd=paths.ROOT, check=True
        )
