"""Train the original author model and freeze validation-selected checkpoints."""

import contextlib
import gc
import io
import itertools
import json
import math
import platform
from pathlib import Path
from paper67_panel_runtime import bootstrap, digest, patch_compatibility, require, save_json
from panel_protocol import (
    BASE,
    CPD_PATH,
    FEATURE_PATH,
    LEVEL_PATH,
    LOOKBACKS,
    POLICY,
    RESULTS,
    freeze,
    read_table,
)
from panel_features import batches, summarize_daily


def train(args):
    bootstrap(args.device)
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    import keras_tuner as kt

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    patch_compatibility(Path.cwd(), output)
    from mom_trans.deep_momentum_network import LstmDeepMomentumNetworkModel, SharpeValidationLoss
    from settings.hp_grid import (
        HP_HIDDEN_LAYER_SIZE,
        HP_DROPOUT_RATE,
        HP_MAX_GRADIENT_NORM,
        HP_LEARNING_RATE,
        HP_MINIBATCH_SIZE,
    )

    uses_cpd = args.model in ["cpd", "all"]
    if uses_cpd:
        complete_path = RESULTS / "cpd/CPD_COMPLETE.json"
        require(
            complete_path.is_file() and CPD_PATH.is_file(),
            "Complete CPD feature outputs are missing. A GP smoke test does not produce them.",
        )
        complete = json.loads(complete_path.read_text())
        require(
            complete["cpd_features_sha256"] == digest(CPD_PATH)
            and complete["config"]["features_sha256"] == digest(FEATURE_PATH)
            and complete["config"]["levels_sha256"] == digest(LEVEL_PATH),
            "CPD inputs or source feature hashes differ.",
        )
    frame = read_table(CPD_PATH if uses_cpd else FEATURE_PATH)
    require(frame.code.nunique() == 24, "The training panel must contain exactly 24 assets.")
    tf.config.set_soft_device_placement(True)
    gpus = tf.config.list_physical_devices("GPU")
    if args.device == "gpu":
        require(gpus, "TensorFlow did not detect the GPU.")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    device = "/GPU:0" if args.device == "gpu" else "/CPU:0"
    names = [
        "hidden_layer_size",
        "dropout_rate",
        "max_gradient_norm",
        "learning_rate",
        "batch_size",
    ]
    grid = list(
        itertools.product(
            HP_HIDDEN_LAYER_SIZE,
            HP_DROPOUT_RATE,
            HP_MAX_GRADIENT_NORM,
            HP_LEARNING_RATE,
            HP_MINIBATCH_SIZE,
        )
    )
    require(
        1 <= args.trials <= len(grid) and args.epochs > 0 and args.patience > 0,
        "Invalid search budget.",
    )
    indices = np.random.default_rng(args.seed).permutation(len(grid))[: args.trials]
    candidates = [dict(zip(names, grid[int(i)])) for i in indices]
    variants = ([None] if args.model in ["lstm", "all"] else []) + (
        LOOKBACKS if args.model in ["cpd", "all"] else []
    )
    cfg = {
        "seed": args.seed,
        "trials_per_variant": args.trials,
        "epochs": args.epochs,
        "patience": args.patience,
        "device": device,
        "model": args.model,
        "lookbacks": LOOKBACKS,
        "feature_sha256": digest(CPD_PATH if args.model in ["cpd", "all"] else FEATURE_PATH),
        "preparation_sha256": digest(RESULTS / "preparation/preparation_config.json"),
        "baseline_sha256": digest(RESULTS / "preparation/baseline_asset_intervals.csv"),
        "frozen_lstm_config_sha256": digest(Path(args.frozen_lstm) / "run_config.json")
        if args.frozen_lstm
        else None,
        "candidates": candidates,
        "validation_only": args.validation_only,
        "policy": POLICY,
        "tensorflow": tf.__version__,
        "python": platform.python_version(),
        "budget_is_smoke": args.trials != 50 or args.epochs != 300 or args.patience != 25,
        "author_model_sha256": digest(Path("mom_trans/deep_momentum_network.py")),
        "author_batch_sha256": digest(Path("mom_trans/model_inputs.py")),
        "panel_source_hashes": {
            p.name: digest(p) for p in sorted(Path(__file__).parent.glob("panel_*.py"))
        },
        "runner_sha256": digest(Path(__file__).with_name("run_wrds_panel24.py")),
    }
    freeze(output / "run_config.json", cfg)
    if args.frozen_lstm:
        require(args.model == "cpd", "--frozen-lstm applies only to --model cpd.")
        previous = json.loads((Path(args.frozen_lstm) / "run_config.json").read_text())
        require(
            (Path(args.frozen_lstm) / "RUN_COMPLETE.json").is_file(),
            "The frozen ordinary LSTM run is not complete.",
        )
        for key in [
            "seed",
            "trials_per_variant",
            "epochs",
            "patience",
            "candidates",
            "policy",
            "preparation_sha256",
            "baseline_sha256",
        ]:
            require(previous[key] == cfg[key], "Frozen LSTM search or data differs: " + key)
        require(
            previous["feature_sha256"] == digest(FEATURE_PATH), "Frozen LSTM feature data differ."
        )
    all_statuses = []
    selected = []
    for lbw in variants:
        variant = "lstm" if lbw is None else "cpd_%d" % lbw
        columns = BASE if lbw is None else BASE + ["cp_score_%d" % lbw, "cp_rl_%d" % lbw]
        training, validation = batches(frame, columns)
        network = object.__new__(LstmDeepMomentumNetworkModel)
        network.time_steps, network.input_size, network.output_size = 63, len(columns), 1
        network.n_multiprocessing_workers = 1
        time_indices, num_time = network._index_times(validation["date"])
        # Convert the author's per-date mean into sum / fixed 24 without
        # changing its callback, Sharpe statistic, checkpointing, or patience.
        counts = np.bincount(time_indices.ravel(), minlength=num_time)
        counts[0] = 0
        validation_returns = validation["outputs"] * counts[time_indices] / 24.0

        def build(hp_values, seed):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            hp = kt.HyperParameters()
            for key in names[:-1]:
                hp.Fixed(key, hp_values[key])
            with tf.device(device):
                model = network.model_builder(hp)
            require(
                np.isclose(
                    float(model.optimizer.learning_rate.numpy()), hp_values["learning_rate"]
                ),
                "Learning-rate mismatch.",
            )
            if args.device == "gpu":
                require("GPU" in model.weights[0].device, "Variables are not on GPU.")
            return model

        class AuditValidation(SharpeValidationLoss):
            def __init__(self, checkpoint, history, label):
                super().__init__(
                    validation["inputs"],
                    validation_returns,
                    time_indices,
                    num_time,
                    args.patience,
                    1,
                    weights_save_location=str(checkpoint),
                )
                self.history_path, self.label = history, label
                self.records, self.best_epoch, self.best_steps = [], 0, 0

            def on_epoch_end(self, epoch, logs=None):
                if logs is None or not np.isfinite(logs["loss"]):
                    raise FloatingPointError("Non-finite training loss.")
                previous = self.best_sharpe
                steps = int(self.model.optimizer.iterations.numpy())
                with contextlib.redirect_stdout(io.StringIO()):
                    super().on_epoch_end(epoch, logs)
                if not np.isfinite(logs["sharpe"]):
                    raise FloatingPointError("Non-finite validation Sharpe.")
                if self.best_sharpe > previous:
                    self.best_epoch, self.best_steps = epoch + 1, steps
                self.records.append(
                    {
                        "epoch": epoch + 1,
                        "loss": float(logs["loss"]),
                        "validation_sharpe": float(logs["sharpe"]),
                        "optimizer_steps": steps,
                    }
                )
                pd.DataFrame(self.records).to_csv(self.history_path, index=False)
                if epoch == 0 or (epoch + 1) % 5 == 0 or self.model.stop_training:
                    print(
                        "%s | epoch %d/%d | loss %.5f | validation %.5f | best %.5f | steps %d"
                        % (
                            self.label,
                            epoch + 1,
                            args.epochs,
                            logs["loss"],
                            logs["sharpe"],
                            self.best_sharpe,
                            steps,
                        ),
                        flush=True,
                    )

        statuses = []
        for trial, hp_values in enumerate(candidates, 1):
            td = output / variant / ("trial_%03d" % trial)
            td.mkdir(parents=True, exist_ok=True)
            status_path = td / "status.json"
            checkpoint = td / "best.weights.h5"
            if status_path.exists():
                row = json.loads(status_path.read_text())
                require(row["parameters"] == hp_values, "Saved trial parameters differ.")
                require(
                    row["status"] != "completed" or checkpoint.is_file(),
                    "Saved checkpoint missing.",
                )
                statuses.append(row)
                continue
            seed = args.seed + 1009 * trial
            model = build(hp_values, seed)
            label = "%s trial %d/%d" % (variant, trial, args.trials)
            print("Starting", label, hp_values, "| device", model.weights[0].device, flush=True)
            callback = AuditValidation(checkpoint, td / "history.csv", label)
            try:
                initial = model.predict(validation["inputs"], verbose=0) * validation_returns
                initial_daily = (
                    np.bincount(time_indices.ravel(), weights=initial.ravel(), minlength=num_time)[
                        1:
                    ]
                    / counts[1:]
                )
                initial_sharpe = float(
                    initial_daily.mean() / np.sqrt(initial_daily.var() + 1e-9) * np.sqrt(252)
                )
                if not np.isfinite(initial_sharpe):
                    raise FloatingPointError("Non-finite untrained validation diagnostic.")
                save_json(
                    td / "initial_validation.json",
                    {
                        "untrained_validation_sharpe_diagnostic": initial_sharpe,
                        "eligible_for_model_selection": False,
                    },
                )
                model.fit(
                    training["inputs"],
                    training["outputs"],
                    sample_weight=training["active_entries"],
                    batch_size=hp_values["batch_size"],
                    epochs=args.epochs,
                    callbacks=[callback],
                    shuffle=True,
                    verbose=0,
                )
                require(checkpoint.is_file(), "No finite validation checkpoint.")
                row = {
                    "variant": variant,
                    "lookback": lbw,
                    "trial": trial,
                    "seed": seed,
                    "parameters": hp_values,
                    "status": "completed",
                    "validation_sharpe": float(callback.best_sharpe),
                    "best_epoch": callback.best_epoch,
                    "optimizer_steps_in_best_checkpoint": callback.best_steps,
                    "epochs_ran": len(callback.records),
                    "checkpoint": str(checkpoint),
                    "training_sequences": int(len(training["inputs"])),
                    "batches_per_epoch": int(
                        math.ceil(len(training["inputs"]) / hp_values["batch_size"])
                    ),
                }
            except (FloatingPointError, tf.errors.InvalidArgumentError) as error:
                row = {
                    "variant": variant,
                    "lookback": lbw,
                    "trial": trial,
                    "seed": seed,
                    "parameters": hp_values,
                    "status": "failed_nonfinite",
                    "validation_sharpe": None,
                    "error": str(error)[-1000:],
                }
            save_json(status_path, row)
            statuses.append(row)
            pd.DataFrame(statuses).to_csv(output / variant / "search_results.csv", index=False)
            del model, callback
            gc.collect()
        good = [r for r in statuses if r["status"] == "completed"]
        require(good, "All trials failed for " + variant)
        winner = max(good, key=lambda r: r["validation_sharpe"])
        selected.append(winner)
        all_statuses.extend(statuses)
        save_json(output / variant / "best_validation.json", winner)
    winners = {}
    plain = [r for r in selected if r["lookback"] is None]
    cp = [r for r in selected if r["lookback"] is not None]
    if plain:
        winners["lstm"] = plain[0]
    if cp:
        winners["lstm_cpd"] = max(cp, key=lambda r: r["validation_sharpe"])
    save_json(output / "SELECTED_USING_VALIDATION_ONLY.json", winners)
    if args.validation_only:
        print("No test predictions or test metrics were computed.")
        print("PANEL24_TRAINING_CHECK_OK", flush=True)
        return
    comparison = pd.read_csv(
        RESULTS / "preparation/baseline_asset_intervals.csv",
        parse_dates=["signal_date", "target_date"],
    )
    if args.frozen_lstm:
        frozen = pd.read_csv(
            Path(args.frozen_lstm) / "asset_comparison_2019_2020.csv", parse_dates=["target_date"]
        )
        comparison = comparison.merge(
            frozen[["segment", "target_date", "lstm_position"]],
            on=["segment", "target_date"],
            how="left",
            validate="one_to_one",
        )
        require(
            comparison.lstm_position.notna().all(),
            "Frozen LSTM predictions do not match common test intervals.",
        )
        comparison["lstm_author_gross"] = comparison.lstm_position * comparison.target_returns
        comparison["lstm_raw_gross"] = comparison.lstm_position * comparison.raw_scaled_target
    for name, best in winners.items():
        lbw = best["lookback"]
        columns = BASE if lbw is None else BASE + ["cp_score_%d" % lbw, "cp_rl_%d" % lbw]
        network.input_size = len(columns)
        model = build(best["parameters"], best["seed"])
        model.optimizer.build(model.trainable_variables)
        model.load_weights(best["checkpoint"])
        batch = batches(frame, columns, test=True)
        positions = model.predict(batch["inputs"], verbose=0)[:, -1, 0]
        require(
            np.isfinite(positions).all() and (np.abs(positions) <= 1 + 1e-6).all(),
            "Invalid predicted positions.",
        )
        # Saved checkpoint replay is checked on the same runtime and backend.
        replay = model.predict(batch["inputs"], verbose=0)[:, -1, 0]
        np.testing.assert_allclose(positions, replay, rtol=1e-6, atol=1e-7)
        pred = pd.DataFrame(
            {
                "segment": batch["identifier"][:, -1, 0],
                "target_date": pd.to_datetime(batch["date"][:, -1, 0]),
                name + "_position": positions,
            }
        )
        comparison = comparison.merge(
            pred, on=["segment", "target_date"], how="left", validate="one_to_one"
        )
        require(
            comparison[name + "_position"].notna().all(), "A common test prediction is missing."
        )
        comparison[name + "_author_gross"] = (
            comparison[name + "_position"] * comparison.target_returns
        )
        comparison[name + "_raw_gross"] = (
            comparison[name + "_position"] * comparison.raw_scaled_target
        )
        model.save_weights(str(output / ("best_%s.weights.h5" % name)))
        del model
        gc.collect()
    comparison.to_csv(output / "asset_comparison_2019_2020.csv", index=False)
    cols = [c for c in comparison if c.endswith("_gross")]
    daily = comparison.groupby("target_date")[cols].sum() / 24
    daily.index.name = "return_date"
    daily.to_csv(output / "daily_comparison_2019_2020.csv")
    summary = summarize_daily(daily)
    summary.to_csv(output / "comparison_2019_2020.csv", index=False)
    save_json(
        output / "RUN_COMPLETE.json",
        {
            "attempted_trials": len(all_statuses),
            "completed_trials": sum(r["status"] == "completed" for r in all_statuses),
            "common_intervals": len(daily),
            "assets": 24,
            "device": device,
            "budget_is_smoke": cfg["budget_is_smoke"],
            "policy": POLICY,
            "gpu_details": [tf.config.experimental.get_device_details(g) for g in gpus],
        },
    )
    print("PANEL24_TRAINING_RUN_OK", flush=True)
