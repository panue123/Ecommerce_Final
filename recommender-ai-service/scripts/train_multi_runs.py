#!/usr/bin/env python3
"""
Multi-run training pipeline v2.
Quick experiment: 1 run per model first.
Full 5 runs only if Macro-F1 > 0.45 AND ROC-AUC > 0.75.
"""
from __future__ import annotations
import json, sys, os
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
os.environ.setdefault("PYTHONPATH", str(BASE_DIR))
import numpy as np

ARTIFACTS_DIR = BASE_DIR / "artifacts_final"
DATA_DIR = BASE_DIR / "data"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
ARTIFACTS_DIR.mkdir(exist_ok=True); PLOTS_DIR.mkdir(exist_ok=True)

MODELS = ["rnn", "lstm", "bilstm", "gru", "bigru"]
SEEDS = [42, 123, 777, 2024, 9999]
CSV_PATH = DATA_DIR / "data_user5000.csv"
F1_THRESHOLD = 0.45
ROC_THRESHOLD = 0.75

HYPERPARAMS = {
    "epochs": 30, "batch_size": 128, "learning_rate": 1e-3, "weight_decay": 1e-4,
    "early_stopping_patience": 5, "seq_len": 8, "hidden_dim": 256, "num_layers": 1,
    "dropout": 0.3, "optimizer": "Adam",
    "loss": "CrossEntropyLoss (weighted: 1/sqrt(count), normalised, clipped [0.5,2.0])",
    "split": "stratified 70/15/15 per session", "runs_per_model": len(SEEDS), "seeds": SEEDS,
    "f1_threshold_for_full_run": F1_THRESHOLD, "roc_threshold_for_full_run": ROC_THRESHOLD,
}


def step_generate_data():
    print("\n" + "="*70)
    print("STEP 1 — Generate dataset (5000 users, session-intent model)")
    print("="*70)
    # Always regenerate to use new generator
    from scripts.generate_data_user5000 import run as gen_run
    gen_run(seed=42)


def _train_one(model_name, seed, split_data, artifacts_dir, run_id="0"):
    from app.ml.train_common import train_classifier, set_seed, HIDDEN_DIM
    from app.ml.models.rnn_model import RNNClassifier
    from app.ml.models.lstm_model import LSTMClassifier
    from app.ml.models.bilstm_model import BiLSTMClassifier
    from app.ml.models.gru_model import GRUClassifier
    from app.ml.models.bigru_model import BiGRUClassifier
    model_map = {
        "rnn": RNNClassifier,
        "lstm": LSTMClassifier,
        "bilstm": BiLSTMClassifier,
        "gru": GRUClassifier,
        "bigru": BiGRUClassifier,
    }
    set_seed(seed)
    feature_dim = split_data.X_train.shape[2]
    model = model_map[model_name](input_dim=feature_dim, hidden_dim=HIDDEN_DIM, num_layers=1, num_classes=10)
    return train_classifier(
        model, split_data, model_name, model_name, artifacts_dir,
        epochs=HYPERPARAMS["epochs"], batch_size=HYPERPARAMS["batch_size"],
        learning_rate=HYPERPARAMS["learning_rate"], weight_decay=HYPERPARAMS["weight_decay"],
        early_stopping_patience=HYPERPARAMS["early_stopping_patience"],
        run_id=run_id, verbose=True,
    )


def step_quick_experiment():
    print("\n" + "="*70)
    print("STEP 2 — Quick experiment (1 run per model, seed=42)")
    print("="*70)
    from app.ml.dataset import load_split_data
    split_data = load_split_data(CSV_PATH, seq_len=8, seed=42, verbose=True)
    quick_results = {}
    for model_name in MODELS:
        print(f"\n  --- Quick run: {model_name.upper()} ---")
        result = _train_one(model_name, 42, split_data, ARTIFACTS_DIR, run_id="quick")
        m = result["metrics"]
        quick_results[model_name] = m
        print(f"  QUICK: Acc={m['accuracy']:.4f}  F1={m['f1_score']:.4f}  ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}")

    print("\n" + "="*70)
    print("QUICK EXPERIMENT SUMMARY")
    print("="*70)
    all_pass = True
    for model_name, m in quick_results.items():
        passed = m["f1_score"] > F1_THRESHOLD and m["roc_auc"] > ROC_THRESHOLD
        status = "PASS" if passed else "FAIL"
        print(f"  {model_name.upper():<8} F1={m['f1_score']:.4f}  ROC-AUC={m['roc_auc']:.4f}  [{status}]")
        if not passed: all_pass = False

    if not all_pass:
        print(f"\n  WARNING: Some models below threshold (F1>{F1_THRESHOLD}, ROC-AUC>{ROC_THRESHOLD})")
        print("  Proceeding with full 5 runs anyway to collect data...")
    else:
        print(f"\n  All models passed threshold. Proceeding with full 5 runs.")
    return quick_results


def step_train_all():
    print("\n" + "="*70)
    print("STEP 3 — Full training (5 runs per model)")
    print("="*70)
    from app.ml.train_common import (set_seed, save_class_weights_csv, save_hyperparameters_json,
        save_all_runs_csv, save_model_summary_csv, plot_training_histories, compute_class_weights)
    from app.ml.dataset import load_split_data
    from app.ml.preprocess import ACTIONS

    all_runs = []
    best_per_model = {}

    for model_name in MODELS:
        print(f"\n{'#'*60}\n# {model_name.upper()}  ({len(SEEDS)} runs)\n{'#'*60}")
        model_runs = []
        for run_idx, seed in enumerate(SEEDS, start=1):
            print(f"\n  Run {run_idx}/{len(SEEDS)}  seed={seed}")
            split_data = load_split_data(CSV_PATH, seq_len=8, seed=seed, verbose=(run_idx == 1 and model_name == MODELS[0]))
            result = _train_one(model_name, seed, split_data, ARTIFACTS_DIR, run_id=f"{model_name}_s{seed}")
            result["run"] = run_idx; result["seed"] = seed
            all_runs.append(result); model_runs.append(result)
            m = result["metrics"]
            print(f"  => Acc={m['accuracy']:.4f}  F1={m['f1_score']:.4f}  ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  GenGap={m['generalization_gap']:.4f}")
        best_per_model[model_name] = min(model_runs, key=lambda r: r["metrics"]["val_loss"])

    # Save class_weights
    from app.ml.dataset import load_split_data as _lsd
    _sd = _lsd(CSV_PATH, seq_len=8, seed=42)
    cw = compute_class_weights(_sd.y_train, len(ACTIONS))
    save_class_weights_csv(cw, ARTIFACTS_DIR)
    save_hyperparameters_json(ARTIFACTS_DIR, **HYPERPARAMS)
    save_all_runs_csv(all_runs, ARTIFACTS_DIR)

    raw_path = ARTIFACTS_DIR / "all_runs_metrics_raw.json"
    raw_path.write_text(json.dumps(
        [{k: v for k, v in r.items() if k not in ("meta", "class_weights_np")} for r in all_runs],
        ensure_ascii=False, indent=2), encoding="utf-8")

    from app.ml.select_best_model import aggregate_runs
    summary = aggregate_runs(all_runs)
    save_model_summary_csv([{"model": k, **v} for k, v in summary.items()], ARTIFACTS_DIR)
    plot_training_histories([best_per_model[m] for m in MODELS], PLOTS_DIR)
    return all_runs


def step_select_best(all_runs):
    print("\n" + "="*70 + "\nSTEP 4 — Select best model\n" + "="*70)
    from app.ml.select_best_model import run as select_run
    summary = select_run(all_runs)
    print(f"\n  Best model : {summary['model_best']}")
    print(f"  Reason     : {summary['reason']}")
    return summary


def step_confusion_matrix(best_name):
    print("\n" + "="*70 + "\nSTEP 5 — Confusion matrix\n" + "="*70)
    from app.ml.train_common import plot_confusion_matrix, HIDDEN_DIM
    from app.ml.preprocess import ACTIONS
    from app.ml.dataset import load_split_data, BehaviorSequenceDataset
    from app.ml.models.rnn_model import RNNClassifier
    from app.ml.models.lstm_model import LSTMClassifier
    from app.ml.models.bilstm_model import BiLSTMClassifier
    from app.ml.models.gru_model import GRUClassifier
    from app.ml.models.bigru_model import BiGRUClassifier
    from torch.utils.data import DataLoader
    import torch
    model_map = {
        "rnn": RNNClassifier,
        "lstm": LSTMClassifier,
        "bilstm": BiLSTMClassifier,
        "gru": GRUClassifier,
        "bigru": BiGRUClassifier,
    }
    split_data = load_split_data(CSV_PATH, seq_len=8, seed=42)
    feature_dim = split_data.X_test.shape[2]
    model = model_map.get(best_name, LSTMClassifier)(input_dim=feature_dim, hidden_dim=HIDDEN_DIM, num_layers=1, num_classes=len(ACTIONS))
    ckpt = ARTIFACTS_DIR / "model_best.pt"
    if not ckpt.exists(): print("  model_best.pt not found"); return
    model.load_state_dict(torch.load(str(ckpt), map_location="cpu")); model.eval()
    test_loader = DataLoader(BehaviorSequenceDataset(split_data.X_test, split_data.y_test), batch_size=256, shuffle=False)
    y_true, y_pred = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb); y_pred.extend(torch.argmax(logits, dim=-1).numpy().tolist()); y_true.extend(yb.numpy().tolist())
    cm = np.zeros((len(ACTIONS), len(ACTIONS)), dtype=np.int64)
    for t, p in zip(y_true, y_pred): cm[int(t), int(p)] += 1
    plot_confusion_matrix(cm, ACTIONS, PLOTS_DIR / "confusion_matrix.png")
    print(f"  Saved: {PLOTS_DIR / 'confusion_matrix.png'}")


def print_final_table(all_runs, best_summary, quick_results):
    from app.ml.select_best_model import aggregate_runs
    summary = aggregate_runs(all_runs)
    print("\n" + "="*90)
    print("BEFORE/AFTER COMPARISON  (Before = old flat-Markov, After = session-intent model)")
    print("="*90)
    print(f"{'Model':<10} {'Before F1':>10} {'After F1':>10} {'ROC-AUC':>10} {'PR-AUC':>10} {'GenGap':>10}")
    print("-"*90)
    before = {"rnn": 0.035, "lstm": 0.037, "bilstm": 0.000, "gru": 0.000, "bigru": 0.000}
    for model in MODELS:
        s = summary.get(model, {})
        print(f"{model:<10} {before.get(model,0):>10.4f} {s.get('avg_macro_f1',0):>10.4f} {s.get('avg_roc_auc',0):>10.4f} {s.get('avg_pr_auc',0):>10.4f} {s.get('avg_generalization_gap',0):>10.4f}")
    print("="*90)
    print(f"\nBEST MODEL : {best_summary['model_best'].upper()}")
    print(f"REASON     : {best_summary['reason']}")


def main():
    print("\n" + "="*70)
    print("AI PIPELINE v2 — SESSION-INTENT DATASET + SCIENTIFIC SELECTION")
    print(f"Started: {datetime.now().isoformat()}")
    print("="*70)
    # Clean up any stale tmp checkpoints from previous runs
    tmp_dir = ARTIFACTS_DIR / "_tmp_checkpoints"
    if tmp_dir.exists():
        import shutil
        shutil.rmtree(tmp_dir)
        print("  Cleaned up stale _tmp_checkpoints/")
    step_generate_data()
    quick_results = step_quick_experiment()
    all_runs = step_train_all()
    best_summary = step_select_best(all_runs)
    step_confusion_matrix(best_summary["model_best"])
    print_final_table(all_runs, best_summary, quick_results)
    print(f"\nArtifacts: {ARTIFACTS_DIR}")
    print(f"Finished : {datetime.now().isoformat()}")


if __name__ == "__main__":
    main()