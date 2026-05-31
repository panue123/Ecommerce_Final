#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${SERVICE_ROOT}"

echo "[clean] Removing ML artifacts..."
rm -f artifacts/rnn_model.pt \
      artifacts/lstm_model.pt \
      artifacts/bilstm_model.pt \
      artifacts/gru_model.pt \
      artifacts/bigru_model.pt \
      artifacts/model_best.pt \
      artifacts/rnn_model_meta.json \
      artifacts/lstm_model_meta.json \
      artifacts/bilstm_model_meta.json \
      artifacts/gru_model_meta.json \
      artifacts/bigru_model_meta.json \
      artifacts/model_best_meta.json \
      artifacts/model_best_summary.json \
      artifacts/all_model_results.json \
      artifacts/all_runs_metrics_raw.json \
      artifacts/dataset_report.json \
      artifacts/metrics_report.json \
      artifacts/metrics_report.csv

rm -f artifacts/plots/training_loss.png \
      artifacts/plots/validation_loss.png \
      artifacts/plots/roc_auc_comparison.png \
      artifacts/plots/pr_auc_comparison.png \
      artifacts/plots/macro_f1_comparison.png \
      artifacts/plots/accuracy_comparison.png \
      artifacts/plots/model_comparison_bar.png \
      artifacts/plots/generalization_gap_comparison.png \
      artifacts/plots/train_vs_val_loss_scatter.png \
      artifacts/plots/metric_heatmap.png

echo "[run] Regenerating dataset..."
python scripts/generate_data_user500.py

echo "[run] Training RNN/LSTM/BiLSTM/GRU/BiGRU..."
python -m app.ml.evaluate_models

echo "[run] Selecting model_best..."
python -m app.ml.select_best_model

echo "[done] Clean retrain completed."
