"""冻结现有模型后统一评价保留测试集；不训练、不调参、不覆盖已有最终结果。"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import csv
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from bilstm import BiLSTM
from textcnn import TextCNN, encode
from train_textcnn import sha, seed_everything

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports" / "final"
SPECS = [("baseline", "TF-IDF＋逻辑回归", "tfidf_logreg.joblib"),
         ("textcnn", "TextCNN", "textcnn.pt"), ("bilstm", "BiLSTM", "bilstm.pt")]


def write_rows(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def neural_probabilities(key, texts, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config, vocab = checkpoint["config"], checkpoint["vocab"]
    cls = TextCNN if key == "textcnn" else BiLSTM
    device = torch.device("cuda")
    model = cls(len(vocab), config).to(device).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    ids, lengths = encode(texts, vocab, config["max_length"])
    loader = DataLoader(TensorDataset(ids, lengths), batch_size=config["batch_size"], shuffle=False, num_workers=0)
    values = [model(batch.to(device), length.to(device)).softmax(dim=1).cpu().numpy()
              for batch, length in loader]
    return np.concatenate(values)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit = json.loads((ROOT / "reports/cleaning_report.json").read_text(encoding="utf-8"))
    frozen, training_metrics = {}, {}
    for key, name, filename in SPECS:
        metric = json.loads((ROOT / "reports" / key / "metrics.json").read_text(encoding="utf-8"))
        assert sha(ROOT / "models" / filename) == metric["model_sha256"], f"Changed model: {key}"
        assert metric["test_evaluated"] is False
        assert metric["data_sha256"] == {s: audit["splits"][s]["sha256"] for s in ("train", "validation")}
        code_hashes = metric.get("code_sha256", {"train_baseline.py": metric.get("training_script_sha256")})
        assert all(sha(ROOT / file) == digest for file, digest in code_hashes.items())
        if key != "baseline":
            checkpoint = torch.load(ROOT / "models" / filename, map_location="cpu", weights_only=True)
            assert checkpoint["config"] == metric["config"]
            assert checkpoint["best_epoch"] == metric["best_epoch"]
        frozen[key] = {"name": name, "file": filename, "sha256": metric["model_sha256"],
                       "config": metric["config"], "best_epoch": metric.get("best_epoch"),
                       "training_code_sha256": code_hashes}
        training_metrics[key] = metric
    data_hashes = {s: sha(ROOT / "data/processed" / f"{s}.tsv") for s in ("train", "validation", "test")}
    assert data_hashes == {s: audit["splits"][s]["sha256"] for s in data_hashes}
    selected = max(training_metrics, key=lambda key: training_metrics[key]["validation"]["macro_f1"])
    manifest = {"models": frozen, "data_sha256": data_hashes, "primary_metric": "macro_f1",
                "threshold": 0.5, "tie_prediction": 0, "selected_by_validation_before_test": selected,
                "selection_rule": "largest validation macro F1, original model order breaks ties",
                "evaluation_code_sha256": sha(Path(__file__)), "custom_clean_split": True,
                "no_retraining_or_threshold_tuning": True}
    manifest_file = OUT / "frozen_manifest.json"
    if manifest_file.exists():
        existing = json.loads(manifest_file.read_text(encoding="utf-8"))
        assert all(existing[k] == v for k, v in manifest.items()), "Frozen experiment changed"
    else:
        manifest["frozen_at_shanghai"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
        manifest["written_before_test_predictions"] = True
        manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    result_file = OUT / "test_metrics.json"
    if result_file.exists():
        print("Final results already exist; returning saved metrics without re-evaluation.")
        print(json.dumps(json.loads(result_file.read_text(encoding="utf-8"))["summary"], ensure_ascii=False, indent=2))
        return
    # 冻结清单已写入后，才解析测试文本及标签，随后只做推断。
    with (ROOT / "data/processed/test.tsv").open(encoding="utf-8-sig", newline="") as handle:
        samples = list(csv.DictReader(handle, delimiter="\t"))
    texts = [r["text"] for r in samples]
    labels = np.array([int(r["label"]) for r in samples])
    assert len(samples) == 987 and dict(Counter(labels)) == {0: 455, 1: 532}
    seed_everything()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable; inspect environment before evaluating")
    probabilities, predictions, metrics = {}, {}, {}
    for key, name, filename in SPECS:
        path = ROOT / "models" / filename
        if key == "baseline":
            model = joblib.load(path)
            assert model.classes_.tolist() == [0, 1]
            probabilities[key] = model.predict_proba(texts)
        else:
            probabilities[key] = neural_probabilities(key, texts, path)
        assert probabilities[key].shape == (987, 2)
        assert np.isfinite(probabilities[key]).all()
        np.testing.assert_allclose(probabilities[key].sum(axis=1), 1.0, rtol=1e-6, atol=1e-6)
        predictions[key] = probabilities[key].argmax(axis=1)
        report = classification_report(labels, predictions[key], labels=[0, 1],
                                      target_names=["negative", "positive"], output_dict=True, zero_division=0)
        metrics[key] = {"name": name, "accuracy": float(accuracy_score(labels, predictions[key])),
                        "macro_f1": float(f1_score(labels, predictions[key], average="macro")),
                        "positive_precision": report["positive"]["precision"],
                        "positive_recall": report["positive"]["recall"], "positive_f1": report["positive"]["f1-score"],
                        "roc_auc": float(roc_auc_score(labels, probabilities[key][:, 1])),
                        "classification_report": report,
                        "confusion_matrix": confusion_matrix(labels, predictions[key], labels=[0, 1]).tolist(),
                        "error_count": int((labels != predictions[key]).sum()),
                        "validation_accuracy": training_metrics[key]["validation"]["accuracy"],
                        "validation_macro_f1": training_metrics[key]["validation"]["macro_f1"]}
    all_rows = []
    for index, sample in enumerate(samples):
        row = {"test_row_index": index, "label": int(labels[index]), "text": sample["text"],
               "character_length_lowercase": len(sample["text"].lower()),
               "neural_input_truncated": len(sample["text"].lower()) > 256}
        for key, _, _ in SPECS:
            row[f"{key}_prediction"] = int(predictions[key][index])
            row[f"{key}_positive_probability"] = float(probabilities[key][index, 1])
        row["error_pattern_baseline_textcnn_bilstm"] = "".join(str(int(predictions[k][index] != labels[index])) for k, _, _ in SPECS)
        all_rows.append(row)
    write_rows(OUT / "test_predictions_all.tsv", all_rows)
    for key, _, _ in SPECS:
        write_rows(OUT / f"test_errors_{key}.tsv", [r for r in all_rows if r[f"{key}_prediction"] != r["label"]], fields=list(all_rows[0]))
    patterns = Counter(r["error_pattern_baseline_textcnn_bilstm"] for r in all_rows)
    candidates = []
    for pattern in sorted(patterns):
        if pattern != "000":
            candidates.extend([r for r in all_rows if r["error_pattern_baseline_textcnn_bilstm"] == pattern][:2])
    candidates.extend([r for r in all_rows if r["neural_input_truncated"] and r["error_pattern_baseline_textcnn_bilstm"][1:] != "00"][:2])
    candidates = list({r["test_row_index"]: r for r in candidates}.values())
    (OUT / "error_case_candidates.json").write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = [{"model": key, "name": name, **{k: metrics[key][k] for k in ("accuracy", "macro_f1", "positive_precision", "positive_recall", "positive_f1", "roc_auc", "error_count")}} for key, name, _ in SPECS]
    write_rows(OUT / "test_summary.tsv", summary)
    assert all(sha(ROOT / "models" / spec[2]) == frozen[spec[0]]["sha256"] for spec in SPECS)
    assert all(sha(ROOT / "data/processed" / f"{s}.tsv") == digest for s, digest in data_hashes.items())
    result = {"test_rows": 987, "labels": {"0": 455, "1": 532}, "summary": summary, "models": metrics,
              "error_patterns_order_baseline_textcnn_bilstm": dict(sorted(patterns.items())),
              "selected_before_test": selected, "manifest_sha256": sha(manifest_file),
              "models_and_data_unchanged": True, "threshold_tuned_on_test": False,
              "case_selection": "first two rows per nonzero error pattern, plus first two truncated neural errors; illustrative only"}
    result_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
