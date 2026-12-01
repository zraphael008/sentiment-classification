"""训练一个固定配置的 TextCNN，仅用验证集选最佳轮次，保留测试集。"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from textcnn import TextCNN, build_vocab, encode

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports" / "textcnn"
MODEL = ROOT / "models" / "textcnn.pt"
CONFIG = {"seed": 42, "max_length": 256, "max_vocab": 8000, "min_freq": 2,
          "embedding_dim": 128, "channels": 128, "kernel_sizes": [3, 4, 5], "dropout": 0.5,
          "batch_size": 64, "learning_rate": 0.001, "weight_decay": 0.0001,
          "max_epochs": 15, "patience": 3, "gradient_clip": 5.0}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed_everything():
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed_all(CONFIG["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)


def read_data(split, audit):
    path = ROOT / "data" / "processed" / f"{split}.tsv"
    assert sha(path) == audit["splits"][split]["sha256"], f"Changed data: {split}"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    texts = [r["text"] for r in rows]
    labels = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)
    assert len(rows) == audit["splits"][split]["rows"]
    assert len(set(texts)) == len(rows) and all(texts)
    return texts, labels


def make_loader(texts, labels, vocab, shuffle=False):
    ids, lengths = encode(texts, vocab, CONFIG["max_length"])
    return DataLoader(TensorDataset(ids, lengths, labels), batch_size=CONFIG["batch_size"],
                      shuffle=shuffle, num_workers=0, pin_memory=True,
                      generator=torch.Generator().manual_seed(CONFIG["seed"]))


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    total_loss, probabilities, labels = 0.0, [], []
    for ids, lengths, target in loader:
        ids, lengths, target = ids.to(device), lengths.to(device), target.to(device)
        logits = model(ids, lengths)
        total_loss += nn.functional.cross_entropy(logits, target, reduction="sum").item()
        probabilities.append(logits.softmax(dim=1).cpu().numpy())
        labels.extend(target.cpu().tolist())
    probs = np.concatenate(probabilities)
    predictions = probs.argmax(axis=1)
    return {"loss": total_loss / len(labels), "accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, average="macro")),
            "positive_f1": float(f1_score(labels, predictions, pos_label=1)),
            "classification_report": classification_report(labels, predictions, labels=[0, 1],
                target_names=["negative", "positive"], output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist()}, probs


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def train():
    if not torch.cuda.is_available():
        raise RuntimeError("本次计划使用 GPU；请先运行 verify_environment.py 检查环境")
    seed_everything()
    device = torch.device("cuda")
    audit = json.loads((ROOT / "reports" / "cleaning_report.json").read_text(encoding="utf-8"))
    x_train, y_train = read_data("train", audit)
    x_val, y_val = read_data("validation", audit)
    assert not set(x_train) & set(x_val)
    vocab = build_vocab(x_train, CONFIG["max_vocab"], CONFIG["min_freq"])
    train_loader = make_loader(x_train, y_train, vocab, shuffle=True)
    train_eval_loader = make_loader(x_train, y_train, vocab)
    val_loader = make_loader(x_val, y_val, vocab)
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    (OUT / "vocabulary.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    model = TextCNN(len(vocab), CONFIG).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    history, best_score, stale = [], -1.0, 0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    print(f"GPU: {torch.cuda.get_device_name(0)}; train={len(x_train)}, validation={len(x_val)}, vocab={len(vocab)}", flush=True)
    for epoch in range(1, CONFIG["max_epochs"] + 1):
        model.train()
        loss_sum = 0.0
        for ids, lengths, target in train_loader:
            ids, lengths, target = ids.to(device), lengths.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(ids, lengths), target)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CONFIG["gradient_clip"])
            optimizer.step()
            loss_sum += loss.item() * len(target)
        validation, _ = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": loss_sum / len(x_train),
               "validation_loss": validation["loss"], "validation_accuracy": validation["accuracy"],
               "validation_macro_f1": validation["macro_f1"]}
        history.append(row)
        print(json.dumps(row), flush=True)
        if validation["macro_f1"] > best_score + 1e-8:
            best_score, stale = validation["macro_f1"], 0
            torch.save({"model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "config": CONFIG, "vocab": vocab, "best_epoch": epoch,
                        "validation_macro_f1": best_score}, MODEL)
        else:
            stale += 1
            if stale >= CONFIG["patience"]:
                print("Early stopping: validation macro F1 did not improve.", flush=True)
                break
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - start
    checkpoint = torch.load(MODEL, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    train_metrics, _ = evaluate(model, train_eval_loader, device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    validation, probs = evaluate(model, val_loader, device)
    torch.cuda.synchronize()
    validation_seconds = time.perf_counter() - start
    assert abs(validation["macro_f1"] - checkpoint["validation_macro_f1"]) < 1e-12
    # 新建模型并加载，检查模型文件可以独立还原预测。
    reloaded = TextCNN(len(vocab), checkpoint["config"]).to(device)
    reloaded.load_state_dict(checkpoint["model_state_dict"])
    _, reloaded_probs = evaluate(reloaded, val_loader, device)
    np.testing.assert_allclose(probs, reloaded_probs, rtol=0, atol=0)
    rows = [{"validation_row_index": i, "label": int(y_val[i]), "predicted_label": int(probs[i].argmax()),
             "positive_probability": float(probs[i, 1]), "text": text} for i, text in enumerate(x_val)]
    write_rows(OUT / "history.tsv", history)
    write_rows(OUT / "validation_predictions.tsv", rows)
    errors = [r for r in rows if r["label"] != r["predicted_label"]]
    if errors:
        write_rows(OUT / "validation_errors.tsv", errors)
    else:
        with (OUT / "validation_errors.tsv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
    coverage = {}
    for split, texts in [("train", x_train), ("validation", x_val)]:
        chars = [c for text in texts for c in text.lower()[:CONFIG["max_length"]]]
        coverage[split] = {"truncated_rows": sum(len(t.lower()) > CONFIG["max_length"] for t in texts),
                           "unknown_character_fraction_after_truncation": sum(c not in vocab for c in chars) / len(chars)}
    metrics = {"model": "Character TextCNN", "config": CONFIG, "best_epoch": checkpoint["best_epoch"],
               "epochs_run": len(history), "best_epoch_selection": "validation macro F1; keep first on tie",
               "device": str(device), "gpu": torch.cuda.get_device_name(0),
               "parameter_count": sum(p.numel() for p in model.parameters()), "vocab_size": len(vocab),
               "train_rows": len(x_train), "validation_rows": len(x_val), "test_evaluated": False,
               "fit_seconds_including_epoch_validation_and_checkpoints": fit_seconds,
               "validation_evaluation_seconds_excluding_encoding": validation_seconds,
               "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
               "train": train_metrics, "validation": validation, "coverage": coverage,
               "model_reload_probabilities_identical": True,
               "data_sha256": {s: sha(ROOT / "data" / "processed" / f"{s}.tsv") for s in ("train", "validation")},
               "model_sha256": sha(MODEL), "code_sha256": {f: sha(ROOT / f) for f in ("textcnn.py", "train_textcnn.py")},
               "versions": {"python": platform.python_version(), "torch": torch.__version__,
                            "cuda_runtime": torch.version.cuda, "numpy": np.__version__, "scikit-learn": sklearn.__version__},
               "reproducibility": "seed 42; deterministic algorithms; num_workers=0; TF32 disabled; cross-hardware/version identity is not guaranteed"}
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best_epoch": metrics["best_epoch"], "epochs_run": len(history),
                      "train_accuracy": train_metrics["accuracy"], "validation_accuracy": validation["accuracy"],
                      "validation_macro_f1": validation["macro_f1"], "fit_seconds": fit_seconds,
                      "validation_errors": len(errors), "test_evaluated": False}, indent=2), flush=True)


@torch.inference_mode()
def predict(text):
    text = text.strip()
    if not text:
        raise ValueError("请输入非空评论")
    checkpoint = torch.load(MODEL, map_location="cpu", weights_only=True)
    config, vocab = checkpoint["config"], checkpoint["vocab"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TextCNN(len(vocab), config).to(device).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    ids, lengths = encode([text], vocab, config["max_length"])
    probs = model(ids.to(device), lengths.to(device)).softmax(dim=1)[0].cpu().tolist()
    label = int(np.argmax(probs))
    print(json.dumps({"text": text, "label": label, "sentiment": "正面" if label else "负面",
                      "positive_probability": probs[1], "truncated": len(text.lower()) > config["max_length"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", help="用最佳模型预测一条评论；省略时训练")
    args = parser.parse_args()
    if args.predict is not None:
        predict(args.predict)
    else:
        train()
