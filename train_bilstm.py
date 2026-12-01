"""复用已验收的数据读取和评价方法，训练 BiLSTM，不评价测试集。"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from torch import nn

import train_textcnn as shared
from bilstm import BiLSTM
from textcnn import build_vocab, encode

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports" / "bilstm"
MODEL = ROOT / "models" / "bilstm.pt"
CONFIG = {"seed": 42, "max_length": 256, "max_vocab": 8000, "min_freq": 2,
          "embedding_dim": 128, "hidden_size": 128, "num_layers": 1, "dropout": 0.5,
          "batch_size": 64, "learning_rate": 0.001, "weight_decay": 0.0001,
          "max_epochs": 15, "patience": 3, "gradient_clip": 5.0}


def train():
    if not torch.cuda.is_available():
        raise RuntimeError("请先运行 verify_environment.py 检查 GPU 环境")
    # 数据加载与评估复用 TextCNN 的无模型依赖函数，关键配置必须一致。
    for key in ("seed", "max_length", "batch_size", "max_vocab", "min_freq", "embedding_dim"):
        assert CONFIG[key] == shared.CONFIG[key], f"Shared preprocessing config differs: {key}"
    shared.seed_everything()
    device = torch.device("cuda")
    audit = json.loads((ROOT / "reports/cleaning_report.json").read_text(encoding="utf-8"))
    x_train, y_train = shared.read_data("train", audit)
    x_val, y_val = shared.read_data("validation", audit)
    assert not set(x_train) & set(x_val)
    vocab_path = ROOT / "reports/textcnn/vocabulary.json"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    assert vocab == build_vocab(x_train, CONFIG["max_vocab"], CONFIG["min_freq"])
    train_loader = shared.make_loader(x_train, y_train, vocab, shuffle=True)
    train_eval_loader = shared.make_loader(x_train, y_train, vocab)
    val_loader = shared.make_loader(x_val, y_val, vocab)
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    model = BiLSTM(len(vocab), CONFIG).to(device)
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
            ids, target = ids.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(ids, lengths), target)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CONFIG["gradient_clip"])
            optimizer.step()
            loss_sum += loss.item() * len(target)
        validation, _ = shared.evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": loss_sum / len(x_train), "validation_loss": validation["loss"],
               "validation_accuracy": validation["accuracy"], "validation_macro_f1": validation["macro_f1"]}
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
    train_metrics, _ = shared.evaluate(model, train_eval_loader, device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    validation, probs = shared.evaluate(model, val_loader, device)
    torch.cuda.synchronize()
    evaluation_seconds = time.perf_counter() - start
    assert abs(validation["macro_f1"] - checkpoint["validation_macro_f1"]) < 1e-12
    reloaded = BiLSTM(len(vocab), checkpoint["config"]).to(device)
    reloaded.load_state_dict(checkpoint["model_state_dict"])
    _, reloaded_probs = shared.evaluate(reloaded, val_loader, device)
    np.testing.assert_allclose(probs, reloaded_probs, rtol=0, atol=0)
    rows = [{"validation_row_index": i, "label": int(y_val[i]), "predicted_label": int(probs[i].argmax()),
             "positive_probability": float(probs[i, 1]), "text": text} for i, text in enumerate(x_val)]
    errors = [r for r in rows if r["label"] != r["predicted_label"]]
    shared.write_rows(OUT / "history.tsv", history)
    shared.write_rows(OUT / "validation_predictions.tsv", rows)
    if errors:
        shared.write_rows(OUT / "validation_errors.tsv", errors)
    else:
        with (OUT / "validation_errors.tsv").open("w", encoding="utf-8-sig") as handle:
            handle.write("\t".join(rows[0]) + "\n")
    cnn = json.loads((ROOT / "reports/textcnn/metrics.json").read_text(encoding="utf-8"))
    hashes = {s: shared.sha(ROOT / "data/processed" / f"{s}.tsv") for s in ("train", "validation")}
    assert hashes == cnn["data_sha256"]
    metrics = {"model": "Character BiLSTM", "config": CONFIG, "best_epoch": checkpoint["best_epoch"],
               "epochs_run": len(history), "best_epoch_selection": "validation macro F1; keep first on tie",
               "device": str(device), "gpu": torch.cuda.get_device_name(0), "test_evaluated": False,
               "train_rows": len(x_train), "validation_rows": len(x_val), "vocab_size": len(vocab),
               "vocabulary_source": "same train-only vocabulary as TextCNN", "vocabulary_sha256": shared.sha(vocab_path),
               "coverage": cnn["coverage"], "parameter_count": sum(p.numel() for p in model.parameters()),
               "fit_seconds_including_epoch_validation_and_checkpoints": fit_seconds,
               "validation_evaluation_seconds_excluding_encoding": evaluation_seconds,
               "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
               "train": train_metrics, "validation": validation, "model_reload_probabilities_identical": True,
               "data_sha256": hashes, "model_sha256": shared.sha(MODEL),
               "code_sha256": {name: shared.sha(ROOT / name) for name in ("bilstm.py", "train_bilstm.py", "textcnn.py", "train_textcnn.py")},
               "versions": {"python": platform.python_version(), "torch": torch.__version__,
                            "cuda_runtime": torch.version.cuda, "numpy": np.__version__, "scikit-learn": sklearn.__version__},
               "reproducibility": cnn["reproducibility"]}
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
    model = BiLSTM(len(vocab), config).to(device).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    ids, lengths = encode([text], vocab, config["max_length"])
    probs = model(ids.to(device), lengths).softmax(dim=1)[0].cpu().tolist()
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
