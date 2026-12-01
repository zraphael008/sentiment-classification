"""只训练 TF-IDF + 逻辑回归基准，用验证集评价；不读取测试集。"""
import argparse
import csv
import hashlib
import json
import platform
import time
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
OUT = ROOT / "reports" / "baseline"
MODEL = ROOT / "models" / "tfidf_logreg.joblib"
CONFIG = {"seed": 42, "analyzer": "char", "ngram_range": [1, 2], "min_df": 2,
          "max_features": 50000, "sublinear_tf": True, "C": 1.0,
          "solver": "liblinear", "max_iter": 1000, "decision_threshold": 0.5}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_split(split, audit):
    path = DATA / f"{split}.tsv"
    if sha256(path) != audit["splits"][split]["sha256"]:
        raise ValueError(f"{split} differs from the recorded clean split; inspect before training")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != ["label", "text"]:
            raise ValueError(f"Unexpected fields in {split}")
        rows = list(reader)
    texts = [r["text"] for r in rows]
    labels = np.array([int(r["label"]) for r in rows])
    assert len(rows) == audit["splits"][split]["rows"]
    assert len(set(texts)) == len(texts) and all(t and t == t.strip() for t in texts)
    assert set(labels) == {0, 1}
    return texts, labels


def score(labels, predictions):
    return {"accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, average="macro")),
            "positive_f1": float(f1_score(labels, predictions, pos_label=1)),
            "classification_report": classification_report(labels, predictions, labels=[0, 1],
                target_names=["negative", "positive"], output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist()}


def predict(text):
    text = text.strip()
    if not text:
        raise ValueError("请输入非空评论")
    model = joblib.load(MODEL)
    p = model.predict_proba([text])[0]
    label = int(model.classes_[np.argmax(p)])
    print(json.dumps({"text": text, "label": label, "sentiment": "正面" if label else "负面",
                      "positive_probability": float(p[1])}, ensure_ascii=False, indent=2))


def train():
    warnings.simplefilter("error", ConvergenceWarning)
    audit = json.loads((ROOT / "reports" / "cleaning_report.json").read_text(encoding="utf-8"))
    x_train, y_train = read_split("train", audit)
    x_validation, y_validation = read_split("validation", audit)
    assert not (set(x_train) & set(x_validation))
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer=CONFIG["analyzer"], ngram_range=tuple(CONFIG["ngram_range"]),
            min_df=CONFIG["min_df"], max_features=CONFIG["max_features"], sublinear_tf=True,
            lowercase=True, norm="l2", dtype=np.float64)),
        ("classifier", LogisticRegression(C=CONFIG["C"], solver=CONFIG["solver"],
            max_iter=CONFIG["max_iter"], random_state=CONFIG["seed"]))])
    print(f"训练：{len(x_train)} 条；验证：{len(x_validation)} 条。", flush=True)
    start = time.perf_counter()
    model.fit(x_train, y_train)  # 只在训练集拟合词表、IDF 和分类器。
    fit_seconds = time.perf_counter() - start
    train_prediction = model.predict(x_train)
    start = time.perf_counter()
    probabilities = model.predict_proba(x_validation)
    validation_prediction = model.classes_[np.argmax(probabilities, axis=1)]
    validation_seconds = time.perf_counter() - start
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL, compress=3)
    reloaded = joblib.load(MODEL)
    assert np.array_equal(reloaded.predict(x_validation), validation_prediction)
    np.testing.assert_allclose(reloaded.predict_proba(x_validation), probabilities, rtol=0, atol=0)
    metrics = {"model": "Character TF-IDF + LogisticRegression", "config": CONFIG,
               "device": "CPU", "train_rows": len(y_train), "validation_rows": len(y_validation),
               "test_evaluated": False, "vocabulary_fit_split": "train only",
               "feature_count": len(model.named_steps["tfidf"].vocabulary_),
               "fit_seconds": fit_seconds, "validation_prediction_seconds": validation_seconds,
               "solver_iterations": model.named_steps["classifier"].n_iter_.tolist(),
               "train": score(y_train, train_prediction),
               "validation": score(y_validation, validation_prediction),
               "validation_majority_baseline_accuracy": float(np.mean(y_validation == Counter(y_train).most_common(1)[0][0])),
               "data_sha256": {s: sha256(DATA / f"{s}.tsv") for s in ("train", "validation")},
               "training_script_sha256": sha256(Path(__file__)), "model_sha256": sha256(MODEL),
               "model_reload_predictions_identical": True,
               "versions": {"python": platform.python_version(), "numpy": np.__version__,
                            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}}
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["validation_row_index", "label", "predicted_label", "positive_probability", "text"]
    prediction_rows = [{"validation_row_index": i, "label": int(label), "predicted_label": int(prediction),
                        "positive_probability": float(p[1]), "text": text}
                       for i, (label, prediction, p, text) in enumerate(zip(y_validation, validation_prediction, probabilities, x_validation))]
    for filename, rows in [("validation_predictions.tsv", prediction_rows),
                           ("validation_errors.tsv", [r for r in prediction_rows if r["label"] != r["predicted_label"]])]:
        with (OUT / filename).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    val = metrics["validation"]
    cm = val["confusion_matrix"]
    per_class = val["classification_report"]
    lines = ["# TF-IDF＋逻辑回归基准模型", "", "本阶段完成一个固定配置的基准模型，仅在训练集拟合，在验证集评价。测试集尚未读取或评价。", "",
             "使用清洗后的项目自定义划分；后续 TextCNN、BiLSTM 应使用同一划分。", "",
             "## 方法", "", "字符 TF-IDF 提取单字及相邻双字特征，最多 50,000 维，min_df=2，sublinear_tf=True，英文转换小写，L2 归一化。",
             "逻辑回归 C=1.0、solver=liblinear、max_iter=1000、random_state=42，默认 0.5 分类阈值；没有进行参数搜索。",
             "词表、IDF 和分类器全部仅在 7,896 条训练样本上学习。本模型使用 CPU。", "",
             "## 实测结果", "", "| 指标 | 训练集 | 验证集 |", "|---|---:|---:|"]
    for key, name in [("accuracy", "准确率"), ("macro_f1", "宏平均 F1"), ("positive_f1", "正面类别 F1")]:
        lines.append(f"| {name} | {metrics['train'][key]:.4f} | {val[key]:.4f} |")
    lines += ["", f"验证集始终预测训练集多数类别的准确率为 {metrics['validation_majority_baseline_accuracy']:.4f}。",
              f"实际特征数 {metrics['feature_count']:,}；训练耗时 {fit_seconds:.3f} 秒；验证预测耗时 {validation_seconds:.3f} 秒（含 TF-IDF 转换与概率预测）。耗时为本次 CPU 单次测量。", "",
              "| 类别 | 精确率 | 召回率 | F1 | 样本数 |", "|---|---:|---:|---:|---:|"]
    for key, name in [("negative", "负面 0"), ("positive", "正面 1")]:
        r = per_class[key]
        lines.append(f"| {name} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1-score']:.4f} | {int(r['support'])} |")
    lines += ["", "混淆矩阵：行是真实标签，列是预测标签。", "", "| 真实／预测 | 负面 0 | 正面 1 |", "|---|---:|---:|",
              f"| 负面 0 | {cm[0][0]} | {cm[0][1]} |", f"| 正面 1 | {cm[1][0]} | {cm[1][1]} |", "",
              "## 运行方法", "", "在 Anaconda Prompt 的项目根目录执行：", "", "```bat", 'cd /d "%~dp0"',
              'conda activate ".\\.conda-env"', "python train_baseline.py", "```", "",
              "预期：输出训练集、验证集指标，并保存模型和验证预测。重跑会覆盖本阶段模型与报告；计时可能变化。", "",
              "输入一条评论进行预测：", "", "```bat", 'python train_baseline.py --predict "房间干净，服务热情，下次还会入住。"', "```", "",
              "预期：输出标签 0/1、正负面名称和正面预测概率。概率是模型估计，不等于人工确认的可信度。", "",
              "## 输出及后续", "", "模型：models/tfidf_logreg.joblib；精确指标、参数、版本和校验值：reports/baseline/metrics.json；",
              "全部验证预测：validation_predictions.tsv；错分样本：validation_errors.tsv。已检查保存后重新加载的预测完全一致。", "",
              "下一步实现 TextCNN，用同一训练/验证集比较，最终统一评估保留的测试集。当前结果属于传统机器学习基准，不是深度学习实验结果。", "",
              "方法参考：https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html",
              "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html"]
    (OUT / "基准模型报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"fit_seconds": fit_seconds, "feature_count": metrics["feature_count"],
                      "train_accuracy": metrics["train"]["accuracy"], "validation_accuracy": val["accuracy"],
                      "validation_macro_f1": val["macro_f1"], "confusion_matrix": cm, "test_evaluated": False}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", help="使用已保存模型预测一条评论，省略时训练基准模型")
    args = parser.parse_args()
    if args.predict is not None:
        predict(args.predict)
    else:
        train()
