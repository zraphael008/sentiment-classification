"""第一、二项：清洗 ChnSentiCorp 并按类别分层划分；不训练模型。"""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pyarrow as pa

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
SEED = 42
SPLITS = ("train", "validation", "test")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tsv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def allocate_by_label(counts, target):
    """按类别占比分配指定总条数，最大余数法处理整数，平局按标签排序。"""
    total = sum(counts.values())
    if not total:
        return dict.fromkeys(counts, 0)
    result = {label: count * target // total for label, count in counts.items()}
    order = sorted(counts, key=lambda label: (-(counts[label] * target % total), label))
    for label in order[:target - sum(result.values())]:
        result[label] += 1
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    raw_hashes, original_counts = {}, {}
    audit = []
    changed_whitespace = 0
    for split in SPLITS:
        path = RAW / f"chn_senti_corp-{split}.arrow"
        raw_hashes[split] = digest(path)
        with pa.memory_map(str(path), "r") as handle:
            table = pa.ipc.open_stream(handle).read_all()
        if set(table.column_names) != {"label", "text"}:
            raise ValueError(f"Unexpected fields: {table.schema}")
        rows = table.to_pylist()
        original_counts[split] = len(rows)
        for index, row in enumerate(rows):
            if row["label"] not in (0, 1) or not isinstance(row["text"], str):
                raise ValueError(f"Invalid sample: {split}/{index}")
            text = row["text"].strip()
            changed_whitespace += int(text != row["text"])
            record = {"source_split": split, "source_row_index": index,
                      "label": row["label"],
                      "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                      "action": "", "new_split": ""}
            audit.append(record)
            if not text:
                record["action"] = "empty_removed"
            else:
                groups[text].append(record)

    conflicts, clean = [], []
    for text, records in groups.items():
        if len({r["label"] for r in records}) > 1:
            conflicts.append({"text": text, "original_rows": len(records),
                              "negative_rows": sum(r["label"] == 0 for r in records),
                              "positive_rows": sum(r["label"] == 1 for r in records)})
            for record in records:
                record["action"] = "conflict_removed"
        else:
            clean.append({"label": records[0]["label"], "text": text})
            for index, record in enumerate(records):
                record["action"] = "keep" if index == 0 else "duplicate_removed"

    # 先确定全局总条数，再按类别占比用最大余数法分配，保证比例与分层。
    # 四舍五入采用整数运算，避免浮点及银行家舍入的差异。
    label_counts = Counter(r["label"] for r in clean)
    train_counts = allocate_by_label(label_counts, (8 * len(clean) + 5) // 10)
    remaining_counts = {label: label_counts[label] - train_counts[label] for label in (0, 1)}
    validation_counts = allocate_by_label(remaining_counts, (len(clean) + 5) // 10)
    rng = random.Random(SEED)
    outputs = {split: [] for split in SPLITS}
    for label in (0, 1):
        samples = sorted((r for r in clean if r["label"] == label), key=lambda r: r["text"])
        rng.shuffle(samples)
        n_train = train_counts[label]
        n_validation = validation_counts[label]
        outputs["train"].extend(samples[:n_train])
        outputs["validation"].extend(samples[n_train:n_train + n_validation])
        outputs["test"].extend(samples[n_train + n_validation:])

    text_destination = {}
    for split in SPLITS:
        rng.shuffle(outputs[split])
        for row in outputs[split]:
            text_destination[row["text"]] = split
    for text, records in groups.items():
        if text in text_destination:
            for record in records:
                record["new_split"] = text_destination[text]

    text_sets = {s: {r["text"] for r in outputs[s]} for s in SPLITS}
    overlaps = {f"{a}/{b}": len(text_sets[a] & text_sets[b]) for a, b in combinations(SPLITS, 2)}
    assert not any(overlaps.values()), "Cross-split duplicate text"
    assert sum(map(len, outputs.values())) == len(groups) - len(conflicts)
    assert len(text_destination) == len(clean)
    counts = Counter(r["action"] for r in audit)
    assert sum(counts.values()) == sum(original_counts.values())
    assert counts["keep"] == len(clean)
    split_info = {}
    for split in SPLITS:
        rows = outputs[split]
        assert len(rows) == len(text_sets[split])
        assert all(r["text"] and r["text"] == r["text"].strip() for r in rows)
        target = OUT / f"{split}.tsv"
        write_tsv(target, ["label", "text"], rows)
        split_info[split] = {"rows": len(rows), "labels": dict(sorted(Counter(r["label"] for r in rows).items())),
                             "positive_fraction": sum(r["label"] for r in rows) / len(rows),
                             "fraction_of_clean_data": len(rows) / len(clean), "sha256": digest(target)}
    write_tsv(REPORTS / "cleaning_row_audit.tsv", list(audit[0]), audit)
    write_tsv(REPORTS / "excluded_conflicts.tsv",
              ["text", "original_rows", "negative_rows", "positive_rows"], conflicts)
    assert all(digest(RAW / f"chn_senti_corp-{s}.arrow") == raw_hashes[s] for s in SPLITS)
    report = {"source": json.loads((RAW / "source.json").read_text(encoding="utf-8-sig")),
              "original_split_counts": original_counts, "raw_sha256": raw_hashes,
              "policy": {"normalization": "str.strip() only; preserve inner whitespace, punctuation and character forms",
                         "conflicts": "remove every row of texts with both labels after stripping",
                         "duplicates": "one row per remaining text across all original splits",
                         "split": "custom split of merged cleaned corpus; stratified separately by label",
                         "ratios": [0.8, 0.1, 0.1], "seed": SEED,
                         "rounding": "global train/validation counts round half up; largest remainder per label, ties by ascending label; remainder to test",
                         "order": "Unicode sort before random.Random(42).shuffle; then shuffle each output split"},
              "original_rows": len(audit), "whitespace_changed_rows": changed_whitespace,
              "conflicting_unique_texts": len(conflicts), "actions": dict(counts),
              "clean_rows": len(clean), "splits": split_info,
              "cross_split_text_overlap": overlaps, "raw_files_unchanged": True}
    (REPORTS / "cleaning_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 数据清洗与划分报告", "", "这是合并原三份数据后得到的项目自定义划分，不能直接与原划分的论文成绩比较。", "",
             "仅去掉文本首尾空白，保留内部空白、标点、繁简体、否定词。先删除冲突文本的全部记录，再对剩余文本去重。", "",
             f"原始 {len(audit):,} 行；首尾空白变化 {changed_whitespace:,} 行；空文本删除 {counts['empty_removed']:,} 行；",
             f"冲突文本 {len(conflicts):,} 种，删除 {counts['conflict_removed']:,} 行；一致标签的重复记录删除 {counts['duplicate_removed']:,} 行；",
             f"最终保留 {len(clean):,} 条唯一文本。各删除类别互不重叠。", "",
             "按标签分层，固定随机种子 42。先按 80%/10% 确定训练/验证总条数（四舍五入），余数归测试；再用最大余数法按类别占比分配条数，余数相同优先标签 0。", "",
             "| 划分 | 条数 | 负面 0 | 正面 1 | 占清洗后数据 |", "|---|---:|---:|---:|---:|"]
    for split, info in split_info.items():
        lines.append(f"| {split} | {info['rows']} | {info['labels'].get(0, 0)} | {info['labels'].get(1, 0)} | {info['fraction_of_clean_data']:.2%} |")
    lines += ["", "验收：各集合内部无重复、集合之间文本交集为 0、无空文本、标签仅 0/1、原始 Arrow 校验值不变。",
              "", "后续模型统一使用 data/processed/ 下的三个 TSV；仅在训练集拟合词表、TF-IDF 等，验证集用于选择参数，测试集留作最终评价。",
              "", "本次只检查首尾空白处理后的完全相同文本，未做近似文本去重或人工标签复核。",
              "", "复现：在项目环境运行 python prepare_data.py。行级去向见 cleaning_row_audit.tsv；冲突原文见 excluded_conflicts.tsv；精确统计、规则及校验值见 cleaning_report.json。"]
    (REPORTS / "数据清洗与划分报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("original_rows", "whitespace_changed_rows", "conflicting_unique_texts", "actions", "clean_rows", "splits", "cross_split_text_overlap")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
