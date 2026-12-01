"""仅核查已下载的数据并导出 TSV，不训练模型，不更改原始划分。"""
import csv
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import pyarrow as pa

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "readable"
OUT.mkdir(parents=True, exist_ok=True)
report = {"source": json.loads((RAW / "source.json").read_text(encoding="utf-8-sig")),
          "label_mapping": {"0": "negative", "1": "positive"}, "splits": {}}
texts_by_split = {}
labels_by_text = {}
for split in ("train", "validation", "test"):
    path = RAW / f"chn_senti_corp-{split}.arrow"
    with pa.memory_map(str(path), "r") as source:
        table = pa.ipc.open_stream(source).read_all()
    assert set(table.column_names) == {"text", "label"}, table.schema
    rows = table.to_pylist()
    labels = Counter(row["label"] for row in rows)
    assert set(labels) <= {0, 1}, labels
    empty = sum(not isinstance(r["text"], str) or not r["text"].strip() for r in rows)
    assert empty == 0, f"{split}: empty text"
    texts = [r["text"] for r in rows]
    texts_by_split[split] = set(texts)
    for row in rows:
        labels_by_text.setdefault(row["text"], set()).add(row["label"])
    with (OUT / f"{split}.tsv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "text"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    info = {"rows": len(rows), "schema": str(table.schema),
            "labels": dict(sorted(labels.items())), "empty_texts": empty,
            "duplicate_text_rows": len(texts) - len(set(texts)),
            "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "example": rows[0]}
    report["splits"][split] = info
    print(split, json.dumps(info, ensure_ascii=False))
report["cross_split_exact_text_overlap"] = {
    f"{a}/{b}": len(texts_by_split[a] & texts_by_split[b])
    for a, b in combinations(texts_by_split, 2)
}
report["conflicting_label_texts"] = sum(len(labels) > 1 for labels in labels_by_text.values())
target = ROOT / "reports" / "dataset_audit.json"
target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print("overlap:", report["cross_split_exact_text_overlap"])
print("conflicting_label_texts:", report["conflicting_label_texts"])
print("Report:", target)
