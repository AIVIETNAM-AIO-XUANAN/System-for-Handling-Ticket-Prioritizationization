"""Train lại model urgency (BAAI/bge-small-en-v1.5 + Logistic Regression).

Chạy từ thư mục gốc:
    python training/train_urgency.py [--output models/urgency] [--cache path/to/cache.npz]
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastembed import TextEmbedding
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ticket_system import config  # noqa: E402

DATA_DIR = config.ROOT_DIR / "data" / "polaris_processed"
URGENCY_MODEL_DIR = config.ROOT_DIR / "models" / "urgency"
MODEL_FILENAME = "BGE_LogisticRegression_UrgencyType.pkl"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LABELS = config.URGENCY_LEVELS
SPLITS = ["train", "validation", "test"]


def load_data(path, label_column="priority"):
    data = pd.read_csv(path, encoding="utf-8-sig")
    data = data.rename(columns={label_column: "label"})
    data["label"] = data["label"].str.strip().str.lower()
    data["created_at"] = pd.to_datetime(data["created_at"], utc=True)
    data["key"] = (
        data["content"].fillna("").str.normalize("NFKC").str.casefold()
        .str.replace(r"[^\w]+", " ", regex=True).str.strip()
    )
    return data.sort_values("created_at")


def load_splits(data_dir):
    """Giữ bản ghi sớm và loại nội dung hoặc sự cố trùng giữa các tập."""
    parts = {}
    seen_keys, seen_events = set(), set()
    for split in SPLITS:
        rows = load_data(data_dir / f"{split}.csv")
        valid = rows["key"].ne("") & rows["label"].isin(LABELS)
        consistent = rows.groupby("key")["label"].transform("nunique").eq(1)
        fresh = ~rows["key"].isin(seen_keys) & ~rows["event_id"].isin(seen_events)
        parts[split] = rows.loc[valid & consistent & fresh].drop_duplicates("key")
        seen_keys.update(rows["key"])
        seen_events.update(rows["event_id"].dropna())
        if set(parts[split]["label"]) != set(LABELS):
            raise ValueError(f"Tập {split} phải có đủ bốn nhãn sau khi lọc.")
    return parts


def embed_texts(embedder, texts, desc=""):
    """Chuyển danh sách văn bản sang vector embedding, sắp xếp theo độ dài để giảm padding."""
    texts = [t if isinstance(t, str) else "" for t in texts]
    n = len(texts)
    if n == 0:
        return np.empty((0, 384), dtype=np.float32)

    t0 = time.perf_counter()
    order = sorted(range(n), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]
    chunks = []
    step = 2000
    for start in range(0, n, step):
        part = sorted_texts[start:start + step]
        chunks.append(np.array(list(embedder.embed(part, batch_size=32)), dtype=np.float32))
        if n > step:
            print(f"  [{desc}] {min(start + step, n)}/{n} ({time.perf_counter() - t0:.1f}s)", flush=True)
    sorted_vecs = np.vstack(chunks)
    vecs = np.empty_like(sorted_vecs)
    vecs[order] = sorted_vecs
    dt = time.perf_counter() - t0
    print(f"Embedded {desc}: {vecs.shape} trong {dt:.1f}s", flush=True)
    return vecs


def load_or_compute_embeddings(parts, embedding_model, cache_path=None):
    if cache_path and cache_path.is_file():
        data = np.load(cache_path)
        if all(split in data.files for split in SPLITS) and all(
            len(data[split]) == len(parts[split]) for split in SPLITS
        ):
            print(f"Dùng cache embedding từ {cache_path}")
            return {split: data[split] for split in SPLITS}

    embedder = TextEmbedding(model_name=embedding_model, threads=os.cpu_count())
    embs = {
        split: embed_texts(embedder, parts[split]["content"].fillna(""), split)
        for split in SPLITS
    }
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **embs)
        print(f"Đã lưu cache embedding tại {cache_path}")
    return embs


def build_classifier(c_value=5.0):
    return LogisticRegression(C=c_value, max_iter=1000, class_weight="balanced")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=URGENCY_MODEL_DIR)
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--C", type=float, default=5.0)
    parser.add_argument("--cache", type=Path, default=None,
                        help="File .npz lưu cache embedding để tránh tính lại.")
    args = parser.parse_args()

    parts = load_splits(args.data_dir)
    embs = load_or_compute_embeddings(parts, args.embedding_model, args.cache)

    model = build_classifier(args.C).fit(embs["train"], parts["train"]["label"])

    for split in ("validation", "test"):
        rows = parts[split]
        predicted = model.predict(embs[split])
        score = f1_score(rows["label"], predicted, labels=LABELS, average="macro")
        print(f"{split} | {len(rows)} ticket | Macro-F1 {score:.4f}")
        print(classification_report(rows["label"], predicted, labels=LABELS, zero_division=0))

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / MODEL_FILENAME).open("wb") as model_file:
        pickle.dump(model, model_file, protocol=4)
    (args.output / "config.json").write_text(json.dumps(
        {
            "embedding_model": args.embedding_model,
            "threshold": config.URGENCY_THRESHOLD,
            "classes": [str(label) for label in model.classes_],
        },
        indent=2,
    ), encoding="utf-8")
    print(f"Đã lưu model tại {args.output / MODEL_FILENAME}")


if __name__ == "__main__":
    main()
