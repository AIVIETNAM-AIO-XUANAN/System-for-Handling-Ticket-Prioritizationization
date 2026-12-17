"""Model 2: phân loại mức độ khẩn cấp (BAAI/bge-small-en-v1.5 + Logistic Regression)."""
import json
import os
import pickle

import numpy as np
from fastembed import TextEmbedding

from .. import config
from .base import Classifier, Prediction

URGENCY_MODEL_DIR = config.ROOT_DIR / "models" / "urgency"
MODEL_FILENAME = "BGE_LogisticRegression_UrgencyType.pkl"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


class UrgencyClassifier(Classifier):
    is_integrated = True

    def __init__(self, model_dir=URGENCY_MODEL_DIR):
        path = model_dir / MODEL_FILENAME
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy model: {path}")
        with path.open("rb") as model_file:
            self.model = pickle.load(model_file)

        cfg_path = model_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        self.embedder = TextEmbedding(
            cfg.get("embedding_model", DEFAULT_EMBEDDING_MODEL),
            threads=os.cpu_count(),
        )

    def predict(self, content):
        text = content if isinstance(content, str) else ""
        if not text.strip():
            return Prediction(None, 0.0)
        vec = np.asarray(next(self.embedder.embed([text])), dtype=np.float32).reshape(1, -1)
        probabilities = self.model.predict_proba(vec)[0]
        best = int(probabilities.argmax())
        return Prediction(str(self.model.classes_[best]), float(probabilities[best]))
