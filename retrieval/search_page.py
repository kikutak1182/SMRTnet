"""Build a self-contained browser view of all public test rankings."""

import base64
import json
from pathlib import Path

import numpy as np

from retrieval.retrieval_validation_audit import catalogue
from retrieval.search import MODELS, rank


def render(assets):
    data = catalogue()
    folds = []
    for fold, split in data["splits"].items():
        test = split["test"]
        scores = {}
        for model in MODELS:
            top, ids = rank(assets, model, fold, "compound", test, len(data["rnas"]))
            # Store scores once per pair, in test-compound × catalogue-RNA order.
            matrix = np.empty_like(top, dtype="<f4")
            np.put_along_axis(matrix, ids, top, axis=1)
            scores[model] = base64.b64encode(matrix).decode("ascii")
        folds.append(dict(test=test, scores=scores))
    payload = dict(folds=folds, compounds=data["compounds"], rnas=data["rnas"])
    for key in ("positive", "label0"):
        payload[key] = {c: sorted(values) for c, values in data[key].items()}
    text = json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_name("search_template.html").read_text(encoding="utf-8")
    return template.replace("__CATALOGUE__", text)
