import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from retrieval.local_duration import selected_row, select_e
from retrieval.local_experiment import train_one
from retrieval.local_graph import build_graph


def test_prefix_selection_excludes_zero_and_uses_earliest_tie():
    history = [dict(epoch=0, **{"recall@100": 1.0}),
               dict(epoch=1, **{"recall@100": .3}),
               dict(epoch=2, **{"recall@100": .3}),
               dict(epoch=3, **{"recall@100": .5})]
    assert selected_row(history, 2)["epoch"] == 1
    assert selected_row(history, 3)["epoch"] == 3


def test_e_selection_uses_only_requested_fold_validation(tmp_path):
    for fold in (1, 2):
        for condition in ("E01", "E03"):
            for seed in (42, 43, 44):
                path = tmp_path / f"fold{fold}/{condition}_seed{seed}/completed.json"
                path.parent.mkdir(parents=True)
                recall = .8 if (fold == 1) == (condition == "E01") else .2
                path.write_text(json.dumps({"best": {"recall@100": recall}}))
    assert select_e(tmp_path, 1) == "E01"
    assert select_e(tmp_path, 2) == "E03"


def test_milestone_saves_do_not_change_training_trajectory(tmp_path):
    rng = np.random.default_rng(19)
    cache = dict(rna=rng.normal(size=(2, 256)).astype(np.float32),
                 compound=rng.normal(size=(3, 256)).astype(np.float32),
                 compound_ids=np.arange(3))
    train = pd.DataFrame(dict(CompoundID=[0, 0, 1, 1], RNAID=[0, 1, 0, 1], Label=["1", "0", "0", "1"]))
    validation = pd.DataFrame(dict(CompoundID=[2, 2], RNAID=[0, 1], Label=["1", "0"]))
    splits = SimpleNamespace(train=train, validation=validation)
    graphs = [build_graph("A"*31, "."*31, 0), build_graph("G"*31, "("*5+"."*21+")"*5, 1)]
    graph_path = tmp_path / "graph-identity.txt"
    graph_path.write_text("tiny test graph identity")
    for name, milestones in (("plain", []), ("milestones", [1, 2])):
        args = SimpleNamespace(output_dir=tmp_path / name, fold=1, epochs=2,
                               device="cpu", graph_cache=graph_path, milestones=milestones)
        train_one(args, "E03", 42, cache, {"fold": 1}, splits, graphs)
    plain = tmp_path / "plain/E03_seed42"
    saved = tmp_path / "milestones/E03_seed42"
    assert json.loads((plain / "history.json").read_text()) == json.loads((saved / "history.json").read_text())
    a = torch.load(plain / "best.pt", weights_only=False)
    b = torch.load(saved / "best_through2.pt", weights_only=False)
    assert a["selected"] == b["selected"]
    for key, value in a["state_dict"].items():
        assert torch.equal(value, b["state_dict"][key])
    first = torch.load(saved / "best_through1.pt", weights_only=False)
    assert first["selected"]["epoch"] == 1
