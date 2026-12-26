"""Exercise the public search API and CLI without downloads or model weights."""

import csv
import hashlib
import json

import numpy as np
import pytest

from retrieval import search


@pytest.fixture
def assets(tmp_path):
    fold = tmp_path / "fold1"
    fold.mkdir()
    for model in ("riboprint", "ribograph", "riboanchor"):
        np.savez(fold / f"{model}.npz", test=[1, 3],
                 compound=[[3, 1], [1, 0], [0, 0], [0, 1]], rna=[[0, 2], [1, 1], [1, 0]])
    np.savez(fold / "smrtnet.npz", test=[1, 3], scores=[[0.5, 0.5, 0.1], [0.2, 0.5, 0.9]])
    manifest = {f"fold1/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest() for p in fold.iterdir()}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


@pytest.mark.parametrize("model", ["riboprint", "ribograph", "riboanchor"])
def test_batch_ranking_and_candidate_pool(assets, model):
    scores, ids = search.rank(assets, model, 1, "compound", [3, 1], 2)
    np.testing.assert_array_equal(ids, [[0, 1], [1, 2]])
    np.testing.assert_array_equal(scores, [[2, 1], [1, 1]])
    # Compound 0 outranks both test compounds but is outside the default pool.
    _, ids = search.rank(assets, model, 1, "rna", [1, 0], 1)
    np.testing.assert_array_equal(ids, [[1], [3]])
    _, ids = search.rank(assets, model, 1, "rna", [1], 3, all_compounds=True)
    np.testing.assert_array_equal(ids, [[0, 1, 3]])


def test_smrtnet_maps_test_rows_to_catalogue_ids(assets):
    scores, ids = search.rank(assets, "smrtnet", 1, "compound", [3, 1], 1)
    np.testing.assert_array_equal(ids, [[2], [0]])
    np.testing.assert_allclose(scores, [[0.9], [0.5]])
    _, ids = search.rank(assets, "smrtnet", 1, "rna", [2, 1], 2)
    np.testing.assert_array_equal(ids, [[3, 1], [1, 3]])
    with pytest.raises(ValueError):
        search.rank(assets, "smrtnet", 1, "compound", [0], 1)
    with pytest.raises(ValueError):
        search.rank(assets, "smrtnet", 1, "rna", [0], 1, all_compounds=True)


@pytest.mark.parametrize("ids,k", [([], 1), ([-1], 1), ([0.5], 1), ([3], 1), ([0], 0), ([0], 3)])
def test_invalid_query_or_cutoff(assets, ids, k):
    with pytest.raises(ValueError):
        search.rank(assets, "riboprint", 1, "rna", ids, k)


def test_corrupt_file(assets):
    (assets / "fold1/riboprint.npz").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Checksum"):
        search.rank(assets, "riboprint", 1, "compound", [1], 1)


def test_cli_csv(assets, monkeypatch, capsys):
    monkeypatch.setattr(search, "ROOT", assets)
    catalog = assets / "data/benchmarks/search_validation/compound_catalog.tsv"
    catalog.parent.mkdir(parents=True)
    catalog.write_text("compound_id\tsmiles\n" + "".join(
        f"compound_{i:06d}\t{s}\n" for i, s in enumerate(["C", "CO", "CN", "CC"])))
    search.main(["--assets", str(assets), "--rna", "rna_000000", "1", "-k", "1"])
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert rows[0] == dict(model="riboprint", fold="1", query="rna_000000", pool="test",
                           rank="1", candidate_id="compound_000003", score="2.0", smiles="CC")
    assert [(r["query"], r["smiles"]) for r in rows] == [("rna_000000", "CC"), ("rna_000001", "CO")]


def test_browser_scores_preserve_catalogue_order(assets, monkeypatch):
    import base64
    from retrieval import search_page

    data = dict(compounds=["C", "CO", "CN", "CC"], rnas=[("A", ".")] * 3,
                splits={1: {"test": [1, 3]}}, positive={1: {2}}, label0={})
    monkeypatch.setattr(search_page, "catalogue", lambda: data)
    html = search_page.render(assets)
    payload = json.loads(html.split('id="data">')[1].split("</script>")[0])
    scores = payload["folds"][0]["scores"]
    assert set(scores) == set(search.MODELS)
    for model, encoded in scores.items():
        matrix = np.frombuffer(base64.b64decode(encoded), dtype="<f4").reshape(2, 3)
        with np.load(assets / f"fold1/{model}.npz") as stored:
            expected = (stored["scores"] if model == "smrtnet"
                        else stored["compound"][[1, 3]] @ stored["rna"].T)
            np.testing.assert_allclose(matrix, expected, rtol=1e-6)


def test_package_limits_files_and_checks_integrity(tmp_path):
    from retrieval.pack_box import FILES, search_files

    manifest = {}
    for fold in range(1, 6):
        (tmp_path / f"fold{fold}").mkdir()
        for name in FILES:
            rel = f"fold{fold}/{name}"
            (tmp_path / rel).write_bytes(b"data")
            manifest[rel] = hashlib.sha256(b"data").hexdigest()
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    (tmp_path / "fold1/run.log").write_bytes(b"not for distribution")
    files = list(search_files(tmp_path))
    assert len(files) == 31 and all(not name.endswith(".log") for name, _, _ in files)
    (tmp_path / "fold5/chem.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Checksum"):
        list(search_files(tmp_path))
    path.write_text(json.dumps({**manifest, "fold1/run.log": "extra"}))
    with pytest.raises(ValueError, match="exactly"):
        list(search_files(tmp_path))
