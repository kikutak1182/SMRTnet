import gzip
import json
from pathlib import Path

import pytest

from retrieval.figure_inputs import FigureInputs, fields


def test_archive_replays_selected_inputs_after_source_moves(tmp_path):
    source = tmp_path / "original"
    source.mkdir()
    (source / "summary.json").write_text('{"status":"passed","metric":0.5,"job_id":"123"}')
    (source / "timing.csv").write_text("seconds,host\n1.25,internal-host\n")
    (source / "index.bin").write_bytes(b"example")

    inputs = FigureInputs({"reports": source}, record=True)
    summary = Path("reports/summary.json")
    timings = Path("reports/timing.csv")
    index = Path("reports/index.bin")
    select = lambda row: fields(row, "status", "metric")
    assert inputs.verified(summary, select)["job_id"] == "123"
    inputs.table(timings, "seconds")
    inputs.size(index)
    archive = tmp_path / "figure-inputs.json.gz"
    assert len(inputs.export(archive)) == 64
    with pytest.raises(FileExistsError):
        inputs.export(archive)

    source.rename(tmp_path / "moved")
    replay = FigureInputs({}, archive=archive)
    assert replay.verified(summary, select) == {"status": "passed", "metric": 0.5}
    assert replay.table(timings, "seconds") == [{"seconds": "1.25"}]
    assert replay.size(index) == 7
    assert not replay.available(Path("reports/missing.json"))
    with pytest.raises(ValueError, match="Missing figure input"):
        replay.verified(Path("reports/missing.json"))


def test_archive_rejects_changed_data(tmp_path):
    source = tmp_path / "summary.json"
    source.write_text('{"status":"passed"}')
    inputs = FigureInputs({"reports": tmp_path}, record=True)
    inputs.verified("reports/summary.json")
    archive = tmp_path / "figure-inputs.json.gz"
    inputs.export(archive)
    bundle = json.loads(gzip.decompress(archive.read_bytes()))
    bundle["inputs"]["reports/summary.json"]["value"]["status"] = "changed"
    archive.write_bytes(gzip.compress(json.dumps(bundle).encode("utf-8")))

    with pytest.raises(ValueError, match="checksum differs"):
        FigureInputs({}, archive=archive)
