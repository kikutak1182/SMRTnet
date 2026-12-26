"""Build CV1 RiboPrint search vectors for the existing unlabelled RNAcentral corpus."""
import csv
from itertools import islice
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from retrieval import dual_inductive as enc
from retrieval.local_inference import LocalRetrievalModel
from retrieval.retrieval_validation_audit import LOCAL, ROOT, catalogue, read_json, sha, write_json

SOURCE = ROOT / "retrieval/runs/real_rna_scale_20261117"
OUTPUT = ROOT / "runs/riboprint_prefilter/rna_1m.npy"
REPORT = ROOT / "results/riboprint_prefilter/scale_data/checks.json"
N, CHUNK, BATCH = 1_000_000, 50_000, 2_000


def archived_hash(mapping, path):
    # Historical manifests use absolute paths, including the original user directory.
    suffix = "/" + str(path.relative_to(ROOT))
    digest, = [v for k, v in mapping.items() if k.endswith(suffix)]
    return digest


@torch.inference_mode()
def main():
    started = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    hashes = {}

    def verify(path, expected):
        digest = sha(path)
        if digest != expected:
            raise ValueError(f"Changed input {path}")
        hashes[str(path.relative_to(ROOT))] = digest

    inventory = read_json(SOURCE / "data/inventory.json")
    windows = SOURCE / "data/windows.tsv"
    verify(windows, archived_hash(inventory["files"], windows))
    protocol = SOURCE / "protocol.json"
    original = read_json(protocol)
    for path in [ROOT / "retrieval/rna_scale_model.py", ROOT / "retrieval/rna_scale_data.py"]:
        verify(path, archived_hash(original["code"], path))
    protocol_hash = sha(protocol)
    cv = read_json(enc.OUTPUT / "fold1.json")
    for name, digest in cv["sources"].items():
        verify(ROOT / name, digest)
    model_file = enc.OUTPUT / "fold1.pt"
    verify(model_file, cv["checkpoint_sha256"])
    vectors = model_file.with_suffix(".npz")
    verify(vectors, cv["embeddings_sha256"])
    params = torch.load(model_file, weights_only=True, map_location="cpu")
    if params["fold"] != 1 or params["recipes"] != cv["selected"]:
        raise ValueError("Unexpected model selection")
    index = params["recipes"].index("masked")
    members = params["members"][2 * index:2 * index + 2]
    if [m["seed"] for m in members] != [42, 43]:
        raise ValueError("Unexpected ensemble")
    heads = enc.Ensemble(members)

    def encode(pairs, raw):
        features = enc.views(enc.rna_inputs(pairs), torch.from_numpy(raw))
        # The stored block came from an ensemble with two recipes (four heads).
        return heads.encode_rna(features).numpy() / np.float32(np.sqrt(2.0))

    with np.load(enc.DEFAULT / "public1.npz") as z, np.load(vectors) as ref:
        replay = encode(catalogue()["rnas"], z["rna"])
        block = ref["rna"][:, 256 * index:256 * index + 256]
        np.testing.assert_allclose(replay, block, atol=2e-6, rtol=0)
        replay_error = float(np.max(np.abs(replay - block)))
    base = LOCAL / "fold1/C_seed42/best.pt"
    verify(base, read_json(ROOT / "runs/dual_search_20261218/fold1/export.json")["base_checkpoint"])
    manifest = read_json(ROOT / "retrieval/runs/local_features/fold1/manifest.json")
    verify(ROOT / "results/SMRTnet_model/SMRTnet_cv1.pth", manifest["backbone_sha256"])
    backend = LocalRetrievalModel(base, device="cpu").backend
    print("Public replay max absolute error", replay_error)
    scratch = OUTPUT.parent / "scale_data"
    scratch.mkdir(parents=True, exist_ok=True)
    tmp = scratch / f"rna_{os.getpid()}.tmp"
    result = np.lib.format.open_memmap(tmp, mode="w+", dtype="float32", shape=(N, 256))
    norm_error = 0.0
    checks = []
    with windows.open(newline="") as stream:
        records = csv.DictReader(stream, delimiter="\t")
        for chunk, start in enumerate(range(0, N, CHUNK), 1):
            path = SOURCE / f"chunks/raw{chunk:02d}.npy"
            meta = read_json(SOURCE / f"chunks/chunk{chunk:02d}.json")
            verify(path, archived_hash(meta["files"], path))
            if (meta["protocol_sha256"] != protocol_hash or meta["status"] != "passed"
                    or (meta["start"], meta["stop"]) != (start, start + CHUNK)):
                raise ValueError(f"Inconsistent chunk {chunk}")
            raw = np.load(path)
            if raw.shape != (CHUNK, 256) or raw.dtype != np.float32 or not np.isfinite(raw).all():
                raise ValueError(f"Bad raw features {chunk}")
            for offset in range(0, CHUNK, BATCH):
                rows = list(islice(records, BATCH))
                i = start + offset
                if len(rows) != BATCH or any(r["window_id"] != f"rna_{i+j:07d}"
                                              for j, r in enumerate(rows)):
                    raise ValueError("Catalogue order mismatch")
                pairs = [(r["sequence"], r["structure"]) for r in rows]
                if not offset:
                    fresh = backend._encode_rna_one(*pairs[0]).numpy()[0]
                    np.testing.assert_allclose(fresh, raw[0], atol=3e-4, rtol=3e-4)
                    checks.append(dict(row=i, max_abs_error=float(np.abs(fresh - raw[0]).max())))
                out = encode(pairs, raw[offset:offset + BATCH])
                norms = np.linalg.norm(out, axis=1)
                np.testing.assert_allclose(norms, 1 / np.sqrt(2), atol=2e-6, rtol=0)
                norm_error = max(norm_error, float(np.max(np.abs(norms - 1 / np.sqrt(2)))))
                result[i:i + BATCH] = out
            print("Rows", start + CHUNK, "elapsed", round(perf_counter() - started, 1))
        if next(records, None) is not None:
            raise ValueError("Unexpected extra rows")
    result.flush()
    del result
    digest = sha(tmp)
    tmp.replace(OUTPUT)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    write_json(REPORT, dict(
        output=str(OUTPUT.relative_to(ROOT)), sha256=digest, shape=[N, 256], dtype="float32",
        fold=1, recipe="masked", seeds=[42, 43], public_rna_count=len(replay),
        public_max_abs_error=replay_error, max_norm_error=norm_error,
        raw_cv1_cpu_replay=checks, source_protocol_sha256=protocol_hash,
        input_sha256=hashes, script_sha256=sha(Path(__file__)), job=os.getenv("JOB_ID"),
        elapsed_s=perf_counter() - started, torch=str(torch.__version__), numpy=np.__version__))
    print("Verified", OUTPUT, digest)


if __name__ == "__main__":
    main()
