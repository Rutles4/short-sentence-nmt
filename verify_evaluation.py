"""Reproduce the published LSTM baseline and independently audit its grouped scores."""

from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from sacrebleu import corpus_chrf


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed"
SAVED = ROOT / "artifacts/evaluation"
CHECKPOINT = ROOT / "artifacts/lstm-baseline/best.pt"


def check(condition, message):
    if not condition:
        raise SystemExit(f"FAIL: {message}")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def audit(out):
    test = read_rows(DATA / "test.jsonl")
    predictions = read_rows(out / "predictions.jsonl")
    summary = json.loads((out / "summary.json").read_text(encoding="utf8"))
    keys = {row["source"].casefold() for row in test}
    check(len(test) == len(keys) == len(predictions) == 3019, "test coverage")
    check(sum(len(r["references"]) for r in test) == 3183, "reference count")
    for split in ("train", "valid"):
        other = read_rows(DATA / f"{split}.jsonl")
        check(keys.isdisjoint(r["source"].casefold() for r in other), f"{split}/test overlap")

    groups = {"1-5": [], "6-7": [], "8+": []}
    for i, (gold, pred) in enumerate(zip(test, predictions, strict=True), 1):
        check(gold["source"] == pred["source"], f"source at row {i}")
        check(gold["references"] == pred["references"], f"references at row {i}")
        words = len(gold["source"].split())
        bucket = "8+" if words >= 8 else "6-7" if words >= 6 else "1-5"
        check(pred["bin"] == bucket, f"length group at row {i}")
        groups[bucket].append(pred)

    print("PASS: 3019 distinct test sources, 3183 references, no train/valid overlap")
    for label, rows in {"all": predictions, **groups}.items():
        hypotheses = [row["translations"]["lstm"] for row in rows]
        # Repeat an existing reference for missing slots. Duplicating a candidate
        # cannot change the best match, and avoids relying on zip_longest/None.
        refs = [r["references"] for r in rows]
        streams = [[rr[j % len(rr)]["text"] for rr in refs] for j in range(max(map(len, refs)))]
        value = corpus_chrf(hypotheses, streams).score
        reported = summary["scores"][label]
        check(reported["count"] == len(rows), f"{label} count")
        check(isclose(value, reported["chrf"]["lstm"], abs_tol=1e-9), f"{label} chrF")
        if label == "all":
            check(round(value, 2) == 10.47, "original README baseline")
        print(f"PASS: {label:4} n={len(rows):4} chrF={value:.6f}")

    selected = []
    for rows in groups.values():
        selected.extend(sorted(rows, key=lambda r: sha256(r["source"].encode()).hexdigest())[:5])
    check(read_rows(out / "samples.jsonl") == selected, "fixed samples")
    for name in ("predictions.jsonl", "samples.jsonl", "summary.json", "scores.md", "comparison.svg"):
        check((out / name).read_text(encoding="utf8") == (SAVED / name).read_text(encoding="utf8"),
              f"{name} differs from saved baseline")
    print("PASS: all 3019 predictions, 15 fixed samples and five saved baseline files match")


if __name__ == "__main__":
    check((DATA / "test.jsonl").exists(), "prepare data with python -m nmt.data first")
    with TemporaryDirectory() as tmp:
        subprocess.run(
            [sys.executable, "-m", "nmt.evaluate", "--checkpoint", str(CHECKPOINT),
             "--device", "cpu", "--output", tmp],
            cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
            env=dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2"),
        )
        audit(Path(tmp))
