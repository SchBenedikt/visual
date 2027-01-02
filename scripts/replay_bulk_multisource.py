"""Replay a completed native bulk archive without loading any model weights."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import evaluate_bulk_hybrid as hybrid
from scripts import evaluate_bulk_multisource as primary
from scripts.train_region_probe import digest


def load(path):
    return json.loads(path.read_text())


def verify_rows(rows, groups):
    if len(rows) != len(groups):
        raise ValueError("Incomplete archived split")
    for row, group in zip(rows, groups, strict=True):
        if row["image_id"] != group["image_id"] or row["source_sha256"] != group["sha256"]:
            raise ValueError("Archive does not match frozen image groups")
    return rows


def compare(actual, expected, label):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"Replay keys differ: {label}")
        for k, v in expected.items():
            compare(actual[k], v, f"{label}.{k}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Replay sequence differs: {label}")
        for i, v in enumerate(expected):
            compare(actual[i], v, f"{label}[{i}]")
    elif isinstance(expected, float):
        if not isinstance(actual, (float, int)) or not np.isclose(
            actual, expected, rtol=1e-8, atol=1e-10
        ):
            raise ValueError(f"Replay number differs: {label}: {actual!r} != {expected!r}")
    elif actual != expected:
        raise ValueError(f"Replay value differs: {label}: {actual!r} != {expected!r}")


def replay(captures, native, full=None):
    selection = captures / "selection.json"
    ann = captures / "annotations.json"
    protocol_file = native / "frozen-protocol.json"
    protocol = load(protocol_file)
    sel = load(selection)["splits"]
    if (
        digest(selection) != protocol["selection_sha256"]
        or digest(ann) != protocol["annotations_sha256"]
    ):
        raise ValueError("Frozen dataset files differ")
    if digest(primary.__file__) != protocol["software_sha256"]:
        raise ValueError("Replay primary software hash mismatch")
    report = load(native / "report.json")
    choice_file = native / "frozen-choice.json"
    frozen_choice = load(choice_file)
    if (
        digest(protocol_file) != frozen_choice["protocol_sha256"]
        or digest(protocol_file) != report["protocol_sha256"]
        or digest(choice_file) != report["choice_sha256"]
        or digest(native / "head.json") != frozen_choice["head_sha256"]
    ):
        raise ValueError("Frozen protocol/head/choice hashes differ")
    train = verify_rows(load(native / "train-rows.json"), sel["train"])
    head, types = primary.fit_head(train, ann)
    compare(types, report["training_target_types"], "training_target_types")
    compare({k: v.tolist() for k, v in head.items()}, load(native / "head.json"), "head")
    del train
    val = verify_rows(load(native / "validation-rows.json"), sel["validation"])
    choice, candidates = primary.choose(val, ann, head)
    compare(choice, frozen_choice["choice"], "choice")
    compare(candidates, load(native / "validation-candidates.json"), "grid")
    compare(primary.describe(val, ann, head, choice), report["validation"], "validation")
    del val
    test = verify_rows(load(native / "test-rows.json"), sel["test"])
    compare(primary.describe(test, ann, head, choice), report["test"], "test")
    print("Native primary train/validation/test metrics reproduced from verified archive")
    if full is not None:
        full_protocol_file = full / "frozen-protocol.json"
        hprotocol = load(full_protocol_file)
        hreport = load(full / "report.json")
        if (
            hprotocol["primary_protocol_sha256"] != digest(protocol_file)
            or hprotocol["primary_choice_sha256"] != digest(choice_file)
            or hprotocol["selection_sha256"] != digest(selection)
            or hprotocol["software_sha256"] != digest(hybrid.__file__)
            or digest(full_protocol_file) != hreport["protocol_sha256"]
        ):
            raise ValueError("Frozen hybrid hashes differ")
        for split in ("validation", "test"):
            n = hprotocol["hybrid_split_sizes"][split]
            rows = verify_rows(load(full / f"{split}-rows.json"), sel[split][:n])
            compare(hybrid.summary(rows, ann), hreport[split], f"hybrid.{split}")
        print("Actual paired full-hybrid validation/test metrics reproduced from verified archive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--hybrid", type=Path)
    args = parser.parse_args()
    replay(args.captures, args.primary, args.hybrid)


if __name__ == "__main__":
    main()
