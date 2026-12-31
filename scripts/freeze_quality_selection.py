"""Reproducibly choose independent image groups from a pre-reviewed licensed catalog.

Allocation uses only the frozen catalog's primary strata and group identities,
never model predictions, annotation categories or detection difficulty outcomes.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from scripts.evaluate_quality import digest, is_hash, need, text

SPLIT_ORDER = ("train", "development", "calibration", "validation", "test")
CATALOG_FIELDS = (
    "image_id",
    "group_id",
    "stratum",
    "sha256",
    "file",
    "source",
    "author",
    "license",
    "width",
    "height",
)


def select_groups(catalog, plan, seed, history=()):
    need(type(seed) is int, "Integer selection seed required")
    need(isinstance(catalog, list) and catalog, "Nonempty catalog required")
    need(isinstance(plan, dict) and plan, "Explicit group allocation by primary stratum required")
    groups, strata = defaultdict(list), {}
    ids, hashes = set(), set()
    known_hashes, known_groups = set(), set()
    for previous in history:
        need(isinstance(previous.get("images"), list), "History manifest requires images")
        for im in previous["images"]:
            need(
                is_hash(im.get("sha256")) and text(im.get("group_id")),
                "Invalid prior image identity",
            )
            known_hashes.add(im["sha256"])
            known_groups.add(im["group_id"])
    blocked = set(known_groups)
    for im in catalog:
        for field in CATALOG_FIELDS[:8]:
            need(text(im.get(field)), f"Catalog image requires {field}")
        need(is_hash(im["sha256"]), "Invalid catalog SHA-256")
        need(
            im["image_id"] not in ids and im["sha256"] not in hashes,
            "Duplicate catalog image ID or bytes",
        )
        need(
            all(type(im.get(k)) is int and im[k] > 0 for k in ("width", "height")),
            "Catalog original dimensions required",
        )
        ids.add(im["image_id"])
        hashes.add(im["sha256"])
        key, stratum = im["group_id"], im["stratum"]
        need(
            key not in strata or strata[key] == stratum,
            "Every duplicate/burst group must have a single primary stratum",
        )
        strata[key] = stratum
        groups[key].append({k: im[k] for k in CATALOG_FIELDS})
        if im["sha256"] in known_hashes:
            blocked.add(key)
    randomizer = random.Random(seed)
    selected, allocations = [], {}
    for stratum, counts in sorted(plan.items()):
        need(
            text(stratum)
            and isinstance(counts, dict)
            and set(counts) <= set(SPLIT_ORDER)
            and all(type(n) is int and n >= 0 for n in counts.values())
            and sum(counts.values()) > 0,
            "Invalid split allocation",
        )
        choices = sorted(key for key in groups if strata[key] == stratum and key not in blocked)
        need(sum(counts.values()) <= len(choices), f"Insufficient eligible groups in {stratum}")
        randomizer.shuffle(choices)
        offset = 0
        allocations[stratum] = {}
        for split in SPLIT_ORDER:
            num = counts.get(split, 0)
            selection = choices[offset : offset + num]
            offset += num
            if not num:
                continue
            allocation = [dict(im, split=split) for group in selection for im in groups[group]]
            selected.extend(allocation)
            allocations[stratum][split] = {"groups": num, "images": len(allocation)}
    need(bool(selected), "No selected images")
    return {
        "schema": "visual-quality-selection-v1",
        "seed": seed,
        "algorithm": "sort group IDs per sorted primary stratum, seeded shuffle, fixed split order",
        "allocations": allocations,
        "selected_group_counts": dict(
            Counter(
                next(im["split"] for im in selected if im["group_id"] == g)
                for g in sorted({im["group_id"] for im in selected})
            )
        ),
        "blocked_prior_groups": len(blocked.intersection(groups)),
        "images": sorted(
            selected, key=lambda im: (im["split"], im["stratum"], im["group_id"], im["image_id"])
        ),
        "note": "Selection only, no annotations or model performance claim. Freeze manual labels separately.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--history", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = select_groups(
        json.loads(args.catalog.read_text()),
        json.loads(args.plan.read_text()),
        args.seed,
        [json.loads(p.read_text()) for p in args.history],
    )
    result["input_sha256"] = {
        "catalog": digest(args.catalog),
        "plan": digest(args.plan),
        "history": [digest(p) for p in args.history],
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["allocations"], indent=2))


if __name__ == "__main__":
    main()
