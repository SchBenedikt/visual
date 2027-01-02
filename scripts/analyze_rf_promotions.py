"""Post-hoc descriptive corroboration evidence; no candidate or threshold selection."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.analyze_integrated_visibility import official_matches
from scripts.train_region_probe import write_json
from visual_core.rf_corroboration_research import promote
from visual_web.visualization import default_visible


def describe(rows, ann, rule, head):
    _, actual = official_matches(rows, ann, "baseline", False)
    observed = {id(p): target for _, p, target in actual}
    baseline_visible, _ = official_matches(rows, ann, "baseline", True)
    output = []
    categories = Counter()
    kinds = Counter()
    evidence = []
    for row in rows:
        previous = row["baseline"]["predictions"]
        candidate = promote(previous, row["rf"], rule, head)
        output.append(dict(row, candidate={"predictions": candidate}))
        for before, after in zip(previous, candidate, strict=True):
            if "experimental_rf_corroboration" not in after:
                continue
            if default_visible(before) or not default_visible(after):
                raise ValueError("Invalid promotion")
            target = observed.get(id(before))
            status = "ignored_or_capped" if target is None else "matched" if target else "unmatched"
            kinds[status] += 1
            categories[f"{before['category']}:{status}"] += 1
            support = after["experimental_rf_corroboration"]
            evidence.append(
                {
                    "image_id": row["image_id"],
                    "category": before["category"],
                    "native_score": before["score"],
                    "original_evidence": before.get("evidence_level"),
                    "uncertainty_unchanged": before["uncertain"] == after["uncertain"],
                    "geometry_unchanged": before["box"] == after["box"],
                    "score_unchanged": before["score"] == after["score"],
                    "official_emitted_match_status": status,
                    "rf_witness": support["witness"],
                    "learned_rank": support["rank"],
                }
            )
    candidate_visible, _ = official_matches(output, ann, "candidate", True)
    gain = candidate_visible.keys() - baseline_visible.keys()
    loss = baseline_visible.keys() - candidate_visible.keys()
    area_by_target = {a["id"]: a["area"] for a in json.loads(ann.read_text())["annotations"]}

    def by_size(targets):
        return dict(
            Counter(
                "small"
                if area_by_target[target] <= 32**2
                else "medium"
                if area_by_target[target] <= 96**2
                else "large"
                for _, target in targets
            )
        )

    return {
        "scope": "Descriptive actual promotion evidence; no new thresholds or fit",
        "promotion_counts": dict(kinds),
        "category_counts": dict(categories),
        "new_visible_matched_targets": len(gain),
        "new_visible_targets_by_size": by_size(gain),
        "lost_visible_targets_by_size": by_size(loss),
        "previous_visible_targets_no_longer_matched_due_to_matching_order": len(loss),
        "promotions": evidence,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    choices = json.loads((args.archive / "frozen-choice.json").read_text())["choice"]
    head = {
        k: np.asarray(v) for k, v in json.loads((args.archive / "head.json").read_text()).items()
    }
    ann = args.archive / "annotations.json"
    write_json(
        args.output,
        {
            split: {
                key: describe(
                    json.loads((args.archive / f"{split}-rows.json").read_text()),
                    ann,
                    choices[key],
                    head,
                )
                for key in ("candidate", "direct")
            }
            for split in ("validation", "test")
        },
    )


if __name__ == "__main__":
    main()
