"""Small single-label Places365 diagnostic and bilingual semantic retrieval."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from visual_core.config import Settings
from visual_core.engine import Engine, unit
from visual_core.taxonomy import CATEGORIES, prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    engine = Engine(Settings(models=args.models, device="cpu", tokens={"eval": "x" * 32}))
    torch = engine._runtime()
    model, _ = engine._model("semantic")
    keys = [key for key in CATEGORIES if key.startswith("scene.")]
    bank = torch.cat(
        [
            engine._text_features([prompt(k) for k in keys[i : i + 32]])
            for i in range(0, len(keys), 32)
        ]
    )
    records = []
    vectors = []
    for row in manifest["samples"]:
        img = Image.open(args.manifest.parent / row["file"]).convert("RGB")
        started = time.perf_counter()
        z = engine._image(img)
        with torch.inference_mode():
            scores = (
                torch.sigmoid(z @ bank.T * model.logit_scale.exp() + model.logit_bias)[0]
                .cpu()
                .numpy()
            )
        order = np.argsort(scores)[::-1]
        records.append(
            {
                "row": row["row"],
                "label": row["label"],
                "category": row["category"],
                "top5": [[keys[i], float(scores[i])] for i in order[:5]],
                "ms": (time.perf_counter() - started) * 1000,
            }
        )
        vectors.append(unit(z[0].cpu().numpy()))
        print("scene", len(records), flush=True)
    thresholds = []
    for value in (0.25, 0.45, 0.55, 0.65, 0.8, 0.9):
        accepted = [r for r in records if r["top5"][0][1] >= value]
        correct = sum(r["top5"][0][0] == r["category"] for r in accepted)
        precision = correct / max(1, len(accepted))
        recall = correct / len(records)
        thresholds.append(
            {
                "threshold": value,
                "accepted": len(accepted),
                "correct": correct,
                "precision_among_accepted_top1": precision,
                "recall_reference": recall,
                "coverage": len(accepted) / len(records),
                "f1": 2 * precision * recall / max(precision + recall, 1e-12),
            }
        )

    def margin(r):
        first, second = np.clip([r["top5"][0][1], r["top5"][1][1]], 1e-12, 1 - 1e-7)
        return float(np.log(first / (1 - first)) - np.log(second / (1 - second)))

    accepted = [r for r in records if margin(r) >= 1.5 and r["top5"][0][1] >= 1e-5]
    correct = sum(r["top5"][0][0] == r["category"] for r in accepted)
    precision = correct / max(1, len(accepted))
    recall = correct / len(records)
    margin_result = {
        "margin_threshold": 1.5,
        "raw_minimum": 1e-5,
        "accepted": len(accepted),
        "correct": correct,
        "precision": precision,
        "recall_reference": recall,
        "coverage": len(accepted) / len(records),
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
    }
    vectors = np.stack(vectors)
    retrieval = {}
    for language in ("en", "de"):
        metrics = []
        for k in sorted({r["category"] for r in records}):
            q = engine.text_embedding(CATEGORIES[k][language])
            ordered = np.argsort(vectors @ q)[::-1]
            rel = np.array([records[i]["category"] == k for i in ordered])
            ranks = np.flatnonzero(rel) + 1
            metrics.append(
                {
                    "category": k,
                    "recall_at_5": float(rel[:5].sum() / rel.sum()),
                    "recall_at_10": float(rel[:10].sum() / rel.sum()),
                    "reciprocal_rank": 1 / float(ranks[0]),
                }
            )
        retrieval[language] = {
            "macro_recall_at_5": float(np.mean([m["recall_at_5"] for m in metrics])),
            "macro_recall_at_10": float(np.mean([m["recall_at_10"] for m in metrics])),
            "mrr": float(np.mean([m["reciprocal_rank"] for m in metrics])),
            "queries": metrics,
        }
    output = {
        "source": manifest["dataset"],
        "seed": manifest["seed"],
        "protocol": "Seeded row-window sampling, up to 3 per explicitly mapped Places365 class; One label per reference. Top1 match/abstention, not multi-label precision. Other scenes might also be valid. Retrieval against this same small labeled collection; text queries are category names, not natural-language benchmark.",
        "sample_size": len(records),
        "taxonomy_scene_count": len(keys),
        "top1": sum(r["top5"][0][0] == r["category"] for r in records) / len(records),
        "top5": sum(r["category"] in [v[0] for v in r["top5"]] for r in records) / len(records),
        "thresholds": thresholds,
        "margin_rule": margin_result,
        "retrieval": retrieval,
        "records": records,
    }
    args.output.write_text(json.dumps(output, indent=2))
    print(json.dumps({k: v for k, v in output.items() if k not in ("records", "retrieval")}))


if __name__ == "__main__":
    main()
