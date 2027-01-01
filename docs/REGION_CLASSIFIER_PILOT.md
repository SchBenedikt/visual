# Supervised region recognition pilot

The high-accuracy review identifies semantic classification as a bottleneck:
additional proposal boxes can have the correct geometry while the semantic
model picks the wrong label. This experiment trains a discriminative head on
actual annotated image crops instead of adding another correlated zero-shot
model or manipulating a display threshold. It uses the same pinned SigLIP2
semantic image embeddings as Visual ([model card, Apache 2.0](https://huggingface.co/google/siglip2-base-patch16-224)). No inference request leaves the machine.

## Reproducible protocol

- COCO inputs are the public detection-datasets/coco mirror at immutable
  revision `cf0b22332314a937e9dc8a1957b21725430bb41d`. The two exact shard
  names and SHA-256 values are defined in the training script.
- The COCO pilot uses 240 distinct train, 60 validation and 100 test images.
  Historical COCO image IDs from the repository are excluded; exact image
  hashes and a 64-bit difference-hash near-duplicate screen are applied across
  selected groups. The latter is a heuristic, not exhaustive capture-group
  verification. Foundation-model prior exposure is unknown.
- The LVIS pilot additionally excludes the 400 COCO-pilot groups and their
  hashes/fingerprints. It uses official LVIS v1 train/validation annotations
  and distinct matching COCO image groups: 200 train, 50 validation and 80 test.
  The original official annotation archive hashes are pinned. The annotations
  originate from [LVIS](https://www.lvisdataset.org/dataset), Agrim Gupta,
  Piotr Dollár and Ross Girshick, under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). COCO annotations
  originate from the [COCO Consortium](https://cocodataset.org/), CC BY 4.0.
  COCO photographs retain their individual terms; no images or model weights
  are redistributed by this repository.
- Oracle crops use annotated bounding boxes with 10% padding. This deliberately
  isolates semantic classification from detection localization. The COCO
  parquet mirror lacks crowd flags; its crop metric includes the provided
  region rows, not official COCO detection metrics.
- Train a class-balanced ridge head on frozen normalized region embeddings.
  The minimum training-region support is five for COCO and four for LVIS;
  unsupported classes retain their independent zero-shot scores. The weight
  blending learned and zero-shot relative scores is selected on validation
  only. The learned head, selection digest and selected weight are frozen
  before test inference. Neither score is a calibrated probability.
- A separate paired actual RT-DETR experiment keeps the same boxes and
  original detector rank scores, testing only candidate label corrections.
  Its rule is chosen on 30 validation captures and frozen before 60 test
  captures. The 60 images overlap the held-out COCO oracle pilot by design,
  but are not used in training or rule selection. Official COCO crowd-aware
  matching at IoU 0.50 and rank score 0.50 is used. A candidate must improve
  at least two true positives without lowering precision, recall or small-object
  recall on both splits. A failed gate does not change the default detector.
  This is a global-detector diagnostic, not a full hybrid pipeline benchmark.

## Re-run locally

Use an isolated Python environment with Visual's inference extras plus
`pyarrow`, `ijson` and `pycocotools==2.0.11`. Install the pinned
`semantic` and `detector` weights using Visual's model registry. Download
the exact parquet shards from the pinned mirror and LVIS v1 annotation
archives from the official site. The scripts reject unexpected hashes.

```bash
python -m scripts.train_region_probe \
  --train train.parquet --val val.parquet --models models --out work/coco
python -m scripts.evaluate_region_probe_detector \
  --val val.parquet --annotations instances_val2017.json \
  --models models --pilot work/coco --out work/detector
python -m scripts.train_lvis_region_probe \
  --train train.parquet --val val.parquet \
  --lvis-train lvis_v1_train.json.zip --lvis-val lvis_v1_val.json.zip \
  --prior work/coco/selection.json --models models --out work/lvis
```

Sources:

- [Pinned COCO train shard](https://huggingface.co/datasets/detection-datasets/coco/blob/cf0b22332314a937e9dc8a1957b21725430bb41d/data/train-00000-of-00040-67e35002d152155c.parquet)
- [Pinned COCO validation shard](https://huggingface.co/datasets/detection-datasets/coco/blob/cf0b22332314a937e9dc8a1957b21725430bb41d/data/val-00001-of-00002-7af5414a3b178949.parquet)
- [COCO validation instance annotations mirror](https://huggingface.co/datasets/merve/coco/blob/9e50abcdc1361852f34841af4939cbcd2d37c92f/annotations/instances_val2017.json); the official upstream URL failed with HTTP 503. All 139 rows in the existing repository's official subset matched by image, category, bounding box, area and crowd flag.
- [Official LVIS v1 training annotations](https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip) and [validation annotations](https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip).

## First actual held-out COCO result

The CPU-only run used PyTorch 2.16.0+cpu, Transformers 5.27.1, NumPy 2.3.5,
PyArrow 25.0.1, x86-64, six PyTorch threads and 16 region crops per batch.
It trained on 1,727 regions and 62 sufficiently represented classes, selected
its fixed 0.75 blending weight on 457 validation regions, then evaluated 717
regions from 100 untouched test images spanning 69 categories. The official
COCO mirror cross-check matched 1,174 annotation rows across the 160 selected
validation and test images.

| Oracle-region classification metric | Zero-shot | Supervised hybrid |
|---|---:|---:|
| Top-1, all annotated crops | 58.58% (420/717) | 71.55% (513/717) |
| Macro top-1 across present classes | 64.54% | 69.00% |
| Small mask-area crops | 44.76% (141/315) | 55.87% (176/315) |
| Medium mask-area crops | 71.19% (168/236) | 85.59% (202/236) |
| Large mask-area crops | 66.87% (111/166) | 81.33% (135/166) |
| Excluding person regions | 57.74% (291/504) | 63.49% (320/504) |

123 incorrect predictions became correct, and 30 correct predictions became
incorrect. The paired image-group bootstrap (10,000 resamples) gives a
percentile 95% interval of +8.34 to +17.65 percentage points on this sample.
The largest gains came from person (+64 correct), car (+14) and traffic light
(+11), while vase (-6) and donut (-3) regressed. This is not a detection-accuracy,
recall or mAP measurement. The test image groups are disjoint from training
and validation, not guaranteed unseen by the foundation model.

Feature extraction took 229.84 s for training, 61.48 s for validation and
101.58 s for test. Peak process RSS was 3.61 GiB. Model reading/loading and
selection hashing are not included in these per-split feature times.
Reproduce the paired analysis with:

```bash
python -m scripts.analyze_region_probe --val val.parquet --pilot work/coco
```

## Paired actual detector result: rejected

The global RT-DETR baseline performed significantly better than crop-only
zero-shot classification. On the 30 separate validation images, the baseline
matched 140 of 199 eligible objects with 17 false positives. None of the 12
predeclared relabeling rules qualified for use: even the best nontrivial
validation candidate lost a true positive and added a false positive.
For transparency the frozen best nontrivial rule was still evaluated as a
diagnostic on 60 held-out images:

| Actual localized object metric | RT-DETR baseline | Relabeling diagnostic |
|---|---:|---:|
| Precision, IoU ≥ .50 | 79.17% | 78.65% |
| Recall, IoU ≥ .50 | 65.38% | 64.95% |
| F1 | 71.61% | 71.14% |
| Small-object recall | 46.19% | 45.29% |
| AP50 | 69.70% | 68.51% |
| AP50:95 | 52.72% | 52.22% |
| True positives | 304 | 302 |
| False positives | 80 | 82 |
| False negatives | 161 | 163 |

The diagnostic changed 12 candidate labels; validation and holdout both
failed the predetermined quality gate. The original detector's ranking
score is retained only for comparability, not represented as a new class
probability. Validation inference (including model loading and region
embedding) took about 56 s; test inference about 97 s. Neither includes
the official evaluator or initial model verification time.

**The default detector remains unchanged.** Better classification on perfect
annotation boxes does not automatically transfer to predicted regions.
The next supervised experiment should learn directly from predicted boxes,
including difficult overlapping false-positive candidates, class-aware
duplicate and background negatives, and retain the original detector as the
paired comparator on new independent images.

## Second actual held-out long-tail result

The LVIS pilot trained on 2,548 annotated regions across 200 training images
(300 categories present, 165 meeting minimum support), selected a 0.25 blend
on 446 validation regions from 50 images, then used 929 annotated regions
from 80 previously unexamined test images. The 1,203 LVIS text concepts all
competed at inference, including classes without trained classifier weights.
The 330 selected images are disjoint from the 400 COCO-pilot groups by ID,
exact hash and the same near-duplicate screen. The full selection reference
contains hashes and IDs; the annotation manifest is reproducible from the
official archive hashes using the prepare command.

| LVIS oracle-region classification metric | Zero-shot | Supervised hybrid |
|---|---:|---:|
| Top-1, all annotated crops | 18.30% (170/929) | 21.85% (203/929) |
| Macro top-1 across 158 present categories | 36.56% | 37.58% |
| Small mask-area crops | 7.81% (50/640) | 10.94% (70/640) |
| Classes with supervised support | 14.03% (95/677) | 19.35% (131/677) |
| Classes without supervised support | 29.76% (75/252) | 28.57% (72/252) |
| Rare-frequency targets (only two) | 1/2 | 0/2 |

50 wrong predictions became correct and 17 correct predictions became wrong.
Paired image-level bootstrap (10,000 resamples) gives a percentile 95% delta
interval of +0.20 to +7.48 percentage points, on this restricted sample.
The high number of small targets, many visually overlapping synonymous or
fine-grained categories, and limited class training support remain major
constraints. The rare sample is far too small for a general conclusion.
No candidate is promoted to the default recognition engine.

CPU feature extraction took 332.53 s train, 65.28 s validation and 131.73 s
test; peak process RSS 4.02 GiB. Model/text-feature loading is not included
in the per-split feature times. Full actual results and category counts:
[COCO report](benchmarks/region-probe-coco-report.json),
[COCO paired intervals](benchmarks/region-probe-coco-paired.json),
[detector report](benchmarks/region-probe-detector-report.json),
[paired detector rows](benchmarks/region-probe-detector-rows.json),
[LVIS report](benchmarks/region-probe-lvis-report.json),
[LVIS paired intervals](benchmarks/region-probe-lvis-paired.json),
[LVIS selection reference](benchmarks/region-probe-lvis-selection-reference.json).
Reproduce the LVIS paired analysis using
`python -m scripts.analyze_region_probe --val val.parquet --pilot work/lvis`.

### Actual illustrative image regions

The following three public photos were used in previous development
diagnostics and are **not a new independent test**. The outlines come from
the pre-existing manual annotation manifest, not from automatic localization.
The two displayed labels are actual inference from the frozen 1,203-category
LVIS zero-shot and supervised heads, respectively. All selected regions in
these three photos are shown, including incorrect predictions; the new head
does not fix the mural, and the bracelet label even regresses. The illustrations
are not proof of end-to-end accuracy. See the [complete actual labels and
source attribution](benchmarks/region-probe-illustrations.json).

![Actual oracle-region labels for a DJ photograph](assets/region-probe/dj-holdout-region-probe.jpg)

Photo: [Mark Runyon / ConcertTour.net, Afrojack at Hangout Music Festival 2013](https://commons.wikimedia.org/wiki/File:Afrojack_at_Hangout_Music_Festival_2013.jpg), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); annotated adaptation [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

![Actual oracle-region labels for a crowd against a mural](assets/region-probe/street-art-region-probe.jpg)

Photo: [Fquasie, Street Art photograph](https://commons.wikimedia.org/wiki/File:Street_Art_photograph.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); annotated adaptation under the same license.

![Actual oracle-region labels for a busy market](assets/region-probe/market-region-probe.jpg)

Photo: [PattayaPatrol, outdoor market scene](https://commons.wikimedia.org/wiki/File:DSCF0971_Busy_outdoor_market_scene_with_vendors_and_shoppers_under_colorful_tarps_-_a_blue_motorbike_and_a_standing_fan_sit_in_the_foreground_as_people_browse_stalls.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); annotated adaptation under the same license.

The originals can be retrieved from the existing event annotation manifests;
checksums are validated by `scripts.illustrate_region_probe`. Run with
`--pilot work/lvis --models models --photos /path/to/three/originals --out work/illustrations`
and optional local font paths. No originals or model weights are committed.

## Conclusion

The new supervised research pipeline is a useful step away from repeated
zero-shot threshold tuning, but the measured end-to-end detector gate failed
and the 96% goals remain open. The next controlled supervised trial should
train on real detector proposals and hard negative regions, not only ideal
annotation boxes, with a much larger long-tail training bank and truly
separate representative evaluation captures. These results do not authorize
a production replacement.

Subsequent research: [supervised verification of actual detector proposals](PROPOSAL_VERIFIER.md).
