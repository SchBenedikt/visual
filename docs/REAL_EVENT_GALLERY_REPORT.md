# Visual gallery and real-event recognition verification

The gallery work starts from the tested management revision
`f04a8bf372a018509a5d09540806912d5a48b97c` (merged main
`0765f151bbe77b6094f1385c871a2d852b50fea3`, identical tree). All
recognition results below are actual local CPU inference with pinned
RT-DETR, SigLIP 2 and Grounding DINO Tiny on macOS ARM64, four threads.
No external inference, user/private photo, identity matching or generative
test images were used in the real-event diagnostic.

## Visual gallery and model controls

- Category directory searches English labels and selected aliases, displaying
  exact transactional media counts. A bounded keyset page returns up to
  twelve matching media, preview JPEGs and only actual positions for the
  selected category on the retained first frame. Later-frame detections,
  corrected categories and nonlocalized material/scene labels remain results
  without fabricated positions. Missing previews are shown as such.
- Visual cards lead with the actual retained picture. Gold outlines
  highlight selected category boxes, other objects are not outlined;
  filenames are optional. Open any card to review evidence and confirm/reject
  categories; originals are not reconstructed from previews.
- Image analysis continues to show results automatically in the same tab,
  with the existing durable status polling. The web app shows model-specific
  raw scores without interpreting them as percentages. Actual multi-source
  spatial fusion is distinct from single-source candidates; selected known
  near-overlap alternatives are flagged as competing labels. No arbitrary
  score inflation, threshold-only accuracy claim or verified badge.
- Settings now offers session defaults for retained previews, generic person
  boxes, OCR and whether extended weights must be available; deployment limits
  are human-readable and read-only. Model status cards distinguish manifests
  present from loaded runtime state. An optional separate deployment admin
  credential enables one explicit pinned verify/install-missing operation;
  tenant bearer tokens alone cannot modify shared model files. No arbitrary
  model URLs, remote code, deletion or overwriting loaded weights.

### Measured gallery query

A temporary synthetic SQLite index contained 200,000 media records, 50,000
matching selected-category records each with a 64×64 JPEG and one normalized
box. The benchmark includes one database snapshot query and base64 encoding
of at most twelve previews; it does not include HTTP, network, large preview
or browser rendering time. Fifty repetitions per page:

| Category gallery page | Median | p95 |
| --- | ---: | ---: |
| First | 0.569 ms | 0.773 ms |
| Deep cursor (~90% of ID range) | 0.558 ms | 0.717 ms |

Actual query plan: covering index search with tenant, category and
`media_id > cursor`. Response was 16,756 bytes for the synthetic tiny-preview
page, not a representative full-size JPEG payload. [Raw metrics](benchmarks/gallery-synthetic-200k.json).
Reproduce: `python -m scripts.benchmark_gallery --count 200000 --repeats 50 --output /tmp/gallery.json`.
This does not establish one-million-photo real-browser throughput.

## Real-event diagnostic design

All 18 selected visible-region annotations, exact accepted category aliases,
source links, license, original SHA-256 and dimensions were frozen **before
inference** in the [annotation manifest](benchmarks/real-event-annotations.json).
Selected targets are approximate manually reviewed visible-region boxes, with
partial occlusion where visible. Matching is greedy one-to-one with
predeclared class aliases and IoU ≥ .5. The images are non-exhaustive
annotations; unselected candidates are not all false positives. Do not
interpret selected-target coverage as dataset precision, recall, AP/mAP or a
calibration dataset.

Sources (no original or derivative photo is distributed in this repository):

- [Crowd at Kallio Block Party 2023](https://commons.wikimedia.org/wiki/File:Crowd_at_Kallio_Block_Party_2023.jpg),
  JIP, 2023-08-05, 4608×3456, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [Wiener Rathausplatz Film Festival](https://commons.wikimedia.org/wiki/File:Wiener_Rathausplatz_Film_Festival.jpg),
  Sandor Somkuti, 2025-07-20, 7525×5017, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [Busy outdoor market](https://commons.wikimedia.org/wiki/File:DSCF0971_Busy_outdoor_market_scene_with_vendors_and_shoppers_under_colorful_tarps_-_a_blue_motorbike_and_a_standing_fan_sit_in_the_foreground_as_people_browse_stalls.jpg),
  PattayaPatrol, 2025-07-03, 6240×4160, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

All three exact originals were decoded at their source resolution. The
previous automatic pipeline ran first. Its results identified missing
public-space infrastructure concepts and systematic confused labels.
The new general infrastructure vocabulary group adds a bounded grounding
pass for fan, canopy, tower, awning, stage, market stall, street lamp,
barrier, scaffolding and bollard. The original annotation set is unchanged.
The retest on the same images is a **development retest, not independent
validation**. Increased candidate coverage can also mean increased noise.

| Real photograph | Baseline matches / targets | Retest matches / targets | Baseline localized candidates | Retest candidates | Baseline CPU s | Retest CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kallio block party | 6/6 | 6/6 | 43 | 47 | 21.60 | 20.08 |
| Vienna film festival | 2/6 | 4/6 | 73 | 76 | 14.09 | 15.37 |
| Outdoor market | 3/6 | 5/6 | 39 | 43 | 14.94 | 15.16 |
| Total selected targets | **11/18** | **15/18** | 155 | 166 | 50.63 | 50.61 |

First image includes model loading, later images are warm in the same
engine process. These are single observed timings from independent runs
on a shared Mac, not controlled throughput or speedup claims. Retest used
22, 21, 21 detector passes and process cumulative peak RSS 4.83 GB (macOS
byte units). Earlier process peak was 4.66 GB. The additional pass is
within the 12-pass extended grounding bound; normal recognition remains
accuracy-first.

Actual newly matched targets: Vienna canopy (IoU .840, raw grounding score
.420), tower (.933, .451), market fan (.811, .660), blue canopy (.929,
.347). Existing Kallio purple tent (.672, .314) and curved building (.869,
.360) demonstrate that a visually correct Grounding DINO detection can
have a low raw score. These values are not 31%, 36% or 42% probabilities.

Residual errors are substantial. The Vienna right tree and the left
umbrella did not match; the market green canopy did not match. The motorbike
also generated boat/tractor candidates, the fan was also labelled
audio mixer/basketball hoop, and building/tower regions had lighthouse
alternatives. These overlapping competing labels are explicitly flagged
rather than treated as independent confirmation. Other low-scoring
candidates can still be wrong, such as a road sign or stage equipment in
background clutter. Do not count unannotated candidates as all true or all
false. Human review remains necessary.

Actual machine-readable outputs:
[baseline](benchmarks/real-event-results.json) and
[development retest](benchmarks/real-event-retest.json).
They include normalized boxes, raw scores, uncertainty and provenance;
no real event photograph is redistributed.

### Supplementary independent accessory holdout

The separate [frozen holdout annotations](benchmarks/real-event-holdout-annotations.json)
were supplied before inference by an independent reviewer, after the new
pipeline was fixed. No tuning was performed on the holdout outcomes. The
real 900×600 performance photograph
[Afrojack at Hangout Music Festival 2013](https://commons.wikimedia.org/wiki/File:Afrojack_at_Hangout_Music_Festival_2013.jpg)
is by Mark Runyon / [ConcertTour.net](https://www.concerttour.net/afrojack-hangout-photos),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The diagnostic
recognizes accessories, not the person's identity.

| Selected target | IoU | Raw model score |
| --- | ---: | ---: |
| Sunglasses | .793 | .849 |
| Headphones | .831 | .758 |
| Wristwatch | .848 | .666 |

All **3/3** selected targets matched, 30 raw localized candidates, 19
detector passes, 20.80 s cold CPU time, process peak RSS 3.63 GB. Many
unselected background candidates are wrong/uncertain. This supplementary
single image does not make an independent statistical calibration or
generalized accuracy benchmark. [Actual holdout output](benchmarks/real-event-holdout-results.json).

### Reproduce

From the repository, using the current pinned default models:

```bash
visual ensure-models
python -m scripts.evaluate_real_events --download --images /tmp/visual-event-originals \
  --models models --output /tmp/visual-real-event-results.json
python -m scripts.evaluate_real_events --download --annotations docs/benchmarks/real-event-holdout-annotations.json \
  --images /tmp/visual-event-originals --models models --output /tmp/visual-holdout-results.json
```

The downloader checks exact frozen hashes and dimensions. Run the same script
against a separate checkout of the original management commit for a new
baseline comparison; only the pinned local models and public source images
are used. No score threshold has been raised to manufacture improved coverage
and no confidence score has been rescaled. An independent labeled calibration
set and larger dataset benchmarks (e.g. LVIS/Open Images/COCO with their correct
specific evaluation protocols) remain necessary.

## Verification and limits

- 64 non-inference tests passed, one optional test skipped. Tests cover
  all category gallery pages, exact count, per-frame highlighting, missing
  previews, manual/nonlocalized tags, bounds, alias search, tenant isolation
  and separate admin credentials/model operation concurrency.
- Actual local browser uses the existing synthetic demo and one actually
  analyzed crop; duplicate demo records deliberately exercise pagination,
  not recognition accuracy. The same-tab result appeared automatically, the
  selected dog gallery traversed all 15 matching records across 12 + 3
  thumbnails, and clicking a card opened the actual selected media. Settings
  saved OCR preference and applied it to new analysis; the model management
  card workflow performed actual administrator-authorized verification of a
  pinned checkpoint. Four genuine screenshots use only synthetic demo data;
  no real identifiable crowd photographs or credentials are displayed.
- Three final pinned-model inference, actual HTTP queue/search and ephemeral
  live-recognition tests passed separately on the public synthetic fixture,
  as well as the actual real-event inference recorded above. Docker CLI is unavailable locally; the existing
  GitHub container CI must validate builds. No model file publishing,
  deployment or release was performed.
