# Local high-resolution OCR

OCR remains optional per analysis request. It uses the installed local
Tesseract executable and configured language packs; no external inference
service is involved.

The previous implementation performed a single 2400-pixel maximum-side
rescale, losing tiny printed text in otherwise high-resolution photographs.
The new pipeline preserves this original global reading and automatically
adds a sparse global pass plus overlapping original-pixel crops when the
longest side exceeds 2400 pixels.

The same physical word can be detected in more than one crop. Geometry-aware
deduplication keeps one reading rather than counting repeated occurrences
at the same position; identical words at different positions remain distinct.
Internal seam fragments are rejected. A new detail reading is admitted only
after matching a separate image scale/crop at the same location, or after
matching both a local line re-read and an isolated word re-read. This is
same-model corroboration, **not independent model verification** or a
calibrated probability. All accepted words retain normalized original-image
boxes and the original Tesseract score. The older global reading remains
available and explicitly marked as a single reading.

The API keeps the existing `ocr.text`, `ocr.words` and
`ocr.configured_languages` fields and adds:

- `words[].confidence_type = "raw_tesseract_score"`
- `words[].source` and `words[].evidence` to distinguish single global
  readings, cross-scale agreement and localized reading agreement
- `hypotheses`: bounded unconfirmed detail readings, excluded from the
  normal searchable OCR text
- `analysis`: actual pass counts, whether detail passes completed, raw and
  corroborated counts, readback/word/hypothesis limits and explicit indication
  that the scores are not calibrated.

The global and detail stages share one 90-second deadline, at most 16
overlapping detail passes, 64 local readback attempts (each may perform two
bounded subprocess calls), 10,000 words and 512 returned hypotheses. A
timed-out detail stage retains the global result and marks coverage incomplete.
The OCR-only cache fingerprint changes; non-OCR cache keys remain unchanged.

## Measured results

Tesseract 5.5.0, local CPU, English language pack. See the [machine-readable
results](benchmarks/ocr-detail-results.json). The synthetic fixture deliberately
uses small (14–20 pixel) distributed printed labels on a 6000×4000 canvas.
It is a development check, not a representative natural-image dataset.

| Sample | Global only | New global + detail | Elapsed baseline → new |
|---|---:|---:|---:|
| Known printed-word development fixture | 2/19 | 19/19 | 0.83 → 6.64 s |
| Portobello Road curved sign, fresh independent photo | 0/3 | 0/3 | 2.32 → 20.44 s |
| Joe's Shanghai storefront, fresh independent photo | 0/7 | 2/7 | 1.91 → 26.32 s |
| Combined fresh selected real-photo targets | 0/10 | 2/10 | — |

On the two independent photographs the new stage emitted three extra words:
two clearly correct small printed words, `ZAGAT` and `RATED`, and one
incorrect/incomplete `AN` reading on the curved teapot sign. Existing raw
global words were retained. This is a limited measured recall gain, not
evidence of high general OCR precision or of any object-detection improvement.
The two earlier development photographs (a Munich fruit stall and Leicester
Market) did not improve on their frozen selected targets; the crowded
handwritten, angled and decorative lettering remains difficult. An earlier
unverified all-detail trial produced substantial texture noise and was not
shipped. The independent targets were frozen before their inference and the
engine digest was checked by the evaluator.

## Reproduce

The real source photos are not redistributed. Their exact original byte hashes,
source URLs, attribution, licenses and selected target regions are in
[development](benchmarks/ocr-real-selected-manifest.json) and
[independent](benchmarks/ocr-independent-selected-manifest.json) manifests.
Download the original files locally using the indicated Commons sources and
use the manifest file names. Do not tune against the independent photographs.

```sh
python -m scripts.make_ocr_fixture --output-directory /path/to/ocr-fixtures
python -m scripts.evaluate_ocr \
  --manifest /path/to/ocr-fixtures/ocr-synthetic-manifest.json \
  --images /path/to/ocr-fixtures --output synthetic.json
python -m scripts.evaluate_ocr \
  --manifest docs/benchmarks/ocr-independent-selected-manifest.json \
  --images /path/to/originals --output independent.json --require-frozen-engine
```

The evaluator checks original image hashes and matches each selected word
once, with exact normalized text and predicted box center in its frozen
region. No data are sent to any external service. Use `--include-raw` for a
local diagnostic including all words/hypotheses. The selected targets are
non-exhaustive; a full OCR dataset with complete transcriptions is necessary
for general precision, recall and word/character-error-rate claims.

## Limits

OCR output may include false readings from textures, occlusion, unusual
fonts, unsupported scripts, reflections or curved/perspective-distorted
signs. Two agreeing reads from one engine can still both be incorrect. The
included independent photo experiment is intentionally small, and only English
was tested here. Installing an additional language pack does not by itself
prove accuracy on that language. The system never treats raw 0–1 scores as
calibrated correctness.
