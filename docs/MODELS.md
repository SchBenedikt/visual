# Model choices and license boundaries

| Capability | Selected provider | Upstream license | Decision |
|---|---|---|---|
| Localized objects | [RT-DETR R50](https://huggingface.co/PekingU/rtdetr_r50vd), revision df939e661d8c52e80608d1ec566561aabd25a4e7 | Apache-2.0 | real 80-class COCO detector, transformer end-to-end boxes, 172 MB safetensors |
| Scene, context, attributes, semantic retrieval | [SigLIP 2 base patch16 224](https://huggingface.co/google/siglip2-base-patch16-224), revision 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2 | Apache-2.0 | shared visual/text embedding, multilingual, ~1.5 GB weights, fixed-resolution checkpoint loaded through AutoModel |
| OCR | [Tesseract](https://github.com/tesseract-ocr/tesseract) | Apache-2.0 | optional local printed-text OCR, region word boxes, configured eng/deu language models |
| ANN | [FAISS](https://github.com/facebookresearch/faiss) | MIT | optional immutable IVF-SQ8 with exact candidate rerank |

Pinned HF revisions, HTTPS download, LFS upstream SHA-256 comparison, size
checks and local SHA-256 manifest. Only safetensors and non-executable config/
tokenizer files are fetched. Model loader forbids remote code and network access.
Installation of model weights is separate from software installation and must
respect provider and dataset license terms. No third-party weights shipped.

Alternatives considered (not measured head-to-head): DETR also Apache-2.0 but
RT-DETR targets lower detector latency; OpenCLIP offers many checkpoints with
different language coverage, training and license terms; DINO visual-only
embeddings need a compatible text model for multilingual retrieval. YOLO-family
weights and implementations have varying license conditions; do not bundle
without checking each. Open-vocabulary Grounding DINO/OWL models promise richer
localized objects but add inference cost; specialized Places365 classifiers may
improve scene classification; Florence/BLIP and other vision-language captioning
introduce hallucination/cost and require separate validation. OCR alternatives
PaddleOCR are worth benchmarking but not needed for this baseline. ONNX/OpenVINO
could improve CPU performance, and native Core ML/MLX could help M-series Macs;
not implemented or claimed. A uniform benchmark across tasks, hardware and
licenses is future work.

The four profiles change detection and label candidate thresholds and video
sample budgets; accurate/maximum compare a second transformed image for
uncertain semantic scores. This is a conservative consistency check, **not**
a calibrated model ensemble. Higher-cost profiles do not establish greater
accuracy without evaluation. Maximum profile is experimental. No fine-grained
species/landmarks identification or caption generation is promised.

Scene candidates use a relative softmax over the declared scene taxonomy,
with raw sigmoid scores and top-1 margin also supplied. A high relative score
alone is not evidence that the scene exists. The original absolute threshold
was rejected on diagnostic evidence; ambiguous alternatives are flagged.
Known exact English/German taxonomy aliases normalize to the English query,
otherwise free text is processed unchanged; no general translation is claimed.

## Optional detector registry (revision 2)

The following checkpoints were pinned from the official Hugging Face model
repository metadata (all report Apache-2.0 licenses). Optional downloads use
the same safetensors manifest verification and are excluded from default
download/readiness. Explicit selectors: `detector_fast`, `detector_v2` and
`open_vocabulary`. R18 and R50 paired results are in [REVISION_REPORT.md](REVISION_REPORT.md).

| Selector | Model | Revision |
|---|---|---|
| detector_fast | PekingU/rtdetr_r18vd | ac77a11ff0170a41b771c03264987f8ce2b0d753 |
| detector_v2 | PekingU/rtdetr_v2_r50vd | 282494075698cab9faa1096ae26856890030c817 |
| open_vocabulary | IDEA-Research/grounding-dino-tiny | a2bb814dd30d776dcf7e30523b00659f4f141c71 |

Open-vocabulary masks/categories are not ground-truth labels; this option emits
raw detector boxes for supplied English phrases and marks all results uncertain.
