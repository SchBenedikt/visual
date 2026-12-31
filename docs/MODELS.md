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

The automatic pipeline uses RT-DETR global/overlapping tiles, SigLIP concept
retrieval followed by Grounding DINO, and a focused small-accessory search.
The semantic mirror consistency check is not independent calibration.
There are no selectable quality profiles. Scores are raw model values,
localized boxes are distinct from image-level material/scene hypotheses, and
the system cannot recover wholly invisible objects.

Scene candidates use a relative softmax over the declared scene taxonomy,
with raw sigmoid scores and top-1 margin also supplied. A high relative score
alone is not evidence that the scene exists. The original absolute threshold
was rejected on diagnostic evidence; ambiguous alternatives are flagged.
Known exact English/German taxonomy aliases normalize to the English query,
otherwise free text is processed unchanged; no general translation is claimed.

## Extended vocabulary and diagnostic detector registry

The following checkpoints were pinned from the official Hugging Face model
repository metadata (all report Apache-2.0 licenses). Default setup includes Grounding DINO Tiny; R18/R50v2 remain optional
diagnostic selectors. All downloads use the same pinned manifest verification. R18 and R50 paired results are in [REVISION_REPORT.md](REVISION_REPORT.md).

| Selector | Model | Revision |
|---|---|---|
| detector_fast | PekingU/rtdetr_r18vd | ac77a11ff0170a41b771c03264987f8ce2b0d753 |
| detector_v2 | PekingU/rtdetr_v2_r50vd | 282494075698cab9faa1096ae26856890030c817 |
| open_vocabulary | IDEA-Research/grounding-dino-tiny | a2bb814dd30d776dcf7e30523b00659f4f141c71 |

Grounding DINO emits localized boxes for supplied phrases; no masks are
implemented. The automatically selected concept bank and curated phrases
are bounded, with raw scores and uncertainty. A generic person rectangle may
guide accessory crops, without face identification.

### Candidate architecture research

- [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny)
  (Apache-2.0): prompt-conditioned detection, compatible with the existing
  pinned Transformers/safetensors loader and measured locally.
- [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) (Apache-2.0):
  existing image-text retrieval model reused for candidate retrieval, avoiding
  another large model. This is a fixed catalog, not unconstrained generation.
- [Florence-2 Large](https://huggingface.co/microsoft/Florence-2-large)
  (MIT model card/license): caption, phrase grounding and region tasks are
  promising for unconstrained discovery. Not integrated or benchmarked here;
  pin a compatible safetensors revision, verify native model support (no remote
  Python code), evaluate against the same held-out annotations before adoption.
- [RAM++](https://github.com/xinyu1205/recognize-anything) (Apache-2.0 software):
  wider automatic tagging is promising, but upstream examples use PTH weights;
  confirm weight terms and safe native loading before enabling. Not measured.
- [SAM 3](https://github.com/facebookresearch/sam3/blob/main/README.md):
  text-conditioned segmentation is promising but has a [separate SAM license](https://github.com/facebookresearch/sam3/blob/main/LICENSE).
  We have not integrated pixel masks or benchmarked segmentation or licensing
  for redistributed weights.

The current model combination was selected for integration and actual measured
behavior, not a head-to-head claim of superiority over these alternatives.
