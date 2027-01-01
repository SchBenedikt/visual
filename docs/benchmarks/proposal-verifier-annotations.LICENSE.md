# COCO val2017 bounding-annotation subset

`proposal-verifier-annotations.json` is derived from COCO val2017 instance
annotations by retaining the exact frozen selected held-out image IDs, image
dimensions, category IDs/names and annotated bounding boxes, mask areas and
crowd flags. No source photographs, masks or model weights are included.

Original annotation source: [COCO Consortium](https://cocodataset.org/),
licensed [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
The exact full annotation archive used is the
[pinned public mirror revision](https://huggingface.co/datasets/merve/coco/blob/9e50abcdc1361852f34841af4939cbcd2d37c92f/annotations/instances_val2017.json),
SHA-256 `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`.
The derived annotation subset retains the same CC BY 4.0 license. Its exact
SHA-256 and selection are recorded in `proposal-verifier-annotations-reference.json`.
