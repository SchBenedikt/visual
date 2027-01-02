# COCO val2017 bounding-annotation subset

`annotations.json` retains only the selected training/validation/held-out image IDs,
dimensions, category metadata, and exact annotated bounding-box coordinates,
mask area and crowd flag. No source images, masks, personal library records or
model weights are included.

Original annotations: [COCO Consortium](https://cocodataset.org/),
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
The full annotation source is the [pinned public mirror revision](https://huggingface.co/datasets/merve/coco/blob/9e50abcdc1361852f34841af4939cbcd2d37c92f/annotations/instances_val2017.json),
SHA-256 `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`.
This subset remains under the same license. The `manifest.json` records the
exact subset hash and `selection.json` identifies the selected groups.
