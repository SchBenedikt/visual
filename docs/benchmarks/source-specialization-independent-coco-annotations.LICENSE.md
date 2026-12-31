# COCO 2017 annotation subset attribution

The accompanying `source-specialization-independent-coco-annotations.json`
contains the **exact** previously frozen 20-image COCO val2017 annotation
subset for source-specialization benchmarking (139 instance annotations;
no source photographs).

- Original dataset and annotations: COCO Consortium, COCO 2017,
  <https://cocodataset.org/>.
- Annotation license: [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/),
  according to the [COCO terms of use](https://cocodataset.org/dataset/termsofuse.htm).
- Change to upstream: subset to the frozen image IDs, with associated
  annotations, image metadata and categories; exact original archived subset
  byte representation retained.
- Selection: `source-specialization-independent-coco-selection.json`;
  selection SHA-256
  `d3eac33dd037b6e31c4cf8686f2231ffca56d68e26f0fc429ba422365b2f9d18`.
- Subset annotation SHA-256
  `7017ad78f51506b8289b0ee0a44227668882629661496a36b7de64839f3faea6`.
- Full source val2017 annotation SHA-256 recorded in the selection manifest
  as `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`.

Image metadata retains source URLs and each original image license identifier.
This does not relicense any original photograph. The data are historical
observed evaluation evidence and **must not** be re-used as an untouched test
set when tuning later detectors.
