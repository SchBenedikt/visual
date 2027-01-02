"""Lazy local model providers; inference is serialized to bound model memory."""

import copy
import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass, replace

import numpy as np

from .media import frames, ocr
from .model_registry import DETECTORS, MODELS, verify
from .object_intelligence import (
    SEMANTIC_MARGIN,
    concept_labels,
    crop_indices,
    encode_mask,
    pixel_box,
    valid_box,
)
from .source_specialization import detect_owl_extended, specialize
from .taxonomy import CATEGORIES, VERSION, object_id, prompt
from .tiling import Tile, area, flag_competing_labels, fuse, remap, suppress_conflicts, tile_grid
from .vocabulary import (
    DEFAULT_PASSES,
    DISCOVERY,
    DISCOVERY_LIMIT,
    GROUPS,
    MAX_PASSES,
    canonical_label,
    prompts,
)

QUALITY = {"object": 0.45, "semantic": 0.50, "frames": 12, "context": True, "verify": True}
LEGACY_PROFILES = {"fast", "balanced", "accurate", "maximum", "automatic"}
EMBEDDING_VERSION = "siglip2:" + MODELS["semantic"][1]


@dataclass(frozen=True)
class Options:
    profile: str = "automatic"
    objects: bool = True
    scenes: bool = True
    embeddings: bool = True
    attributes: bool = True
    activities: bool = True
    events: bool = False
    ocr: bool = False
    tiling: str = "auto"
    tile_size: int | None = None
    tile_overlap: float = 0.2
    tile_budget: int | None = None
    object_threshold: float | None = None
    retain_preview: bool = False
    detector: str = "detector"
    custom_labels: tuple[str, ...] = ()
    extended_vocabulary: str = "auto"  # auto | off | required
    extended_budget: int | None = None
    extended_threshold: float | None = None
    detect_people: bool = True
    region_embeddings: bool = True
    generative: bool = True
    source_specialization: bool | None = None  # resolved internal job policy

    def __post_init__(self):
        if self.profile not in LEGACY_PROFILES:
            raise ValueError("Unknown profile")
        object.__setattr__(self, "profile", "automatic")
        if self.detector not in DETECTORS:
            raise ValueError("Unknown detector")
        if self.source_specialization is not None and type(self.source_specialization) is not bool:
            raise ValueError("Invalid internal specialization policy")
        if self.source_specialization and (
            not self.objects
            or self.extended_vocabulary == "off"
            or self.detector != "detector"
            or self.extended_threshold is not None
            or self.extended_budget is not None
        ):
            raise ValueError(
                "Source specialization requires the default primary and extended detector configuration"
            )
        if len(self.custom_labels) > 16 or any(
            not isinstance(label, str) or not 1 <= len(label.strip()) <= 80
            for label in self.custom_labels
        ):
            raise ValueError("Custom label limit exceeded")
        if self.extended_vocabulary not in {"auto", "off", "required"}:
            raise ValueError("Unknown extended vocabulary mode")
        if self.extended_budget is not None and not 1 <= self.extended_budget <= MAX_PASSES:
            raise ValueError("Extended vocabulary pass budget outside safety bounds")
        if self.extended_threshold is not None and not 0.1 <= self.extended_threshold <= 0.95:
            raise ValueError("Extended vocabulary threshold outside safety bounds")
        if self.custom_labels and not self.objects:
            raise ValueError("Custom labels require object detection")
        if self.tiling not in {"auto", "off", "on"}:
            raise ValueError("Unknown tiling mode")
        if self.tile_size is not None and not 128 <= self.tile_size <= 2048:
            raise ValueError("Tile size outside safety bounds")
        if self.tile_budget is not None and not 1 <= self.tile_budget <= 16:
            raise ValueError("Tile budget outside safety bounds")
        if not 0 <= self.tile_overlap <= 0.5 or (
            self.object_threshold is not None and not 0.05 <= self.object_threshold <= 0.99
        ):
            raise ValueError("Threshold outside safety bounds")
        if not any(
            (
                self.objects,
                self.scenes,
                self.embeddings,
                self.attributes,
                self.activities,
                self.events,
                self.ocr,
            )
        ):
            raise ValueError("At least one capability required")

    def pipeline(self):
        value = {"options": asdict(self), "taxonomy": VERSION, "models": MODELS, "pipeline": 8}
        # OCR behavior changed independently; don't invalidate non-OCR media
        # or reuse the earlier global-only OCR result for an OCR-enabled job.
        if self.ocr:
            value["ocr_pipeline"] = 2
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def resolve_specialization(root, options):
    """Freeze automatic installed source policy; existing jobs remain fixed."""
    if options.source_specialization is not None:
        return options
    from pathlib import Path

    owl = Path(root) / MODELS["open_vocabulary_owl"][0].split("/")[-1] / "visual-manifest.json"
    dino = Path(root) / MODELS["open_vocabulary"][0].split("/")[-1] / "visual-manifest.json"
    active = bool(
        options.objects
        and options.extended_vocabulary != "off"
        and options.detector == "detector"
        and options.extended_threshold is None
        and options.extended_budget is None
        and owl.is_file()
        and dino.is_file()
    )
    return replace(options, source_specialization=active)


def unit(vector):
    v = np.asarray(vector, dtype=np.float32).reshape(-1)
    if not np.isfinite(v).all() or not (norm := float(np.linalg.norm(v))) > 0:
        raise ValueError("Invalid vector")
    return v / norm


class Engine:
    def __init__(self, settings):
        self.settings = settings
        self.lock = threading.RLock()
        self.models = {}
        self.device = None
        self.category_bank = {}

    def _runtime(self):
        import torch

        if self.device is None:
            torch.set_num_threads(self.settings.threads)
            self.device = self.settings.device
            if self.device == "auto":
                self.device = (
                    "cuda"
                    if torch.cuda.is_available()
                    else "mps"
                    if torch.backends.mps.is_available()
                    else "cpu"
                )
            if (
                self.device == "cuda"
                and not torch.cuda.is_available()
                or self.device == "mps"
                and not torch.backends.mps.is_available()
            ):
                raise RuntimeError("Configured accelerator unavailable")
        return torch

    def _model(self, key):
        if key not in self.models:
            self._runtime()
            from transformers import (
                AutoImageProcessor,
                AutoModel,
                AutoModelForObjectDetection,
                AutoModelForZeroShotObjectDetection,
                AutoProcessor,
                RTDetrForObjectDetection,
            )

            path = verify(self.settings.models, key)
            common = {"local_files_only": True, "trust_remote_code": False}
            if key in DETECTORS:
                for old in DETECTORS:
                    if old != key:
                        self.models.pop(old, None)
                proc = AutoImageProcessor.from_pretrained(path, use_fast=False, **common)
                cls = (
                    RTDetrForObjectDetection
                    if key != "detector_v2"
                    else AutoModelForObjectDetection
                )
                model = cls.from_pretrained(path, use_safetensors=True, **common)
            elif key == "segmentation":
                from transformers import Sam2Model, Sam2Processor

                proc = Sam2Processor.from_pretrained(path, **common)
                model = Sam2Model.from_pretrained(path, use_safetensors=True, **common)
            elif key == "generative":
                from transformers import Florence2ForConditionalGeneration

                proc = AutoProcessor.from_pretrained(path, **common)
                model = Florence2ForConditionalGeneration.from_pretrained(
                    path, use_safetensors=True, **common
                )
            elif key == "open_vocabulary_owl":
                from transformers import Owlv2ForObjectDetection, Owlv2Processor

                proc = Owlv2Processor.from_pretrained(path, **common)
                model = Owlv2ForObjectDetection.from_pretrained(
                    path, use_safetensors=True, **common
                )
            elif key == "open_vocabulary":
                proc = AutoProcessor.from_pretrained(path, **common)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    path, use_safetensors=True, **common
                )
            else:
                proc = AutoProcessor.from_pretrained(path, use_fast=False, **common)
                model = AutoModel.from_pretrained(path, use_safetensors=True, **common)
            self.models[key] = (model.eval().to(self.device), proc)
        return self.models[key]

    def _text_features(self, texts):
        torch = self._runtime()
        model, proc = self._model("semantic")
        inputs = proc(
            text=texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        )
        with torch.inference_mode():
            z = model.get_text_features(**{k: v.to(self.device) for k, v in inputs.items()})
            if hasattr(z, "pooler_output"):
                z = z.pooler_output
        return torch.nn.functional.normalize(z, dim=-1)

    def text_embedding(self, text):
        with self.lock:
            from .taxonomy import normalize_query

            normalized = normalize_query(text)
            return unit(self._text_features([normalized])[0].cpu().numpy())

    def _image(self, image):
        return self._images([image])

    def _images(self, images):
        torch = self._runtime()
        model, proc = self._model("semantic")
        inputs = proc(images=images, return_tensors="pt")
        with torch.inference_mode():
            z = model.get_image_features(**{k: v.to(self.device) for k, v in inputs.items()})
            if hasattr(z, "pooler_output"):
                z = z.pooler_output
        return torch.nn.functional.normalize(z, dim=-1)

    def model_present(self, key):
        return (
            self.settings.models / MODELS[key][0].split("/")[-1] / "visual-manifest.json"
        ).is_file()

    def generate_proposals(self, image):
        """Native Florence OD concepts; boxes are hypotheses pending independent grounding."""
        torch = self._runtime()
        model, proc = self._model("generative")
        task = "<OD>"
        inputs = proc(images=image, text=task, return_tensors="pt")
        with torch.inference_mode():
            tokens = model.generate(
                **{k: v.to(self.device) for k, v in inputs.items()},
                max_new_tokens=192,
                num_beams=1,
                do_sample=False,
            )
        raw = proc.batch_decode(tokens, skip_special_tokens=False)[0]
        result = proc.post_process_generation(raw, task=task, image_size=image.size).get(task, {})
        labels = result.get("labels", [])
        allowed = concept_labels(labels)
        proposals = []
        for label, box in zip(labels[:32], result.get("bboxes", [])[:32]):
            selected = concept_labels([label])
            if not selected:
                continue
            category, name = next(iter(selected.items()))
            coords = np.clip(
                np.asarray(box) / [image.width, image.height, image.width, image.height], 0, 1
            ).tolist()
            if category in allowed and valid_box(coords):
                proposals.append({"category": category, "label": name, "box": coords})
        return {
            "text": ", ".join(allowed.values()),
            "proposals": proposals,
            "model": MODELS["generative"][0],
            "revision": MODELS["generative"][1],
        }

    def corroborate_generated(self, image, rows, generated, options):
        from .tiling import overlap

        def agrees(row, proposal):
            if row["category"] != proposal["category"]:
                return False
            a, b = row["box"], proposal["box"]
            common = overlap(a, b)
            return common / max(area(a) + area(b) - common, 1e-12) >= 0.35

        # RT-DETR or a prior DINO box is already independent grounding. Do not
        # require a third detector to repeat an existing valid match.
        rows = [dict(row) for row in rows]
        for row in rows:
            if row.get("box") and any(agrees(row, p) for p in generated["proposals"]):
                row["supporting_models"] = list(
                    dict.fromkeys(
                        [*row.get("supporting_models", [row["model"]]), MODELS["generative"][0]]
                    )
                )
        group = {
            p["category"]: (p["label"],)
            for p in generated["proposals"]
            if not any(r.get("box") and agrees(r, p) for r in rows)
        }
        if not group or not self.extended_model_present() or options.extended_vocabulary == "off":
            return rows, 0
        grounded = self.detect_custom(
            image, prompts(group), max(0.35, options.extended_threshold or 0.30)
        )
        accepted = []
        for row in grounded:
            cat = canonical_label(row["label"], group)
            if cat is None:
                continue
            a = row["box"]
            for proposal in generated["proposals"]:
                if proposal["category"] != cat:
                    continue
                b = proposal["box"]
                common = overlap(a, b)
                if common / max(area(a) + area(b) - common, 1e-12) >= 0.35:
                    accepted.append(
                        dict(
                            row,
                            category=cat,
                            source="florence_grounded",
                            supporting_models=[row["model"], MODELS["generative"][0]],
                        )
                    )
                    break
        return flag_competing_labels(fuse(rows + accepted)), 1

    def assess_crops(self, image, rows):
        """Independent SigLIP crop contrast; no score inflation or automatic deletion."""
        torch = self._runtime()
        indexes = crop_indices(rows)
        for row in rows:
            if row.get("box"):
                models = set(row.get("supporting_models", [row.get("model")])) - {None}
                row["evidence_level"] = "cross_detector" if len(models) >= 2 else "not_assessed"
        if not indexes:
            return []
        # Known candidate labels plus broad contrast alternatives and explicit background distractors.
        labels = {
            key: item["en"]
            for key, item in CATEGORIES.items()
            if key.startswith("object.") and not key.startswith("object.custom.")
        }
        for i in indexes:
            cat = rows[i]["category"]
            labels.setdefault(cat, rows[i].get("label", cat.rsplit(".", 1)[-1].replace("_", " ")))
        labels.update(
            {
                "background.texture": "background texture",
                "background.pattern": "abstract pattern",
                "background.blank": "blank background",
            }
        )
        keys = tuple(labels)
        cachekey = ("crop_contrast", *[(k, labels[k]) for k in keys])
        if cachekey in self.category_bank:
            bank = self.category_bank[cachekey]
        else:
            bank = torch.cat(
                [
                    self._text_features(
                        ["a close-up photo of " + labels[k] + "." for k in keys[i : i + 32]]
                    )
                    for i in range(0, len(keys), 32)
                ]
            )
            # Bound dynamic vocabulary cache growth.
            if (
                not any(k.startswith("object.custom.") for k in keys)
                and len(self.category_bank) < 12
            ):
                self.category_bank[cachekey] = bank
        vectors = []
        for start in range(0, len(indexes), 8):
            batch = indexes[start : start + 8]
            crops = [image.crop(pixel_box(rows[i]["box"], *image.size)) for i in batch]
            try:
                z = self._images(crops)
                scores = (z @ bank.T).cpu().numpy()
                for n, i in enumerate(batch):
                    row = rows[i]
                    pos = keys.index(row["category"])
                    sim = float(scores[n, pos])
                    # Equivalent literal names are not contradictory alternatives.
                    other = max(
                        (j for j, k in enumerate(keys) if labels[k] != labels[row["category"]]),
                        key=lambda j: scores[n, j],
                    )
                    margin = sim - float(scores[n, other])
                    alternative = keys[other]
                    row["crop_evidence"] = {
                        "model": MODELS["semantic"][0],
                        "revision": MODELS["semantic"][1],
                        "similarity": sim,
                        "raw_similarity_margin": margin,
                        "top_alternative": alternative,
                    }
                    if row["evidence_level"] == "cross_detector" and margin <= -0.08:
                        # Independent evidence disagrees strongly; retain raw box
                        # but do not promote it in the default supported view.
                        row["evidence_level"] = "candidate"
                    elif row["evidence_level"] != "cross_detector":
                        row["evidence_level"] = (
                            "crop_supported"
                            if margin >= SEMANTIC_MARGIN
                            else "contradicted"
                            if margin <= -0.08
                            else "candidate"
                        )
                    vectors.append((i, unit(z[n].cpu().numpy())))
            finally:
                for crop in crops:
                    crop.close()
        return vectors

    def segment(self, image, box):
        """SAM 2.1 mask prompted by actual selected box; input is bounded preview."""
        with self.lock:
            torch = self._runtime()
            model, proc = self._model("segmentation")
            if image.width * image.height > 1024 * 1024:
                raise ValueError("Segmentation input exceeds pixel limit")
            inp = proc(
                images=image, input_boxes=[[list(pixel_box(box, *image.size))]], return_tensors="pt"
            )
            with torch.inference_mode():
                output = model(**{k: v.to(self.device) for k, v in inp.items()})
            masks = proc.post_process_masks(output.pred_masks.cpu(), inp["original_sizes"])[0]
            scores = output.iou_scores.cpu()[0, 0]
            index = int(scores.argmax())
            mask = masks[0, index].numpy() > 0
            # No invented outline and no semantic confirmation from mask quality.
            if not mask.any():
                raise ValueError("Model returned an empty mask")
            return {
                **encode_mask(mask),
                "source": "retained_preview",
                "model": MODELS["segmentation"][0],
                "revision": MODELS["segmentation"][1],
                "quality": float(scores[index]),
            }

    def _detect(self, image, threshold, detector="detector"):
        torch = self._runtime()
        model, proc = self._model(detector)
        inputs = proc(images=image, return_tensors="pt")
        with torch.inference_mode():
            out = model(**{k: v.to(self.device) for k, v in inputs.items()})
        result = proc.post_process_object_detection(
            out, threshold=threshold, target_sizes=[(image.height, image.width)]
        )[0]
        rows = []
        for score, label, box in zip(result["scores"], result["labels"], result["boxes"]):
            category = object_id(model.config.id2label[int(label)])
            coords = np.clip(
                box.cpu().numpy() / [image.width, image.height, image.width, image.height], 0, 1
            ).tolist()
            if coords[2] <= coords[0] or coords[3] <= coords[1]:
                continue
            rows.append(
                {
                    "kind": "object",
                    "category": category,
                    "score": float(score),
                    "box": coords,
                    "model": MODELS[detector][0],
                    "revision": MODELS[detector][1],
                    "uncertain": float(score) < 0.75,
                    "score_type": "detector_score",
                }
            )
        return rows

    def _primary_detections(self, image, options, report_pass=None):
        """Localized primary evidence. The deployed detector and thresholds are unchanged."""
        profile = QUALITY
        threshold = (
            profile["object"] if options.object_threshold is None else options.object_threshold
        )
        rows = [dict(r, source="global") for r in self._detect(image, threshold, options.detector)]
        completed_passes = 1
        if report_pass:
            report_pass(completed_passes)
        # Generic person rectangles can guide accessory crops without producing
        # person output or performing any face detection/identification.
        people_regions = [r["box"] for r in rows if r["category"] == "object.other.person"]
        if not options.detect_people:
            rows = [r for r in rows if r["category"] != "object.other.person"]
        global_count = len(rows)
        long_side = max(image.size)
        small_or_uncertain = not rows or any(
            r["uncertain"] or (r["box"][2] - r["box"][0]) * (r["box"][3] - r["box"][1]) < 0.01
            for r in rows
        )
        # Always inspect high-resolution detail; additionally escalate medium
        # images when boxes are small/uncertain or no primary objects were found.
        auto = long_side >= 900 or (long_side >= 480 and small_or_uncertain)
        tiles = []
        if options.tiling == "on" or (options.tiling == "auto" and auto):
            size = options.tile_size or 384
            budget = options.tile_budget or (9 if small_or_uncertain else 4)
            tiles = tile_grid(*image.size, size, options.tile_overlap, budget)
        for tile in tiles:
            with image.crop(tile.bounds()) as crop:
                rows.extend(
                    remap(row, tile, *image.size)
                    for row in self._detect(crop, threshold, options.detector)
                    if options.detect_people or row["category"] != "object.other.person"
                )
            completed_passes += 1
            if report_pass:
                report_pass(completed_passes)
        return (
            fuse(rows) if tiles else rows,
            people_regions,
            {
                "global_detections": global_count,
                "pre_merge": len(rows),
                "tiles": [t.normalized(*image.size) for t in tiles],
                "passes": completed_passes,
            },
        )

    def detect_multiscale(self, image, options, dynamic=None, report_pass=None):
        """Global and detail localization followed by the shared hybrid pipeline."""
        threshold = (
            QUALITY["object"] if options.object_threshold is None else options.object_threshold
        )
        merged, people_regions, primary = self._primary_detections(image, options, report_pass)
        completed_passes = primary["passes"]
        custom = (
            self.detect_custom(image, options.custom_labels, threshold)
            if options.custom_labels
            else []
        )
        if options.custom_labels:
            completed_passes += 1
            if report_pass:
                report_pass(completed_passes)
        # Preserve the identical primary branch (including nested provenance)
        # for independent OWLv2 fusion; never re-fuse selected closed output.
        alternative_primary = copy.deepcopy(merged) if options.source_specialization else None
        extended, extended_metadata = self.detect_extended(
            image,
            options,
            dynamic=dynamic,
            people_regions=people_regions,
            report_pass=(lambda n: report_pass(completed_passes + n)) if report_pass else None,
        )
        # Curated synonyms have a shared stable category ID. Never merge
        # different classes (e.g. tree and foliage, mural and brick wall).
        merged += extended
        if extended:
            merged = fuse(merged)
        merged, suppressed = suppress_conflicts(merged)
        merged += custom
        merged = flag_competing_labels(merged)
        alternative = None
        owl_meta = None
        owl_extra_seconds = 0.0
        if alternative_primary is not None:
            started_owl = time.perf_counter()
            offset = completed_passes + extended_metadata["passes"]
            owl_rows, owl_meta = detect_owl_extended(
                self,
                image,
                options,
                dynamic,
                people_regions,
                (lambda n: report_pass(offset + n)) if report_pass else None,
            )
            alternative = alternative_primary + owl_rows
            if owl_rows:
                alternative = fuse(alternative)
            alternative, _ = suppress_conflicts(alternative)
            alternative += copy.deepcopy(custom)
            alternative = flag_competing_labels(alternative)
            owl_extra_seconds = time.perf_counter() - started_owl
        return merged, {
            "_specialized_rows": alternative,
            "_owl_metadata": owl_meta,
            "_owl_extra_seconds": owl_extra_seconds,
            "global_detections": primary["global_detections"],
            "pre_merge": primary["pre_merge"],
            "post_merge": len(merged),
            "tiles": primary["tiles"],
            **({"admission": primary["admission"]} if "admission" in primary else {}),
            "detector_passes": completed_passes
            + extended_metadata["passes"]
            + (owl_meta["passes"] if owl_meta else 0),
            "custom_detections": len(custom),
            "suppressed_conflicts": suppressed,
            "extended_vocabulary": extended_metadata,
        }

    def extended_model_present(self):
        path = self.settings.models / MODELS["open_vocabulary"][0].split("/")[-1]
        return (path / "visual-manifest.json").is_file()

    def discover_concepts(self, image_features):
        """Rank a broad local concept bank; only grounding can add object boxes."""
        torch = self._runtime()
        model, _ = self._model("semantic")
        keys = tuple(DISCOVERY)
        if keys not in self.category_bank:
            self.category_bank[keys] = torch.cat(
                [
                    self._text_features([prompt(k) for k in keys[i : i + 32]])
                    for i in range(0, len(keys), 32)
                ],
                dim=0,
            )
        with torch.inference_mode():
            scores = torch.sigmoid(
                image_features @ self.category_bank[keys].T * model.logit_scale.exp()
                + model.logit_bias
            )[0]
        ranked = sorted(zip(keys, scores.cpu().tolist()), key=lambda pair: pair[1], reverse=True)
        # SigLIP sigmoid values can be extremely small even for clearly visible
        # content; ranking is used solely to propose concepts, never to assert
        # their presence. The independent localization pass must still fire.
        return [
            {"category": key, "raw_score": score}
            for key, score in ranked[:DISCOVERY_LIMIT]
            if np.isfinite(score)
        ]

    def detect_extended(self, image, options, dynamic=None, people_regions=(), report_pass=None):
        budget = options.extended_budget or DEFAULT_PASSES
        meta = {
            "mode": options.extended_vocabulary,
            "budget": budget,
            "passes": 0,
            "groups": [],
            "status": "disabled",
            "warnings": [],
        }
        if options.extended_vocabulary == "off" or not budget:
            return [], meta
        if not self.extended_model_present():
            if options.extended_vocabulary == "required":
                raise RuntimeError(
                    "Extended vocabulary model missing; run visual download-models --model open_vocabulary"
                )
            meta["status"] = "missing_model"
            meta["warnings"].append(
                "Extended vocabulary unavailable. Install with visual download-models --model open_vocabulary and resubmit."
            )
            return [], meta
        # Invalid or incompatible installed weights are not silently ignored.
        threshold = options.extended_threshold if options.extended_threshold is not None else 0.30
        meta["status"] = "applied"
        meta["threshold"] = threshold
        meta["discovery_candidates"] = dynamic or []
        meta["discovery_method"] = "SigLIP concept retrieval; grounding required"
        rows = []

        def run(img, name, group, tile=None, minimum=None):
            meta["passes"] += 1
            if name not in meta["groups"]:
                meta["groups"].append(name)
            for row in self.detect_custom(
                img, prompts(group), threshold if minimum is None else max(threshold, minimum)
            ):
                category = canonical_label(row["label"], group)
                if category is None:
                    continue
                # A nearly whole-frame generic "painting" is a frequent
                # ambiguous candidate; keep only more localized painting boxes.
                # Whole-image art remains eligible for semantic retrieval.
                box = row["box"]
                if (
                    category == "object.art.painting"
                    and (box[2] - box[0]) * (box[3] - box[1]) > 0.9
                ):
                    continue
                row = dict(row, category=category, vocabulary_group=name)
                if tile is not None:
                    row = remap(row, tile, *image.size)
                    row["source"] = "open_vocabulary_tile"
                rows.append(row)
            if report_pass:
                report_pass(meta["passes"])

        # Always test the concrete foundational groups within the budget.
        # Reserve a pass for image-conditioned proposals and a focused
        # accessory pass: long mixed prompts can miss small sunglasses.
        focused = {
            k: v
            for k, v in GROUPS[1][1].items()
            if k.endswith((".headphones", ".sunglasses", ".eyeglasses"))
        }
        for name, group in GROUPS[: min(budget, len(GROUPS))]:
            run(image, name, group)
        if dynamic and meta["passes"] < budget:
            group = {
                r["category"]: DISCOVERY[r["category"]]
                for r in dynamic
                if r["category"] in DISCOVERY
            }
            if group:
                run(image, "image_conditioned", group)
        if meta["passes"] < budget:
            run(image, "wearables_focus", focused)
        remaining = budget - meta["passes"]
        if remaining > 0 and people_regions and options.tiling != "off":
            # Focus on the upper part of the largest ordinary person box to
            # detect wearables. No face detector, landmarks or identity model.
            # Reserve budget for full-coverage tiles where possible.
            box = max(people_regions, key=area)
            if area(box) >= 0.02:
                x1, y1, x2, y2 = box
                width, height = image.size
                pad_x = max(0.035, (x2 - x1) * 0.15)
                pad_y = max(0.035, (y2 - y1) * 0.12)
                tile = Tile(
                    max(0, int((x1 - pad_x) * width)),
                    max(0, int((y1 - pad_y) * height)),
                    min(width, int((x2 + pad_x) * width)),
                    min(height, int((y1 + (y2 - y1) * 0.52 + pad_y) * height)),
                )
                if tile.right - tile.left >= 128 and tile.bottom - tile.top >= 128:
                    with image.crop(tile.bounds()) as crop:
                        # Mixed near-synonym prompts sometimes produce ambiguous
                        # "eyeglasses sunglasses" labels or misclassify eyewear
                        # as a headset. A single specific query avoids that
                        # observed failure. Higher local floor limits weak hits.
                        run(
                            crop,
                            "eyewear_region",
                            {"object.accessory.sunglasses": focused["object.accessory.sunglasses"]},
                            tile,
                            minimum=0.40,
                        )
        remaining = budget - meta["passes"]
        if remaining > 1 and max(image.size) >= 800 and options.tiling != "off":
            for tile in tile_grid(*image.size, 512, options.tile_overlap, min(remaining, 6)):
                with image.crop(tile.bounds()) as crop:
                    run(crop, "wearables_focus", focused, tile)
        meta["detections"] = len(rows)
        return rows, meta

    def detect_custom(self, image, labels, threshold):
        """Optional pinned open-vocabulary detector. All predictions uncertain."""
        import re

        torch = self._runtime()
        model, proc = self._model("open_vocabulary")
        text = ". ".join(label.strip().rstrip(".").lower() for label in labels) + "."
        inputs = proc(images=image, text=text, return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**{k: v.to(self.device) for k, v in inputs.items()})
        result = proc.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=threshold,
            text_threshold=0.25,
            target_sizes=[(image.height, image.width)],
        )[0]
        rows = []
        for score, label, box in zip(result["scores"], result["text_labels"], result["boxes"]):
            normalized = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:48]
            if not normalized:
                normalized = hashlib.sha256(label.encode()).hexdigest()[:12]
            coords = np.clip(
                box.cpu().numpy() / [image.width, image.height, image.width, image.height], 0, 1
            ).tolist()
            if coords[2] <= coords[0] or coords[3] <= coords[1]:
                continue
            rows.append(
                {
                    "kind": "object",
                    "category": "object.custom." + normalized,
                    "label": label,
                    "box": coords,
                    "score": float(score),
                    "uncertain": True,
                    "score_type": "open_vocabulary_raw_score",
                    "source": "open_vocabulary",
                    "model": MODELS["open_vocabulary"][0],
                    "revision": MODELS["open_vocabulary"][1],
                }
            )
        return rows

    def analyze_image(self, image, options):
        with self.lock:
            return self._analyze_image(image, options)[:3]

    def _analyze_image(
        self, image, options, report_stage=None, region_sink=None, baseline_sink=None
    ):
        options = resolve_specialization(self.settings.models, options)
        if options.source_specialization and (
            not self.extended_model_present() or not self.model_present("open_vocabulary_owl")
        ):
            raise RuntimeError(
                "Frozen source specialization requires both pinned open-vocabulary models"
            )
        profile = QUALITY
        import time

        if report_stage:
            report_stage("discovery")
        started = time.perf_counter()
        z = None
        dynamic = []
        if (
            options.objects
            and options.extended_vocabulary != "off"
            and self.extended_model_present()
        ):
            z = self._image(image)
            dynamic = self.discover_concepts(z)
        discovery_seconds = time.perf_counter() - started
        if report_stage:
            report_stage("detection", 0)
        started = time.perf_counter()
        rows, detail = (
            self.detect_multiscale(
                image,
                options,
                dynamic=dynamic,
                report_pass=(lambda n: report_stage("detection", n)) if report_stage else None,
            )
            if options.objects
            else ([], {})
        )
        alternative = detail.pop("_specialized_rows", None)
        owl_meta = detail.pop("_owl_metadata", None)
        owl_extra_seconds = detail.pop("_owl_extra_seconds", 0.0)
        detail["discovery_seconds"] = discovery_seconds
        detail["detector_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        if options.objects and options.generative and self.model_present("generative"):
            if report_stage:
                report_stage("generative", detail.get("detector_passes", 0))
            generated = self.generate_proposals(image)
            rows, passes = self.corroborate_generated(image, rows, generated, options)
            if alternative is not None:
                start_alternative = time.perf_counter()
                alternative, extra_passes = self.corroborate_generated(
                    image, alternative, generated, options
                )
                owl_extra_seconds += time.perf_counter() - start_alternative
                passes += extra_passes
            detail["generative"] = generated
            detail["detector_passes"] += passes
        else:
            detail["generative_status"] = "disabled" if not options.generative else "missing_model"
        detail["generative_seconds"] = time.perf_counter() - started
        if options.objects:
            if report_stage:
                report_stage("object_evidence", detail.get("detector_passes", 0))
            started = time.perf_counter()
            vectors = self.assess_crops(image, rows)
            examined = len(vectors)
            if baseline_sink is not None:
                # Trusted benchmark only: exact actual localized baseline
                # rows, before any alternate branch selection. Not stored/API.
                baseline_sink.extend(copy.deepcopy(rows))
            if alternative is not None:
                start_alternative = time.perf_counter()
                # Preserve the exact prior crop evidence/embedding budget of
                # closed rows, and assess the independent broad branch with its
                # own bounded crop budget. Remap selected indexes before storage.
                alternative_vectors = self.assess_crops(image, alternative)
                examined += len(alternative_vectors)
                rows, vectors, specialized = specialize(
                    rows, alternative, vectors, alternative_vectors
                )
                owl_extra_seconds += time.perf_counter() - start_alternative
                specialized["owl"] = owl_meta
                specialized["extra_stage_seconds"] = owl_extra_seconds
                detail["source_specialization"] = specialized
            else:
                detail["source_specialization"] = {
                    "status": "disabled"
                    if options.extended_vocabulary == "off"
                    else "baseline_fallback",
                    "reason": "OWL source is not enabled for this job",
                }
            if region_sink is not None and options.region_embeddings and options.embeddings:
                region_sink.extend(vectors)
            detail["region_assessment_seconds"] = time.perf_counter() - started
            detail["region_assessed"] = examined
        if options.attributes:
            brick = [
                r
                for r in rows
                if r["category"] in {"object.structure.brick_wall", "object.structure.brick"}
            ]
            if brick:
                evidence = max(brick, key=lambda r: r["score"])
                rows.append(
                    {
                        "kind": "material",
                        "category": "material.surface.brick",
                        "box": None,
                        "score": evidence["score"],
                        "uncertain": True,
                        "score_type": evidence["score_type"],
                        "source": "grounded_material_hypothesis",
                        "evidence_category": evidence["category"],
                        "model": evidence["model"],
                        "revision": evidence["revision"],
                    }
                )
        if report_stage:
            report_stage("semantics")
        started = time.perf_counter()
        kinds = []
        if options.scenes:
            kinds.append("scene")
        if options.attributes:
            kinds.extend(("attribute", "material"))
        if options.activities and profile["context"]:
            kinds.append("activity")
        if options.events and profile["context"]:
            kinds.append("event")
        if options.objects:
            kinds.append("object.extra")
        keys = tuple(k for k in CATEGORIES if any(k.startswith(x + ".") for x in kinds))
        vector = None
        if options.embeddings or keys:
            torch = self._runtime()
            model, _ = self._model("semantic")
            if z is None:
                z = self._image(image)
            vector = unit(z[0].cpu().numpy()) if options.embeddings else None
            if keys:
                if keys not in self.category_bank:
                    parts = [
                        self._text_features([prompt(k) for k in keys[i : i + 32]])
                        for i in range(0, len(keys), 32)
                    ]
                    self.category_bank[keys] = torch.cat(parts, dim=0)
                bank = self.category_bank[keys]
                with torch.inference_mode():
                    scores = torch.sigmoid(z @ bank.T * model.logit_scale.exp() + model.logit_bias)[
                        0
                    ]
                    if profile["verify"] and bool(
                        ((scores > profile["semantic"] - 0.15) & (scores < 0.85)).any()
                    ):
                        # Independent transform consistency, not a second model or calibration.
                        from PIL import ImageOps

                        zz = self._image(ImageOps.mirror(image))
                        again = torch.sigmoid(
                            zz @ bank.T * model.logit_scale.exp() + model.logit_bias
                        )[0]
                        scores = torch.minimum(scores, again)
                raw = scores.cpu().numpy()
                if options.scenes:
                    scene_indices = [i for i, k in enumerate(keys) if k.startswith("scene.")]
                    scene_raw = np.clip(raw[scene_indices], 1e-12, 1 - 1e-7)
                    logits = np.log(scene_raw / (1 - scene_raw))
                    order = np.argsort(logits)[::-1]
                    relative = np.exp(logits - np.max(logits))
                    relative /= relative.sum()
                    margin = float(logits[order[0]] - logits[order[1]]) if len(order) > 1 else 0.0
                    for rank, i in enumerate(order[:3]):
                        # Report alternatives as uncertain, not as confirmed co-occurring scenes.
                        if rank and logits[order[0]] - logits[i] > 2.0:
                            break
                        rows.append(
                            {
                                "kind": "scene",
                                "category": keys[scene_indices[i]],
                                "score": float(relative[i]),
                                "raw_score": float(scene_raw[i]),
                                "rank": rank + 1,
                                "score_type": "relative_taxonomy_softmax",
                                "margin": margin if rank == 0 else None,
                                "box": None,
                                "model": MODELS["semantic"][0],
                                "revision": MODELS["semantic"][1],
                                "uncertain": bool(rank != 0 or margin < 1.5 or scene_raw[i] < 1e-5),
                            }
                        )
                # Material retrieval ranks alternatives even when uncalibrated
                # absolute scores are low. Keep them separately as hypotheses,
                # and never override evidence from a grounded candidate.
                if options.attributes:
                    material_idx = sorted(
                        (i for i, k in enumerate(keys) if k.startswith("material.")),
                        key=lambda i: raw[i],
                        reverse=True,
                    )[:2]
                    material_existing = {r["category"] for r in rows if r["kind"] == "material"}
                    for rank, i in enumerate(material_idx, 1):
                        if keys[i] not in material_existing and raw[i] >= 1e-6:
                            rows.append(
                                {
                                    "kind": "material",
                                    "category": keys[i],
                                    "score": float(raw[i]),
                                    "box": None,
                                    "rank": rank,
                                    "uncertain": True,
                                    "source": "image_material_retrieval",
                                    "model": MODELS["semantic"][0],
                                    "revision": MODELS["semantic"][1],
                                    "score_type": "raw_sigmoid",
                                }
                            )
                for k, s in zip(keys, raw.tolist()):
                    if not k.startswith(("scene.", "material.")) and s >= profile["semantic"]:
                        kind = k.split(".")[0]
                        # Open-vocabulary image labels do not imply localization.
                        if kind == "object":
                            kind = "tag"
                        rows.append(
                            {
                                "kind": kind,
                                "category": k,
                                "score": s,
                                "box": None,
                                "model": MODELS["semantic"][0],
                                "revision": MODELS["semantic"][1],
                                "uncertain": s < 0.85 or kind in {"event", "activity", "material"},
                                "score_type": "raw_sigmoid",
                            }
                        )
        detail["semantic_seconds"] = time.perf_counter() - started
        if report_stage and options.ocr:
            report_stage("ocr")
        started = time.perf_counter()
        text = ocr(image.copy(), self.settings.ocr_languages) if options.ocr else None
        detail["ocr_seconds"] = time.perf_counter() - started
        detail["size"] = list(image.size)
        return rows, vector, text, detail

    def evaluate_paired_image(self, image, options):
        """Trusted benchmark: compare actual baseline and new branch on one shared input.

        Only localized baseline predictions are returned; this is never an API or
        persisted extra data path. Extra stage time is measured, not inferred FPS.
        """
        options = resolve_specialization(self.settings.models, options)
        if not options.source_specialization:
            raise ValueError("Paired evaluation requires installed source specialization")
        baseline = []
        started = time.perf_counter()
        with self.lock:
            rows, _, _, detail = self._analyze_image(image, options, baseline_sink=baseline)
        return baseline, rows, detail, time.perf_counter() - started

    def analyze_live(self, image, options):
        with self.lock:
            rows, _, text, detail = self._analyze_image(image, options)
        return {"predictions": rows, "ocr": text, "analysis": detail}

    def analyze_with_progress(self, path, suffix, options, progress):
        return self.analyze(path, suffix, options, progress=progress)

    def analyze(self, path, suffix, options, progress=None):
        options = resolve_specialization(self.settings.models, options)
        rows = []
        vectors = []
        texts = []
        timestamps = []
        details = []
        preview = None
        regions = []
        planned = None

        def stage(name, passes=None):
            if progress:
                progress(name, len(timestamps), planned, passes)

        def plan(count):
            nonlocal planned
            planned = count
            stage("decoding")

        stage("decoding")
        for t, img in frames(path, suffix, self.settings, QUALITY["frames"], on_plan=plan):
            with self.lock:
                frame_regions = []
                predictions, v, text, detail = self._analyze_image(
                    img, options, report_stage=stage, region_sink=frame_regions
                )
                regions.extend((len(rows) + i, v) for i, v in frame_regions)
            details.append(dict(detail, timestamp=t))
            if options.retain_preview and preview is None:
                from .media import thumbnail_jpeg

                preview = thumbnail_jpeg(img)
            rows.extend(dict(r, timestamp=t) for r in predictions)
            if v is not None:
                vectors.append(v)
            if text is not None:
                texts.append(dict(text, timestamp=t))
            timestamps.append(t)
            stage("decoding")
        stage("finalizing")
        return {
            "predictions": rows,
            "ocr": texts,
            "frames": timestamps,
            "embedding": unit(np.mean(vectors, axis=0)) if vectors else None,
            "embedding_version": EMBEDDING_VERSION if vectors else None,
            "analysis": {"profile": options.profile, "frames": details},
            "preview": preview,
            "regions": regions,
        }

    def status(self):
        return {
            "device": self.device or "not_loaded",
            "source_specialization": {
                "available": resolve_specialization(
                    self.settings.models, Options()
                ).source_specialization,
                "closed_source": "baseline RT-DETR/DINO",
                "broad_source": MODELS["open_vocabulary_owl"][0],
                "novel_closed_enabled": False,
            },
            "object_intelligence": {
                "generative_available": self.model_present("generative"),
                "segmentation_available": self.model_present("segmentation"),
                "crop_evidence": True,
            },
            "loaded": list(self.models),
            "extended_vocabulary": {
                "available": self.extended_model_present(),
                "default_pass_budget": DEFAULT_PASSES,
                "max_passes_per_frame": MAX_PASSES,
                "model": MODELS["open_vocabulary"][0],
                "face_identity": False,
            },
            "models": {
                k: {
                    "id": v[0],
                    "revision": v[1],
                    "manifest_present": (
                        self.settings.models / v[0].split("/")[-1] / "visual-manifest.json"
                    ).is_file(),
                }
                for k, v in MODELS.items()
            },
        }
