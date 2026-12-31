"""Lazy local model providers; inference is serialized to bound model memory."""

import hashlib
import json
import threading
from dataclasses import asdict, dataclass

import numpy as np

from .media import frames, ocr
from .model_registry import DETECTORS, MODELS, verify
from .taxonomy import CATEGORIES, VERSION, object_id, prompt
from .tiling import fuse, remap, tile_grid

PROFILES = {
    "fast": {"object": 0.75, "semantic": 0.65, "frames": 3, "context": False, "verify": False},
    "balanced": {"object": 0.55, "semantic": 0.55, "frames": 6, "context": True, "verify": False},
    "accurate": {"object": 0.45, "semantic": 0.50, "frames": 10, "context": True, "verify": True},
    "maximum": {"object": 0.35, "semantic": 0.45, "frames": 16, "context": True, "verify": True},
}
EMBEDDING_VERSION = "siglip2:" + MODELS["semantic"][1]


@dataclass(frozen=True)
class Options:
    profile: str = "balanced"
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

    def __post_init__(self):
        if self.profile not in PROFILES:
            raise ValueError("Unknown profile")
        if self.detector not in DETECTORS:
            raise ValueError("Unknown detector")
        if len(self.custom_labels) > 16 or any(
            not isinstance(label, str) or not 1 <= len(label.strip()) <= 80
            for label in self.custom_labels
        ):
            raise ValueError("Custom label limit exceeded")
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
        value = {"options": asdict(self), "taxonomy": VERSION, "models": MODELS, "pipeline": 4}
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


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
        torch = self._runtime()
        model, proc = self._model("semantic")
        inputs = proc(images=[image], return_tensors="pt")
        with torch.inference_mode():
            z = model.get_image_features(**{k: v.to(self.device) for k, v in inputs.items()})
            if hasattr(z, "pooler_output"):
                z = z.pooler_output
        return torch.nn.functional.normalize(z, dim=-1)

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

    def detect_multiscale(self, image, options):
        """Global pass and affordable full-coverage overlapping crops."""
        profile = PROFILES[options.profile]
        threshold = (
            profile["object"] if options.object_threshold is None else options.object_threshold
        )
        rows = [dict(r, source="global") for r in self._detect(image, threshold, options.detector)]
        global_count = len(rows)
        long_side = max(image.size)
        small_or_uncertain = not rows or any(
            r["uncertain"] or (r["box"][2] - r["box"][0]) * (r["box"][3] - r["box"][1]) < 0.01
            for r in rows
        )
        auto = (
            options.profile == "balanced"
            and long_side >= 1200
            and small_or_uncertain
            or options.profile == "accurate"
            and long_side >= 480
            or options.profile == "maximum"
            and long_side >= 320
        )
        tiles = []
        if options.tiling == "on" or (options.tiling == "auto" and auto):
            size = (
                options.tile_size
                or {"fast": 640, "balanced": 768, "accurate": 384, "maximum": 256}[options.profile]
            )
            budget = (
                options.tile_budget
                or {"fast": 2, "balanced": 4, "accurate": 9, "maximum": 16}[options.profile]
            )
            tiles = tile_grid(*image.size, size, options.tile_overlap, budget)
        for tile in tiles:
            with image.crop(tile.bounds()) as crop:
                rows.extend(
                    remap(row, tile, *image.size)
                    for row in self._detect(crop, threshold, options.detector)
                )
        custom = (
            self.detect_custom(image, options.custom_labels, threshold)
            if options.custom_labels
            else []
        )
        merged = fuse(rows) if tiles else rows
        merged += custom
        return merged, {
            "global_detections": global_count,
            "pre_merge": len(rows),
            "post_merge": len(merged),
            "tiles": [t.normalized(*image.size) for t in tiles],
            "detector_passes": 1 + len(tiles) + bool(custom or options.custom_labels),
            "custom_detections": len(custom),
        }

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

    def _analyze_image(self, image, options):
        profile = PROFILES[options.profile]
        import time

        started = time.perf_counter()
        rows, detail = self.detect_multiscale(image, options) if options.objects else ([], {})
        detail["detector_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        kinds = []
        if options.scenes:
            kinds.append("scene")
        if options.attributes:
            kinds.append("attribute")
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
                for k, s in zip(keys, raw.tolist()):
                    if not k.startswith("scene.") and s >= profile["semantic"]:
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
                                "uncertain": s < 0.85 or kind in {"event", "activity"},
                                "score_type": "raw_sigmoid",
                            }
                        )
        detail["semantic_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        text = ocr(image.copy(), self.settings.ocr_languages) if options.ocr else None
        detail["ocr_seconds"] = time.perf_counter() - started
        detail["size"] = list(image.size)
        return rows, vector, text, detail

    def analyze(self, path, suffix, options):
        rows = []
        vectors = []
        texts = []
        timestamps = []
        details = []
        preview = None
        for t, img in frames(path, suffix, self.settings, PROFILES[options.profile]["frames"]):
            with self.lock:
                predictions, v, text, detail = self._analyze_image(img, options)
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
        return {
            "predictions": rows,
            "ocr": texts,
            "frames": timestamps,
            "embedding": unit(np.mean(vectors, axis=0)) if vectors else None,
            "embedding_version": EMBEDDING_VERSION if vectors else None,
            "analysis": {"profile": options.profile, "frames": details},
            "preview": preview,
        }

    def status(self):
        return {
            "device": self.device or "not_loaded",
            "loaded": list(self.models),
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
