"""Lazy local model providers; inference is serialized to bound model memory."""

import hashlib
import json
import threading
from dataclasses import asdict, dataclass

import numpy as np

from .media import frames, ocr
from .model_registry import MODELS, verify
from .taxonomy import CATEGORIES, VERSION, object_id, prompt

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

    def __post_init__(self):
        if self.profile not in PROFILES:
            raise ValueError("Unknown profile")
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
        value = {"options": asdict(self), "taxonomy": VERSION, "models": MODELS, "pipeline": 3}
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
                AutoProcessor,
                RTDetrForObjectDetection,
            )

            path = verify(self.settings.models, key)
            common = {"local_files_only": True, "trust_remote_code": False}
            if key == "detector":
                proc = AutoImageProcessor.from_pretrained(path, use_fast=False, **common)
                model = RTDetrForObjectDetection.from_pretrained(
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

    def _detect(self, image, threshold):
        torch = self._runtime()
        model, proc = self._model("detector")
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
                    "model": MODELS["detector"][0],
                    "revision": MODELS["detector"][1],
                    "uncertain": float(score) < 0.75,
                    "score_type": "detector_score",
                }
            )
        return rows

    def analyze_image(self, image, options):
        with self.lock:
            return self._analyze_image(image, options)

    def _analyze_image(self, image, options):
        profile = PROFILES[options.profile]
        rows = self._detect(image, profile["object"]) if options.objects else []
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
        text = ocr(image.copy(), self.settings.ocr_languages) if options.ocr else None
        return rows, vector, text

    def analyze(self, path, suffix, options):
        rows = []
        vectors = []
        texts = []
        timestamps = []
        for t, img in frames(path, suffix, self.settings, PROFILES[options.profile]["frames"]):
            predictions, v, text = self.analyze_image(img, options)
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
        }

    def status(self):
        return {
            "device": self.device or "not_loaded",
            "loaded": list(self.models),
            "models": {k: {"id": v[0], "revision": v[1]} for k, v in MODELS.items()},
        }
