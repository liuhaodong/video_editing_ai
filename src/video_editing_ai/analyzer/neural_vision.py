"""Local CLIP/SigLIP Neural Vision Scoring, Semantic Archetyping & Cross-Modal Matching."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageOps


_POSITIVE_QUALITY_PROMPTS: tuple[str, ...] = (
    "award-winning travel editorial photograph with crisp subject and dramatic lighting",
    "stunning scenic landscape architecture vista with balanced composition",
    "authentic joyful portrait with natural warm expression and crisp eyes",
    "cinematic golden hour photograph with rich colors and clean framing",
    "intimate storytelling close-up detail with shallow depth of field",
    "vibrant cultural landmark scene with clear focal subject",
)

_NEGATIVE_QUALITY_PROMPTS: tuple[str, ...] = (
    "blurry out-of-focus motion blur camera shake photograph",
    "accidental pocket shot of pavement asphalt ground floor or ceiling",
    "person blinking with closed eyes or awkwardly cut off face",
    "crowded messy backs of heads blocking the camera view",
    "plain mobile screenshot menu receipt signage or utility document",
    "dark muddy severely underexposed or washed-out flat frame",
)

_ARCHETYPE_PROMPTS: dict[str, str] = {
    "establishing_vista": "wide scenic establishing panorama landscape horizon travel vista",
    "iconic_landmark": "iconic temple shrine castle bridge tower historic landmark architecture",
    "family_portrait": "smiling person or family portrait looking near the camera",
    "candid_moment": "candid lifestyle travel moment walking eating laughing together",
    "culinary_detail": "artisan food ramen sushi pastry coffee table dining close-up photo",
    "masterpiece_painting": "fine art painting canvas gallery exhibit artwork museum display",
    "twilight_atmosphere": "atmospheric twilight dusk sunset night illuminated city lights lantern reflection",
    "utility_clutter": "mobile phone screenshot QR code map screenshot receipt train schedule floor",
}

_ARCHETYPE_TO_CATEGORY: dict[str, str] = {
    "establishing_vista": "landmark_architecture",
    "iconic_landmark": "landmark_architecture",
    "family_portrait": "family_portrait",
    "candid_moment": "family_portrait",
    "culinary_detail": "culinary_detail",
    "masterpiece_painting": "masterpiece_painting",
    "twilight_atmosphere": "twilight_atmosphere",
    "utility_clutter": "utility_clutter",
}


def compute_quality_and_archetype_from_embeddings(
    img_embs: np.ndarray,
    pos_embs: np.ndarray,
    neg_embs: np.ndarray,
    arch_embs: np.ndarray,
    arch_names: list[str],
    prompt_embs: Optional[np.ndarray] = None,
) -> list[dict[str, Any]]:
    """
    Pure NumPy scoring of L2-normalized image embeddings against positive/negative quality anchors,
    visual archetypes, and optional story prompts.
    """
    if img_embs.size == 0:
        return []

    img_f = np.asarray(img_embs, dtype=np.float32)
    pos_f = np.asarray(pos_embs, dtype=np.float32)
    neg_f = np.asarray(neg_embs, dtype=np.float32)
    arch_f = np.asarray(arch_embs, dtype=np.float32)

    pos_sims = img_f @ pos_f.T  # (N, P)
    neg_sims = img_f @ neg_f.T  # (N, Q)
    arch_sims = img_f @ arch_f.T  # (N, A)
    prompt_sims = (
        img_f @ np.asarray(prompt_embs, dtype=np.float32).T
        if (prompt_embs is not None and np.asarray(prompt_embs).size > 0)
        else None
    )

    k_pos = min(2, pos_sims.shape[1]) if pos_sims.ndim == 2 and pos_sims.shape[1] > 0 else 1
    out: list[dict[str, Any]] = []
    for i in range(img_f.shape[0]):
        top_pos = float(np.mean(np.sort(pos_sims[i])[-k_pos:])) if pos_sims.shape[1] > 0 else 0.0
        top_neg = float(np.max(neg_sims[i])) if neg_sims.shape[1] > 0 else 0.0

        row_arch = arch_sims[i]
        sorted_idx = np.argsort(row_arch)[::-1]
        best_arch_idx = int(sorted_idx[0])
        second_arch_idx = int(sorted_idx[1]) if len(sorted_idx) > 1 else best_arch_idx
        best_arch = arch_names[best_arch_idx]
        best_sim = float(row_arch[best_arch_idx])
        second_sim = float(row_arch[second_arch_idx])

        clutter_margin = 0.0
        if best_arch == "utility_clutter":
            clutter_margin = max(0.0, best_sim - second_sim)
        else:
            non_clutter = [
                float(row_arch[a_i]) for a_i, nm in enumerate(arch_names) if nm != "utility_clutter"
            ]
            clutter_idx = arch_names.index("utility_clutter") if "utility_clutter" in arch_names else -1
            if clutter_idx >= 0 and non_clutter:
                clutter_margin = max(0.0, float(row_arch[clutter_idx]) - max(non_clutter))

        clutter_penalty = min(2.4, clutter_margin * 28.0) if best_arch == "utility_clutter" else 0.0
        raw_score = 6.8 + (top_pos - top_neg) * 28.0 - clutter_penalty
        aesthetic_score = round(float(np.clip(raw_score, 2.5, 9.9)), 2)

        rel_score = 0.0
        if prompt_sims is not None and prompt_sims.shape[1] > 0:
            max_p = float(np.max(prompt_sims[i]))
            # CLIP/SigLIP cosine similarity typically clusters in [0.16, 0.34]
            rel_score = round(float(np.clip((max_p - 0.18) * 16.0, 0.0, 2.5)), 3)

        out.append(
            {
                "neural_aesthetic_score": aesthetic_score,
                "visual_archetype": best_arch,
                "mapped_category": _ARCHETYPE_TO_CATEGORY.get(best_arch, "landmark_architecture"),
                "archetype_confidence": round(max(0.0, best_sim - second_sim), 4),
                "clutter_margin": round(clutter_margin, 4),
                "story_relevance_score": rel_score,
            }
        )
    return out


class NeuralVisionCurator:
    """Offline-safe local CLIP/SigLIP vision scorer and embedding cache."""

    _instance: Optional["NeuralVisionCurator"] = None
    _init_lock = threading.Lock()

    def __init__(self) -> None:
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "cpu"
        self._model_id: str = ""
        self._load_attempted: bool = False
        self._anchor_cache: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]] = None
        self._text_cache: dict[str, np.ndarray] = {}

    @classmethod
    def instance(cls) -> "NeuralVisionCurator":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _ensure_model(self) -> bool:
        model_id = os.environ.get("AI_EDITOR_VISION_MODEL", "openai/clip-vit-base-patch32").strip()
        mode = os.environ.get("AI_EDITOR_VISION_MODE", "auto").strip().lower()
        if mode == "off" or not model_id:
            return False
        if self._load_attempted and self._model_id == model_id:
            return self._model is not None and self._processor is not None

        with self._init_lock:
            if self._load_attempted and self._model_id == model_id:
                return self._model is not None and self._processor is not None
            self._load_attempted = True
            self._model_id = model_id
            self._model = None
            self._processor = None
            self._anchor_cache = None

            allow_download = (
                os.environ.get("AI_EDITOR_ALLOW_HF_DOWNLOAD", "0").strip() == "1"
                and not os.environ.get("PYTEST_CURRENT_TEST")
            )
            try:
                import torch
                from transformers import AutoModel, AutoProcessor

                from ..hardware import select_torch_device

                dev = select_torch_device()
                local_only = not allow_download
                processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_only)
                try:
                    model = AutoModel.from_pretrained(model_id, local_files_only=local_only)
                    model = model.to(dev).eval()
                except Exception:
                    dev = "cpu"
                    model = AutoModel.from_pretrained(model_id, local_files_only=local_only).to("cpu").eval()
                self._processor = processor
                self._model = model
                self._device = dev
                return True
            except Exception:
                self._model = None
                self._processor = None
                self._device = "cpu"
                return False

    def is_available(self) -> bool:
        return self._ensure_model()

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        assert self._model is not None and self._processor is not None
        import torch

        clean = [t.strip() for t in texts if t and t.strip()]
        if not clean:
            return np.zeros((0, 1), dtype=np.float32)

        missing = [t for t in clean if t not in self._text_cache]
        if missing:
            inputs = self._processor(text=missing, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(self._device) for k, v in inputs.items() if hasattr(v, "to")}
            with torch.no_grad():
                feats = self._model.get_text_features(**inputs)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                arr = feats.detach().cpu().float().numpy()
            for t_str, vec in zip(missing, arr):
                self._text_cache[t_str] = vec
        return np.stack([self._text_cache[t] for t in clean], axis=0).astype(np.float32)

    def _get_anchor_embeddings(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        if self._anchor_cache is None:
            pos_e = self._encode_texts(list(_POSITIVE_QUALITY_PROMPTS))
            neg_e = self._encode_texts(list(_NEGATIVE_QUALITY_PROMPTS))
            arch_names = list(_ARCHETYPE_PROMPTS.keys())
            arch_e = self._encode_texts([_ARCHETYPE_PROMPTS[k] for k in arch_names])
            self._anchor_cache = (pos_e, neg_e, arch_e, arch_names)
        return self._anchor_cache

    def _encode_image_paths(self, paths: list[Path], batch_size: int = 32) -> dict[str, np.ndarray]:
        assert self._model is not None and self._processor is not None
        import torch

        out: dict[str, np.ndarray] = {}
        valid_pairs: list[tuple[str, Image.Image]] = []
        for p in paths:
            try:
                with Image.open(p) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    rgb.thumbnail((512, 512), Image.Resampling.BILINEAR)
                    valid_pairs.append((str(p.resolve()), rgb.copy()))
            except Exception:
                continue

        for i in range(0, len(valid_pairs), max(1, batch_size)):
            chunk = valid_pairs[i : i + max(1, batch_size)]
            imgs = [pair[1] for pair in chunk]
            inputs = self._processor(images=imgs, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items() if hasattr(v, "to")}
            with torch.no_grad():
                feats = self._model.get_image_features(**inputs)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                arr = feats.detach().cpu().float().numpy()
            for (res_key, _), vec in zip(chunk, arr):
                out[res_key] = vec.astype(np.float32)
        return out

    @staticmethod
    def _file_sig(p: Path, model_id: str) -> str:
        try:
            st = p.stat()
            raw = f"{model_id}|{p.resolve()}|{st.st_size}|{int(st.st_mtime_ns)}"
        except OSError:
            raw = f"{model_id}|{p}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def analyze_image_batch(
        self,
        image_paths: list[str | Path],
        cache_dir: Optional[Path] = None,
        story_prompts: Optional[list[str]] = None,
    ) -> dict[str, dict[str, Any]]:
        """
        Compute neural aesthetic quality, archetype labels, story relevance, and L2-normalized
        embeddings for a batch of photos/keyframes. Returns ``{}`` cleanly if no local vision model
        is cached or enabled.
        """
        if not image_paths or not self._ensure_model():
            return {}

        resolved_paths: list[Path] = []
        seen: set[str] = set()
        for raw_p in image_paths:
            if not raw_p:
                continue
            p = Path(raw_p)
            if not p.is_file():
                continue
            rk = str(p.resolve())
            if rk not in seen:
                seen.add(rk)
                resolved_paths.append(p)
        if not resolved_paths:
            return {}

        cached_vecs: dict[str, np.ndarray] = {}
        idx_path = (cache_dir / "neural_vision_cache_index.json") if cache_dir is not None else None
        npz_path = (cache_dir / "neural_vision_cache.npz") if cache_dir is not None else None
        cache_dirty = False

        sig_by_path = {str(p.resolve()): self._file_sig(p, self._model_id) for p in resolved_paths}
        if idx_path is not None and npz_path is not None and idx_path.is_file() and npz_path.is_file():
            try:
                saved_idx = json.loads(idx_path.read_text(encoding="utf-8"))
                with np.load(npz_path) as data:
                    if isinstance(saved_idx, dict) and "embs" in data:
                        emb_mat = np.asarray(data["embs"], dtype=np.float32)
                        for rk, sig in sig_by_path.items():
                            row_i = saved_idx.get(sig)
                            if isinstance(row_i, int) and 0 <= row_i < emb_mat.shape[0]:
                                cached_vecs[rk] = emb_mat[row_i]
            except Exception:
                cached_vecs = {}

        uncached_paths = [p for p in resolved_paths if str(p.resolve()) not in cached_vecs]
        if uncached_paths:
            new_vecs = self._encode_image_paths(uncached_paths)
            if new_vecs:
                cached_vecs.update(new_vecs)
                cache_dirty = True

        ordered_keys = [str(p.resolve()) for p in resolved_paths if str(p.resolve()) in cached_vecs]
        if not ordered_keys:
            return {}

        if cache_dirty and idx_path is not None and npz_path is not None:
            try:
                idx_path.parent.mkdir(parents=True, exist_ok=True)
                all_sigs: dict[str, int] = {}
                vecs_to_save: list[np.ndarray] = []
                # Preserve previously cached vectors if present alongside new ones
                if idx_path.is_file() and npz_path.is_file():
                    try:
                        old_idx = json.loads(idx_path.read_text(encoding="utf-8"))
                        with np.load(npz_path) as old_npz:
                            old_mat = np.asarray(old_npz["embs"], dtype=np.float16)
                            for s_k, r_i in old_idx.items():
                                if isinstance(r_i, int) and 0 <= r_i < old_mat.shape[0]:
                                    all_sigs[s_k] = len(vecs_to_save)
                                    vecs_to_save.append(old_mat[r_i])
                    except Exception:
                        all_sigs = {}
                        vecs_to_save = []
                for rk in ordered_keys:
                    sig = sig_by_path[rk]
                    if sig not in all_sigs:
                        all_sigs[sig] = len(vecs_to_save)
                        vecs_to_save.append(cached_vecs[rk].astype(np.float16))
                if vecs_to_save:
                    np.savez_compressed(npz_path, embs=np.stack(vecs_to_save, axis=0))
                    idx_path.write_text(json.dumps(all_sigs, indent=2), encoding="utf-8")
            except Exception:
                pass

        pos_e, neg_e, arch_e, arch_names = self._get_anchor_embeddings()
        prompt_e: Optional[np.ndarray] = None
        clean_prompts = [s.strip() for s in (story_prompts or []) if s and s.strip()]
        if clean_prompts:
            prompt_e = self._encode_texts(clean_prompts[:12])

        img_mat = np.stack([cached_vecs[rk] for rk in ordered_keys], axis=0)
        scored = compute_quality_and_archetype_from_embeddings(
            img_embs=img_mat,
            pos_embs=pos_e,
            neg_embs=neg_e,
            arch_embs=arch_e,
            arch_names=arch_names,
            prompt_embs=prompt_e,
        )
        results: dict[str, dict[str, Any]] = {}
        for rk, metrics in zip(ordered_keys, scored):
            metrics["embedding"] = cached_vecs[rk]
            results[rk] = metrics
        return results
