"""[RESEARCH UPGRADE · Phase 2] Label-preserving geometric & temporal augmentation (v3).

Fixes defects identified in the Phase 0/2 audit of `src/train_proposed.py:LandmarkAugmenter`:
1. Horizontal mirroring (`mirror_prob`) is disabled by default (`0.0`) and gated by an
   optional class-specific policy (`mirror_allowed_classes` / `mirror_excluded_classes`).
2. Temporal crop/resampling checks hand presence PER HAND (`[T, 2]`) rather than across
   all 126 features jointly, preventing interpolation with zeros when one hand is absent.
3. Optional chronological frame dropping and hand-disappearance simulation preserve
   exact zeros for absent hands.
"""
from __future__ import annotations

import numpy as np


class LandmarkAugmenterV3:
    """Label-preserving augmentation for raw MediaPipe coordinates [T, 126]."""

    def __init__(self, cfg: dict, seed: int = 42):
        self.c = dict(cfg)
        self.rng = np.random.default_rng(seed)
        self.mirror_allowed = set(self.c.get("mirror_allowed_classes") or [])
        self.mirror_excluded = set(self.c.get("mirror_excluded_classes") or ["left_hand"])

    def _can_mirror(self, class_name: str | None) -> bool:
        prob = float(self.c.get("mirror_prob", 0.0))
        if prob <= 0.0:
            return False
        if class_name is None:
            return False
        if class_name in self.mirror_excluded:
            return False
        if self.mirror_allowed and class_name not in self.mirror_allowed:
            return False
        return True

    def __call__(self, clip: np.ndarray, class_name: str | None = None) -> np.ndarray:
        c, rng = self.c, self.rng
        clip = np.asarray(clip, dtype=np.float32)
        if not np.isfinite(clip).all():
            raise ValueError("Input clip contains NaN or infinite coordinates")
        T = len(clip)
        h = clip.reshape(T, 2, 21, 3).copy()
        present = np.abs(h).sum(axis=(2, 3)) > 1e-4  # [T, 2]
        if not present.any():
            return clip.copy()

        # 1. Optional class-gated horizontal mirror (disabled by default: mirror_prob=0.0)
        if self._can_mirror(class_name) and rng.random() < c["mirror_prob"]:
            h[..., 0] = np.where(present[..., None], 1.0 - h[..., 0], 0.0)
            h, present = h[:, ::-1].copy(), present[:, ::-1].copy()

        # 2. Consistent 2D rotation + isotropic scale + translation across all present landmarks
        pts = h[present]  # [N_present, 21, 3]
        centre = pts[..., :2].reshape(-1, 2).mean(0)
        a = np.deg2rad(rng.uniform(-c["rotation_deg"], c["rotation_deg"]))
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
        s = rng.uniform(*c["scale"])
        shift = rng.uniform(-c["translate"], c["translate"], size=2).astype(np.float32)
        xy = (h[..., :2] - centre) @ rot.T * s + centre + shift
        h[..., :2] = xy
        h[..., 2] *= s

        # 3. Coordinate jitter (masked strictly to present hands)
        if c.get("jitter_std", 0.0) > 0:
            h += rng.normal(0, c["jitter_std"], size=h.shape).astype(np.float32)
        h *= present[..., None, None]  # absent hands remain exact 0.0

        # 4. Chronological temporal crop + per-hand presence-aware resampling
        max_crop = float(c.get("time_crop", 0.0))
        if max_crop > 0.0 and T >= 4:
            a0 = rng.uniform(0.0, max_crop)
            a1 = 1.0 - rng.uniform(0.0, max_crop)
            src_t = np.linspace(a0, a1, T) * (T - 1)  # strictly monotonically increasing
            lo = np.floor(src_t).astype(int)
            hi = np.minimum(lo + 1, T - 1)
            w = (src_t - lo)[:, None, None, None].astype(np.float32)
            nearest = np.rint(src_t).astype(int)

            # Check presence PER HAND [T, 2] so one missing hand is never interpolated with 0.0
            both = present[lo] & present[hi]  # [T, 2]
            interp_h = h[lo] * (1.0 - w) + h[hi] * w
            snap_h = h[nearest]
            h = np.where(both[..., None, None], interp_h, snap_h)
            present = np.where(both, True, present[nearest])
            h *= present[..., None, None]

        # 5. Optional chronological frame drop (resamples remaining frames back to T)
        drop_prob = float(c.get("frame_drop_prob", 0.0))
        if drop_prob > 0.0 and T >= 6:
            keep = rng.random(T) >= drop_prob
            keep[0] = True
            keep[-1] = True
            kept_idx = np.flatnonzero(keep)
            if len(kept_idx) < T:
                src_pos = np.linspace(0, len(kept_idx) - 1, T)
                lo_k = np.floor(src_pos).astype(int)
                hi_k = np.minimum(lo_k + 1, len(kept_idx) - 1)
                idx_lo, idx_hi = kept_idx[lo_k], kept_idx[hi_k]
                w_k = (src_pos - lo_k)[:, None, None, None].astype(np.float32)
                near_k = kept_idx[np.rint(src_pos).astype(int)]
                both_k = present[idx_lo] & present[idx_hi]
                h = np.where(both_k[..., None, None], h[idx_lo] * (1.0 - w_k) + h[idx_hi] * w_k, h[near_k])
                present = np.where(both_k, True, present[near_k])
                h *= present[..., None, None]

        # 6. Temporal masking (tracking drop-out)
        mask_frames = int(c.get("time_mask_frames", 0))
        if mask_frames > 0 and mask_frames < T and rng.random() < c.get("time_mask_prob", 0.0):
            start = int(rng.integers(0, T - mask_frames))
            h[start:start + mask_frames] = 0.0
            present[start:start + mask_frames] = False

        # 7. Optional whole-hand disappearance simulation
        hand_drop = float(c.get("hand_drop_prob", 0.0))
        if hand_drop > 0.0 and present.any():
            for slot in (0, 1):
                if present[:, slot].any() and present[:, 1 - slot].any() and rng.random() < hand_drop:
                    h[:, slot] = 0.0
                    present[:, slot] = False

        return h.reshape(T, 126).astype(np.float32)
