import os
import cv2
import json
import faiss
import torch
from PIL import Image
from .model import CLIPEngine
from .utils import merge_segments


class AstonClipDetector:
    def __init__(self, config):
        self.config = config
        self.engine = CLIPEngine(model_name=config['matching']['model_name'])
        self.load_faiss_index()

        # ── Thresholds ────────────────────────────────────────────────
        # start_threshold: score needed to BEGIN a new detection.
        #   Must be high (≥ 0.91) to avoid false positives.
        # continue_threshold: score needed to KEEP an active detection alive.
        #   Allow a small drop (8%) so genuine ads with slight variation stay on.
        self.start_threshold    = config['matching']['threshold']       # e.g. 0.91
        self.continue_threshold = self.start_threshold - 0.07          # e.g. 0.84

        # ── Confirmation buffer ────────────────────────────────────────
        # A detection only starts after `confirmation_frames` consecutive
        # frames ALL score above start_threshold for the SAME ad.
        # This eliminates single-frame false positives (program banners, etc.)
        self.confirmation_frames = config['matching'].get('confirmation_frames', 3)

        self.roi_config = config['roi']

        # Runtime state (reset between videos via reset())
        self.raw_detections = []
        self.active_ad      = None
        self._pending       = []   # (name, timestamp, score) buffer for confirmation

    # ──────────────────────────────────────────────────────────────────
    def reset(self):
        """Call before processing each new video to clear all state."""
        self.raw_detections = []
        self.active_ad      = None
        self._pending       = []

    # ──────────────────────────────────────────────────────────────────
    def load_faiss_index(self):
        index_path = "indexes/aston_ads.faiss"
        map_path   = "indexes/aston_map.json"
        if os.path.exists(index_path) and os.path.exists(map_path):
            self.engine.index = faiss.read_index(index_path)
            with open(map_path, 'r') as f:
                mapping = json.load(f)
                self.engine.id_to_name = {int(k): v for k, v in mapping.items()}
            print(f"Loaded Faiss index with {len(self.engine.id_to_name)} prototypes.")
        else:
            print("No Faiss index found. Run ingest_aston.py first.")

    # ──────────────────────────────────────────────────────────────────
    def get_roi_crop(self, frame):
        h, w = frame.shape[:2]
        y1 = int(self.roi_config['y_start'] * h)
        y2 = int(self.roi_config['y_end']   * h)
        x1 = int(self.roi_config['x_start'] * w)
        x2 = int(self.roi_config['x_end']   * w)
        return frame[y1:y2, x1:x2]

    # ──────────────────────────────────────────────────────────────────
    @staticmethod
    def _clean_name(raw_name):
        """
        Strip numeric prototype suffix added during ingestion.
        'cake_0' → 'cake', 'MG Hector_2' → 'MG Hector'
        Only strips if the last segment after '_' is purely digits.
        """
        parts = raw_name.rsplit('_', 1)
        if len(parts) == 2 and parts[1].isdigit():
            return parts[0]
        return raw_name

    # ──────────────────────────────────────────────────────────────────
    def process_batch(self, frame_batch, timestamps):
        if self.engine.index is None or not frame_batch:
            return

        # ── Crop ROI and convert to PIL ───────────────────────────────
        crops = []
        for frame in frame_batch:
            crop = self.get_roi_crop(frame)
            rgb  = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crops.append(Image.fromarray(rgb))

        # ── Batch embed ───────────────────────────────────────────────
        inputs = torch.stack(
            [self.engine.preprocess(img) for img in crops]
        ).to(self.engine.device)

        with torch.no_grad():
            embeddings = self.engine.model.encode_image(inputs)
            embeddings /= embeddings.norm(dim=-1, keepdim=True)
            feats = embeddings.cpu().numpy().astype('float32')

        # NOTE: faiss.normalize_L2 is intentionally NOT called here again.
        # The embeddings are already unit-normed above; double-normalising
        # corrupts the scores when the norm is already ~1.0.
        scores, indices = self.engine.index.search(feats, 1)

        # ── Per-frame decision ────────────────────────────────────────
        for i in range(len(indices)):
            score     = float(scores[i][0])
            idx       = indices[i][0]
            timestamp = timestamps[i]

            if idx == -1:
                # FAISS found nothing → kill any pending/active state
                self._pending  = []
                self.active_ad = None
                continue

            name       = self.engine.id_to_name[idx]
            clean_name = self._clean_name(name)

            # ── IGNORE frames kill everything immediately ──────────────
            if clean_name.upper() == "IGNORE":
                self._pending  = []
                self.active_ad = None
                continue

            # ── Case 1: detection is already ACTIVE for this ad ───────
            if self.active_ad == clean_name:
                if score >= self.continue_threshold:
                    self.raw_detections.append((clean_name, timestamp, score))
                else:
                    # Score dropped below keep-alive → end the segment
                    self.active_ad = None
                    self._pending  = []
                continue

            # ── Case 2: different ad or no active ad ──────────────────
            if score >= self.start_threshold:
                # Accumulate into the pending (confirmation) buffer
                if self._pending and self._pending[-1][0] != clean_name:
                    # Name changed while pending → restart buffer
                    self._pending = []

                self._pending.append((clean_name, timestamp, score))

                # Only confirm after N consecutive hits for the SAME ad
                if len(self._pending) >= self.confirmation_frames:
                    # Commit: mark as active and flush pending into raw_detections
                    self.active_ad = clean_name
                    for entry in self._pending:
                        self.raw_detections.append(entry)
                    self._pending = []
            else:
                # Score below start threshold → clear any pending for this or any ad
                self._pending  = []
                if self.active_ad and self.active_ad != clean_name:
                    # Different ad trying to break in but didn't hit threshold
                    pass  # keep active_ad alive
                elif self.active_ad == clean_name:
                    self.active_ad = None

    # ──────────────────────────────────────────────────────────────────
    def get_final_segments(self):
        if not self.raw_detections:
            return []

        # Sort chronologically
        self.raw_detections.sort(key=lambda x: x[1])

        segments  = []
        ad_id, start, score = self.raw_detections[0]
        prev_t    = start
        max_score = score

        # A gap > 2.5 s at 1 FPS = 2+ consecutive missed frames → break the segment
        gap_threshold = 2.5

        for name, t, s in self.raw_detections[1:]:
            if name == ad_id and (t - prev_t) <= gap_threshold:
                prev_t    = t
                max_score = max(max_score, s)
            else:
                segments.append((ad_id, start, prev_t, max_score))
                ad_id, start, score = name, t, s
                prev_t    = t
                max_score = s

        segments.append((ad_id, start, prev_t, max_score))

        # ── Minimum duration filter ────────────────────────────────────
        # With confirmation_frames=3 the minimum segment is already ~3 s
        # before it even starts recording. Set min_duration higher to
        # ensure only meaningful Aston segments survive.
        min_duration = 5.0
        final_list   = [m for m in segments if (m[2] - m[1]) >= min_duration]

        final_list.sort(key=lambda x: x[1])
        return final_list
