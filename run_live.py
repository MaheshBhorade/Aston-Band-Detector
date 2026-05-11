# run_live.py – Real‑time preview of Aston Band detection (smooth playback)
# ------------------------------------------------------------
# This script reads a video, displays it at normal speed, and runs the
# CLIP+Faiss detector on 1 frame per second in a background thread.
# It draws a green ROI box and the detected ad name on the live window.
# ------------------------------------------------------------

import os
import cv2
import yaml
import torch
import faiss
import concurrent.futures
from src.model import CLIPEngine
from ingestion.clip_embedder import CLIPEmbedder

# ----------------------------------------------------------------------
# 1️⃣ Load configuration
# ----------------------------------------------------------------------
def load_config(path: str = "config/settings.yaml"):
    if not os.path.exists(path):
        path = "config/settings.yaml"
    with open(path, "r") as f:
        return yaml.safe_load(f)

# ----------------------------------------------------------------------
# 2️⃣ Helper – ROI crop according to the ratios in settings.yaml
# ----------------------------------------------------------------------
def get_roi_coords(frame, roi_cfg):
    h, w, _ = frame.shape
    xs = int(roi_cfg["x_start"] * w)
    xe = int(roi_cfg["x_end"] * w)
    ys = int(roi_cfg["y_start"] * h)
    ye = int(roi_cfg["y_end"] * h)
    return xs, ys, xe, ye

# ----------------------------------------------------------------------
# 3️⃣ Background inference function
# ----------------------------------------------------------------------
def infer_one_frame(frame, timestamp, embedder, engine, roi_cfg, start_thr, cont_thr):
    # Crop ROI (BGR)
    xs, ys, xe, ye = get_roi_coords(frame, roi_cfg)
    roi_bgr = frame[ys:ye, xs:xe]
    
    # Embed & search (embedder.embed_images handles BGR -> RGB internally)
    emb = embedder.embed_images([roi_bgr])
    # Ensure emb is a 2D array (batch size 1)
    if emb.ndim == 1:
        emb = emb.reshape(1, -1)
    best_score, best_name = engine.search(emb, top_k=5)
    parts      = best_name.rsplit('_', 1) if best_name else []
    clean_name = parts[0] if (len(parts) == 2 and parts[1].isdigit()) else (best_name or "unknown")
    # Hysteresis logic – keep track of active_ad on the engine object
    if not hasattr(engine, "active_ad"):
        engine.active_ad = None
    if engine.active_ad == clean_name:
        if best_score >= cont_thr:
            return clean_name, best_score, (xs, ys, xe, ye)
    else:
        if best_score >= start_thr:
            engine.active_ad = clean_name
            return clean_name, best_score, (xs, ys, xe, ye)
    # No detection for this frame
    return None, 0.0, (xs, ys, xe, ye)

# ----------------------------------------------------------------------
# 4️⃣ Main live‑demo loop
# ----------------------------------------------------------------------
def main():
    cfg = load_config()
    roi_cfg = cfg["roi"]
    match_cfg = cfg["matching"]
    proc_cfg = cfg["processing"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP model {match_cfg['model_name']} on {device}…")
    engine = CLIPEngine(model_name=match_cfg["model_name"], device=device)

    # Load Faiss index + name map
    index_path = os.path.join("indexes", "aston_ads.faiss")
    if os.path.exists(index_path):
        engine.index = faiss.read_index(index_path)
        map_path = os.path.join("indexes", "aston_map.json")
        if os.path.exists(map_path):
            with open(map_path, "r") as f:
                engine.id_to_name = {int(k): v for k, v in yaml.safe_load(f).items()}
        print("✅ Faiss index loaded.")
    else:
        raise RuntimeError("Faiss index not found – run ingest_aston.py first.")

    # Detection thresholds — read from settings.yaml (do NOT hardcode here)
    start_thr = match_cfg['threshold']           # e.g. 0.91
    cont_thr  = start_thr - 0.07                 # e.g. 0.84
    engine.start_threshold    = start_thr
    engine.continue_threshold = cont_thr

    # Video source (first video in input_dir)
    video_dir = cfg["paths"]["input_dir"]
    video_files = [f for f in os.listdir(video_dir) if f.lower().endswith((".mp4", ".avi", ".mkv"))]
    if not video_files:
        raise RuntimeError(f"No video files found in {video_dir}")
    video_path = os.path.join(video_dir, video_files[0])

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_skip = max(1, int(round(fps)))  # 1 FPS = skip = fps frames
    print(f"→ Video FPS: {fps:.2f}, processing every {frame_skip} frames (≈1 fps)")

    embedder = CLIPEmbedder()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = None
    latest_detection = (None, 0.0, None)  # name, score, roi_coords

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Show the video at full speed (resize for a comfortable window)
        display = cv2.resize(frame, (1280, 720))
        # If we have a detection ready, draw it on the current display
        name, score, roi_coords = latest_detection
        if name and roi_coords:
            xs, ys, xe, ye = roi_coords
            # Scale coordinates to the resized display
            h, w = frame.shape[:2]
            scale_x = 1280 / w
            scale_y = 720 / h
            xs = int(xs * scale_x)
            xe = int(xe * scale_x)
            ys = int(ys * scale_y)
            ye = int(ye * scale_y)
            cv2.rectangle(display, (xs, ys), (xe, ye), (0, 255, 0), 2)
            cv2.putText(display, f"{name} ({score:.2f})", (xs, ys - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Aston Live Demo", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # ---------- Inference handling (run in background) ----------
        if frame_idx % frame_skip == 0:
            # If a previous inference is still running, we wait for its result
            if future is not None and not future.done():
                # Optional: you could skip waiting to keep playback smooth
                latest_detection = future.result()
            # Submit new inference for the current frame
            timestamp = frame_idx / fps
            future = executor.submit(
                infer_one_frame,
                frame.copy(),
                timestamp,
                embedder,
                engine,
                roi_cfg,
                start_thr,
                cont_thr,
            )
        frame_idx += 1

    # Clean‑up
    cap.release()
    cv2.destroyAllWindows()
    executor.shutdown(wait=False)
    print("\nLive demo finished.")

if __name__ == "__main__":
    main()
