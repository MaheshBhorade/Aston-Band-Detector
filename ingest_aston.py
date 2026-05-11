import os
import cv2
import numpy as np
import yaml
import json
import faiss
from PIL import Image
from ingestion.prototype_builder import PrototypeBuilder
from ingestion.clip_embedder import CLIPEmbedder
from src.model import CLIPEngine

def load_config(path="config/settings.yaml"):
    if not os.path.exists(path): path = "config/settings.yaml"
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def extract_frames(video_path, every_n=3):
    """
    Extract frames from a video, sampling every Nth frame.
    Returns BGR frames (as OpenCV reads them).
    IMPORTANT: do NOT convert to RGB here — embed_images() does the
    BGR→RGB conversion internally. Converting twice swaps R/B channels
    in the prototypes, which lowers cosine similarity scores at detection time.
    """
    frames = []
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if pos % every_n == 0:
            frames.append(frame)          # keep as BGR — embed_images handles it
    cap.release()
    return frames

def main():
    config = load_config()
    clipped_dir = "prototypes/clipped_videos"

    print("Initializing CLIP and Prototype Builder...")
    embedder = CLIPEmbedder()
    # prototype_similarity_threshold=0.97: even near-identical frames are kept
    # so that short/static clips still produce multiple prototypes.
    builder  = PrototypeBuilder(max_prototypes=20, min_prototypes=10,
                                prototype_similarity_threshold=0.97)
    engine   = CLIPEngine(model_name=config['matching']['model_name'])

    index_path = "indexes/aston_ads.faiss"
    map_path   = "indexes/aston_map.json"

    # ── Reset or append ──────────────────────────────────────────────
    reset = input("\nDo you want to CLEAR the existing index and start fresh? (y/n): ").lower() == 'y'
    if not reset and os.path.exists(map_path) and os.path.exists(index_path):
        print("Loading existing index to append...")
        with open(map_path, 'r') as f:
            engine.id_to_name = {int(k): v for k, v in json.load(f).items()}
        engine.index = faiss.read_index(index_path)

    if not os.path.exists(clipped_dir):
        print(f"Error: Folder {clipped_dir} not found.")
        return

    video_files = sorted(
        f for f in os.listdir(clipped_dir)
        if f.lower().endswith(('.mp4', '.ts'))
    )
    if not video_files:
        print("No clipped videos found.")
        return

    print(f"\nFound {len(video_files)} clips to ingest.\n")

    # ── PHASE 1: collect user labels and extract frames ──────────────
    # Group frames by ad_name so multiple clips of the same ad are combined.
    # e.g. Ignore1.mp4 + Ignore2.mp4 both labelled "IGNORE" → one big pool.
    ad_frame_pool = {}   # { ad_name: [rgb_frame, ...] }

    for v_file in video_files:
        v_path = os.path.join(clipped_dir, v_file)
        print(f"--- {v_file} ---")
        ad_name = input(f"  Label (Enter to skip): ").strip()
        if not ad_name:
            print("  Skipped.\n")
            continue

        frames = extract_frames(v_path, every_n=3)
        if not frames:
            print("  No frames extracted — skipped.\n")
            continue

        ad_frame_pool.setdefault(ad_name, []).extend(frames)
        print(f"  Collected {len(frames)} frames → pool for '{ad_name}' now {len(ad_frame_pool[ad_name])} frames.\n")

    if not ad_frame_pool:
        print("Nothing to index.")
        return

    # ── PHASE 2: build prototypes per ad_name and index ─────────────
    print("=" * 50)
    print("Building prototypes...\n")

    for ad_name, all_frames in ad_frame_pool.items():
        print(f"  [{ad_name}]  total frames collected: {len(all_frames)}")

        embeddings = embedder.embed_images(all_frames)
        proto_embeddings, _ = builder.build_prototypes(embeddings, [None] * len(all_frames))

        if len(proto_embeddings) == 0:
            print(f"  WARNING: no prototypes built for '{ad_name}' — skipping.\n")
            continue

        # Each prototype gets a unique key:  ad_name_0, ad_name_1, …
        # The detector strips the numeric suffix at runtime, so all
        # ad_name_N entries are correctly grouped under ad_name.
        proto_dict = {}
        for i, emb in enumerate(proto_embeddings):
            proto_dict[f"{ad_name}_{i}"] = emb.reshape(1, -1).astype('float32')

        print(f"  → Storing {len(proto_dict)} prototypes for '{ad_name}'")
        engine.add_to_index(proto_dict)
        print()

    # ── PHASE 3: save ────────────────────────────────────────────────
    os.makedirs("indexes", exist_ok=True)
    if engine.index and engine.index.ntotal > 0:
        faiss.write_index(engine.index, index_path)
        with open(map_path, "w") as f:
            json.dump(engine.id_to_name, f, indent=2)

        print("=" * 50)
        print(f"✅ Done!  Total vectors in index: {engine.index.ntotal}")
        print(f"   Ads indexed: {sorted(set(v.rsplit('_',1)[0] for v in engine.id_to_name.values()))}")
        print(f"   Map saved  → {map_path}")
    else:
        print("\nNo ads were indexed.")

if __name__ == "__main__":
    main()
