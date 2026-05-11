import os
import numpy as np
import logging

# We remove sklearn/scipy to avoid DLL issues on Windows
logger = logging.getLogger("ad_ingestion.prototype_builder")

class PrototypeBuilder:
    def __init__(
        self,
        duplicate_threshold=0.98,
        prototype_similarity_threshold=0.95,
        max_prototypes=12,
        min_prototypes=8
    ):
        self.duplicate_threshold = duplicate_threshold
        self.prototype_similarity_threshold = prototype_similarity_threshold
        self.max_prototypes = max_prototypes
        self.min_prototypes = min_prototypes

    def _normalize_embeddings(self, embeddings):
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        return embeddings / norms

    def build_prototypes(self, embeddings, frame_paths):
        """
        Pure NumPy version of prototype selection.
        Picks the most diverse frames without using KMeans.
        """
        if embeddings.shape[0] == 0:
            logger.warning("No embeddings received for prototype building")
            return [], []

        embeddings = self._normalize_embeddings(embeddings)
        
        # Simple diversity selection:
        # 1. Start with the first frame
        # 2. Repeatedly find the frame that is MOST DIFFERENT from the current set
        selected_indices = [0]
        
        n_to_pick = min(len(embeddings), self.max_prototypes)
        
        while len(selected_indices) < n_to_pick:
            # Calculate similarity of all frames to the already selected ones
            current_selected = embeddings[selected_indices]
            # Max similarity to any of the selected prototypes
            similarities = np.dot(embeddings, current_selected.T)
            max_sims = np.max(similarities, axis=1)
            
            # Pick the frame that has the LOWEST maximum similarity (most diverse)
            next_idx = np.argmin(max_sims)
            
            if max_sims[next_idx] > self.prototype_similarity_threshold:
                # If the most diverse frame is still too similar, stop picking
                break
                
            selected_indices.append(next_idx)

        logger.info(f"Generated {len(selected_indices)} prototypes using Diversity Selection")
        
        proto_embeddings = embeddings[selected_indices]
        proto_frames = [frame_paths[i] for i in selected_indices]
        
        return proto_embeddings.astype("float32"), proto_frames

    # For backward compatibility with the scripts I wrote earlier
    def _run_kmeans(self, embeddings, frame_paths, k=10):
        return self.build_prototypes(embeddings, frame_paths)