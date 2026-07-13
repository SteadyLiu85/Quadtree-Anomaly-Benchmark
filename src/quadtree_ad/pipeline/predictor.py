from typing import List

import numpy as np
import torch

from quadtree_ad.features.backbone import FeaturePyramidExtractor
from quadtree_ad.pipeline.artifacts import PredictionResult, TrainingArtifacts
from quadtree_ad.scoring.fusion import SoftGateFusion
from quadtree_ad.utils.image import resize_bool_map, top_percentile_mean, upsample_map


class QuadtreePredictor:
    def __init__(
        self,
        artifacts: TrainingArtifacts,
        gate_alpha: float,
        gate_beta: float,
        gate_strength: float,
        image_score_percentile: float,
        query_chunk_size: int,
    ) -> None:
        self.artifacts = artifacts
        self.image_score_percentile = image_score_percentile
        self.query_chunk_size = query_chunk_size
        layer_order = list(artifacts.layer_stats.keys())
        self.fusion = SoftGateFusion(layer_order=layer_order, alpha=gate_alpha, beta=gate_beta, strength=gate_strength)

    def predict_batch(
        self,
        extractor: FeaturePyramidExtractor,
        images: torch.Tensor,
        device: str,
        use_pruning: bool = False,
    ) -> List[PredictionResult]:
        extractor.eval()
        with torch.no_grad():
            pyramid = extractor(images.to(device))

        results = []
        top_down_names = pyramid.topology.top_down_names()
        bottom_up_names = pyramid.topology.bottom_up_names()

        for batch_index in range(pyramid.batch_size):
            raw_maps = {}
            normalized_maps = {}
            active_mask = None

            for layer_name in top_down_names:
                layer = pyramid[layer_name]
                height, width = layer.spatial_shape
                features = layer.flatten_single(batch_index).detach().cpu().numpy().astype(np.float32)

                if use_pruning and active_mask is not None:
                    current_mask = resize_bool_map(active_mask, (height, width)).reshape(-1)
                else:
                    current_mask = np.ones(height * width, dtype=bool)

                raw = np.zeros((height * width,), dtype=np.float32)
                if current_mask.any():
                    queried = self.artifacts.memory_repository.query(
                        layer_name,
                        features[current_mask],
                        chunk_size=self.query_chunk_size,
                    )
                    raw[current_mask] = queried
                raw_map = raw.reshape(height, width)
                raw_maps[layer_name] = raw_map

                stats = self.artifacts.layer_stats[layer_name]
                normalized_maps[layer_name] = stats.normalize(raw_map)
                if use_pruning:
                    active_mask = raw_map > stats.split_threshold

            ordered_maps = {name: normalized_maps[name] for name in bottom_up_names}
            adjusted_maps = self.fusion.apply(ordered_maps)
            leaf_map = adjusted_maps[bottom_up_names[0]]
            heatmap = upsample_map(leaf_map, images.shape[-2:], mode="bilinear").astype(np.float32)
            results.append(
                PredictionResult(
                    heatmap=heatmap,
                    image_score=top_percentile_mean(heatmap, self.image_score_percentile),
                    raw_maps=raw_maps,
                    normalized_maps=normalized_maps,
                    adjusted_maps=adjusted_maps,
                )
            )
        return results
