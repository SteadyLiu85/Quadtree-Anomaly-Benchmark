from collections import defaultdict
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from quadtree_ad.features.backbone import FeaturePyramidExtractor
from quadtree_ad.memory.bank import LayerMemoryBank, MemoryRepository
from quadtree_ad.pipeline.artifacts import TrainingArtifacts
from quadtree_ad.sampling.base import FeatureSampler
from quadtree_ad.scoring.statistics import RunningStats


class QuadtreeTrainer:
    def __init__(
        self,
        sampler: FeatureSampler,
        knn_k: int,
        metric: str,
        query_chunk_size: int,
        candidate_budget_per_image: Optional[Dict[str, int]] = None,
        bank_size_per_layer: Optional[Dict[str, int]] = None,
        stats_budget_per_batch: Optional[Dict[str, int]] = None,
        std_factor: float = 3.0,
        random_state: int = 42,
    ) -> None:
        self.sampler = sampler
        self.knn_k = knn_k
        self.metric = metric
        self.query_chunk_size = query_chunk_size
        self.candidate_budget_per_image = candidate_budget_per_image or {}
        self.bank_size_per_layer = bank_size_per_layer or {}
        self.stats_budget_per_batch = stats_budget_per_batch or {}
        self.std_factor = std_factor
        self.rng = np.random.default_rng(random_state)

    def _sample_feature_rows(self, features: np.ndarray, budget: Optional[int]) -> np.ndarray:
        if budget is None or budget <= 0 or len(features) <= budget:
            return features
        indices = self.sampler.sample_indices(features, budget)
        return features[indices]

    def fit_with_progress(
        self,
        extractor: FeaturePyramidExtractor,
        loader: DataLoader,
        device: str,
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
    ) -> TrainingArtifacts:
        candidates: Dict[str, List[np.ndarray]] = defaultdict(list)
        extractor.eval()
        total_batches = len(loader)

        with torch.no_grad():
            for batch_index, batch in enumerate(loader, 1):
                images = batch["image"].to(device)
                pyramid = extractor(images)
                for layer_name, layer in pyramid.items():
                    batch_features = layer.flatten_batch().detach().cpu().numpy().astype(np.float32)
                    budget = self.candidate_budget_per_image.get(layer_name)
                    for sample in batch_features:
                        sampled = self._sample_feature_rows(sample, budget)
                        candidates[layer_name].append(sampled.astype(np.float16))
                if progress_callback is not None:
                    progress_callback("collect_candidates", batch_index, total_batches)

        layer_banks = []
        for layer_name, chunks in candidates.items():
            merged = np.concatenate(chunks, axis=0).astype(np.float32)
            budget = self.bank_size_per_layer.get(layer_name)
            sampled = self._sample_feature_rows(merged, budget).astype(np.float32)
            layer_banks.append(LayerMemoryBank(name=layer_name, features=sampled))

        memory_repository = MemoryRepository(layer_banks=layer_banks, knn_k=self.knn_k, metric=self.metric)
        layer_stats = {bank.name: RunningStats() for bank in layer_banks}

        with torch.no_grad():
            for batch_index, batch in enumerate(loader, 1):
                images = batch["image"].to(device)
                pyramid = extractor(images)
                for layer_name, layer in pyramid.items():
                    features = layer.flatten_batch().reshape(-1, layer.channels).detach().cpu().numpy().astype(np.float32)
                    stats_budget = self.stats_budget_per_batch.get(layer_name)
                    if stats_budget is not None and len(features) > stats_budget:
                        indices = self.rng.choice(len(features), size=stats_budget, replace=False)
                        features = features[np.sort(indices)]
                    distances = memory_repository.query(layer_name, features, chunk_size=self.query_chunk_size)
                    layer_stats[layer_name].update(distances)
                if progress_callback is not None:
                    progress_callback("estimate_thresholds", batch_index, total_batches)

        finalized = {name: stats.finalize(self.std_factor) for name, stats in layer_stats.items()}
        return TrainingArtifacts(memory_repository=memory_repository, layer_stats=finalized)
