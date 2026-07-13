from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader

from quadtree_ad.config.schema import RootConfig
from quadtree_ad.features.backbone import FeaturePyramidExtractor
from quadtree_ad.pipeline.artifacts import TrainingArtifacts
from quadtree_ad.pipeline.predictor import QuadtreePredictor
from quadtree_ad.pipeline.trainer import QuadtreeTrainer
from quadtree_ad.sampling.density_aware_lsh import DensityAwareLSHSampler
from quadtree_ad.utils.env import resolve_device


class QuadtreeAnomalyModel:
    def __init__(self, config: RootConfig) -> None:
        self.config = config
        self.device = resolve_device(config.experiment.device)
        self.extractor = FeaturePyramidExtractor(
            backbone_name=config.backbone.name,
            feature_layers=config.backbone.feature_layers,
            pretrained=config.backbone.pretrained,
            add_root_layer=config.backbone.add_root_layer,
            root_max_size=config.backbone.root_max_size,
            root_name=config.backbone.root_name,
        ).to(self.device)
        self.extractor.eval()
        self.sampler = DensityAwareLSHSampler(
            num_tables=config.sampling.num_tables,
            num_rff=config.sampling.num_rff,
            sigma=config.sampling.sigma,
            random_state=config.experiment.seed,
        )
        self.artifacts: Optional[TrainingArtifacts] = None

    def _build_trainer(self) -> QuadtreeTrainer:
        return QuadtreeTrainer(
            sampler=self.sampler,
            knn_k=self.config.memory.knn_k,
            metric=self.config.memory.metric,
            query_chunk_size=self.config.memory.query_chunk_size,
            candidate_budget_per_image=self.config.sampling.candidate_budget_per_image,
            bank_size_per_layer=self.config.sampling.bank_size_per_layer,
            stats_budget_per_batch=self.config.sampling.stats_budget_per_batch,
            std_factor=self.config.inference.std_factor,
            random_state=self.config.experiment.seed,
        )

    def _build_predictor(self) -> QuadtreePredictor:
        if self.artifacts is None:
            raise RuntimeError("Model artifacts are not initialized. Run fit() or load() first.")
        return QuadtreePredictor(
            artifacts=self.artifacts,
            gate_alpha=self.config.inference.gate_alpha,
            gate_beta=self.config.inference.gate_beta,
            gate_strength=self.config.inference.gate_strength,
            image_score_percentile=self.config.inference.image_score_percentile,
            query_chunk_size=self.config.memory.query_chunk_size,
        )

    def fit(self, loader: DataLoader, progress_callback=None) -> TrainingArtifacts:
        trainer = self._build_trainer()
        self.artifacts = trainer.fit_with_progress(self.extractor, loader, device=self.device, progress_callback=progress_callback)
        return self.artifacts

    def predict_batch(self, images: torch.Tensor, use_pruning: Optional[bool] = None):
        predictor = self._build_predictor()
        return predictor.predict_batch(
            self.extractor,
            images,
            device=self.device,
            use_pruning=self.config.inference.use_pruning if use_pruning is None else use_pruning,
        )

    def save(self, output_path: str) -> None:
        payload = {
            "config": asdict(self.config),
            "extractor_state_dict": self.extractor.state_dict(),
            "artifacts": None if self.artifacts is None else self.artifacts.to_state(),
        }
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, output_path)

    @classmethod
    def load(cls, checkpoint_path: str, device: Optional[str] = None) -> "QuadtreeAnomalyModel":
        payload = torch.load(checkpoint_path, map_location="cpu")
        config = RootConfig.from_dict(payload["config"])
        if device is not None:
            config.experiment.device = device
        model = cls(config)
        model.extractor.load_state_dict(payload["extractor_state_dict"])
        model.extractor.to(model.device)
        model.extractor.eval()
        if payload["artifacts"] is not None:
            model.artifacts = TrainingArtifacts.from_state(payload["artifacts"])
        return model
