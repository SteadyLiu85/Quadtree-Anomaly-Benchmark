from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_image_metrics(labels: List[int], scores: List[float]) -> Dict[str, Optional[float]]:
    labels_array = np.asarray(labels, dtype=np.int32)
    scores_array = np.asarray(scores, dtype=np.float32)
    if len(np.unique(labels_array)) < 2:
        return {"image_auroc": None, "image_ap": None, "instance_auroc": None}
    return {
        "image_auroc": float(roc_auc_score(labels_array, scores_array)),
        "image_ap": float(average_precision_score(labels_array, scores_array)),
        "instance_auroc": float(roc_auc_score(labels_array, scores_array)),
    }


def _compute_binary_metrics(labels: np.ndarray, scores: np.ndarray, prefix: str) -> Dict[str, Optional[float]]:
    if labels.size == 0 or len(np.unique(labels)) < 2:
        return {"%s_auroc" % prefix: None, "%s_ap" % prefix: None}
    return {
        "%s_auroc" % prefix: float(roc_auc_score(labels, scores)),
        "%s_ap" % prefix: float(average_precision_score(labels, scores)),
    }


def compute_pixel_metrics(
    masks: List[np.ndarray],
    heatmaps: List[np.ndarray],
    image_labels: Optional[List[int]] = None,
) -> Dict[str, Optional[float]]:
    if not masks:
        return {
            "pixel_auroc": None,
            "pixel_ap": None,
            "full_pixel_auroc": None,
            "full_pixel_ap": None,
            "anomaly_pixel_auroc": None,
            "anomaly_pixel_ap": None,
        }

    flat_masks = np.concatenate([mask.reshape(-1) for mask in masks], axis=0).astype(np.uint8)
    flat_scores = np.concatenate([heatmap.reshape(-1) for heatmap in heatmaps], axis=0).astype(np.float32)
    metrics = _compute_binary_metrics(flat_masks, flat_scores, "pixel")
    metrics["full_pixel_auroc"] = metrics["pixel_auroc"]
    metrics["full_pixel_ap"] = metrics["pixel_ap"]

    anomaly_metrics = {"anomaly_pixel_auroc": None, "anomaly_pixel_ap": None}
    if image_labels is not None:
        anomaly_masks = [mask for mask, label in zip(masks, image_labels) if int(label) == 1]
        anomaly_heatmaps = [heatmap for heatmap, label in zip(heatmaps, image_labels) if int(label) == 1]
        if anomaly_masks:
            flat_anomaly_masks = np.concatenate([mask.reshape(-1) for mask in anomaly_masks], axis=0).astype(np.uint8)
            flat_anomaly_scores = np.concatenate([heatmap.reshape(-1) for heatmap in anomaly_heatmaps], axis=0).astype(np.float32)
            anomaly_metrics = _compute_binary_metrics(flat_anomaly_masks, flat_anomaly_scores, "anomaly_pixel")

    metrics.update(anomaly_metrics)
    return metrics
