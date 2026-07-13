import math
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def denormalize_image(image_tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN, dtype=image_tensor.dtype, device=image_tensor.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, dtype=image_tensor.dtype, device=image_tensor.device)[:, None, None]
    image = (image_tensor * std + mean).clamp(0.0, 1.0)
    return image.permute(1, 2, 0).cpu().numpy()


def upsample_map(score_map: np.ndarray, size: Iterable[int], mode: str = "bilinear") -> np.ndarray:
    tensor = torch.from_numpy(score_map).float()[None, None]
    kwargs = {"size": tuple(size), "mode": mode}
    if mode != "nearest":
        kwargs["align_corners"] = False
    upsampled = F.interpolate(tensor, **kwargs)
    return upsampled.squeeze(0).squeeze(0).cpu().numpy()


def resize_bool_map(mask: np.ndarray, size: Iterable[int]) -> np.ndarray:
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    resized = F.interpolate(tensor, size=tuple(size), mode="nearest")
    return resized.squeeze(0).squeeze(0).cpu().numpy() > 0.5


def top_percentile_mean(score_map: np.ndarray, percentile: float) -> float:
    flat = score_map.reshape(-1)
    if flat.size == 0:
        return 0.0
    keep = max(1, int(math.ceil(flat.size * max(0.0, 100.0 - percentile) / 100.0)))
    topk = np.partition(flat, -keep)[-keep:]
    return float(np.mean(topk))


def minmax_normalize(score_map: np.ndarray) -> np.ndarray:
    low = float(score_map.min())
    high = float(score_map.max())
    if high - low < 1e-8:
        return np.zeros_like(score_map, dtype=np.float32)
    return ((score_map - low) / (high - low)).astype(np.float32)


def colormap(score_map: np.ndarray) -> np.ndarray:
    x = minmax_normalize(score_map)
    red = np.clip(1.5 * x - 0.1, 0.0, 1.0)
    green = np.clip(1.5 - np.abs(2.0 * x - 1.0) * 2.0, 0.0, 1.0)
    blue = np.clip(1.2 - 1.5 * x, 0.0, 1.0)
    return np.stack([red, green, blue], axis=-1)


def ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8:
        image = np.clip(image * 255.0 if image.max() <= 1.0 else image, 0.0, 255.0).astype(np.uint8)
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    return image


def threshold_score_map(score_map: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    normalized = minmax_normalize(score_map)
    return normalized >= threshold


def overlay_binary_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (255, 0, 0),
    alpha: float = 0.45,
) -> np.ndarray:
    base = ensure_rgb_uint8(image).astype(np.float32)
    overlay = base.copy()
    mask_bool = mask.astype(bool)
    if mask_bool.ndim == 3:
        mask_bool = mask_bool.squeeze()
    color_array = np.asarray(color, dtype=np.float32)
    overlay[mask_bool] = (1.0 - alpha) * overlay[mask_bool] + alpha * color_array
    return np.clip(overlay, 0.0, 255.0).astype(np.uint8)


def draw_mask_border(
    image: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (255, 255, 0),
) -> np.ndarray:
    canvas = ensure_rgb_uint8(image).copy()
    mask_bool = mask.astype(bool)
    if mask_bool.ndim == 3:
        mask_bool = mask_bool.squeeze()
    border = np.zeros_like(mask_bool, dtype=bool)
    border[1:, :] |= mask_bool[1:, :] != mask_bool[:-1, :]
    border[:-1, :] |= mask_bool[:-1, :] != mask_bool[1:, :]
    border[:, 1:] |= mask_bool[:, 1:] != mask_bool[:, :-1]
    border[:, :-1] |= mask_bool[:, :-1] != mask_bool[:, 1:]
    canvas[border] = np.asarray(color, dtype=np.uint8)
    return canvas


def stack_panels(
    panels: List[Tuple[str, np.ndarray]],
    columns: int = 3,
    panel_size: Optional[Tuple[int, int]] = None,
    header_height: int = 28,
    gap: int = 8,
) -> Image.Image:
    prepared = []
    for title, image in panels:
        pil_image = Image.fromarray(ensure_rgb_uint8(image))
        if panel_size is not None:
            pil_image = pil_image.resize(panel_size, Image.BILINEAR)
        prepared.append((title, pil_image))

    if not prepared:
        raise ValueError("No panels provided.")

    panel_width, panel_height = prepared[0][1].size
    rows = int(math.ceil(len(prepared) / columns))
    canvas_width = columns * panel_width + (columns - 1) * gap
    canvas_height = rows * (panel_height + header_height) + (rows - 1) * gap
    canvas = Image.new("RGB", (canvas_width, canvas_height), color=(18, 18, 18))

    try:
        from PIL import ImageDraw
        draw = ImageDraw.Draw(canvas)
    except Exception:
        draw = None

    for idx, (title, panel) in enumerate(prepared):
        row = idx // columns
        col = idx % columns
        x = col * (panel_width + gap)
        y = row * (panel_height + header_height + gap)
        canvas.paste(panel, (x, y + header_height))
        if draw is not None:
            draw.text((x + 4, y + 4), title, fill=(240, 240, 240))

    return canvas


def save_overlay(image_tensor: torch.Tensor, score_map: np.ndarray, output_path: str, alpha: float = 0.45) -> None:
    image = denormalize_image(image_tensor)
    heat = colormap(score_map)
    overlay = np.clip((1.0 - alpha) * image + alpha * heat, 0.0, 1.0)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((overlay * 255.0).astype(np.uint8)).save(output_path)


def save_grayscale_map(score_map: np.ndarray, output_path: str) -> None:
    normalized = minmax_normalize(score_map)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((normalized * 255.0).astype(np.uint8)).save(output_path)
