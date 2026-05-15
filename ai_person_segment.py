#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from rembg import new_session, remove


@dataclass(frozen=True)
class DamageOptions:
    amount: float = 1.0
    edge_amount: float = 1.0
    source_amount: float = 1.0
    random_amount: float = 1.0
    shape_mix: float = 0.45
    hole_scale: float = 1.0
    roughness: float = 1.0
    pixelation: float = 0.35
    softness: float = 0.0
    seed: float = 0.0


_SESSION_CACHE = {}


def get_session(model_name: str = "u2netp"):
    if model_name not in _SESSION_CACHE:
        _SESSION_CACHE[model_name] = new_session(model_name)
    return _SESSION_CACHE[model_name]


def cover_resize(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    target_w, target_h = size
    src_w, src_h = img.size
    src_ratio = src_w / src_h
    target_ratio = target_w / target_h

    if src_ratio > target_ratio:
        new_h = target_h
        new_w = int(new_h * src_ratio)
    else:
        new_w = target_w
        new_h = int(new_w / src_ratio)

    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = max(0, (new_w - target_w) // 2)
    top = max(0, (new_h - target_h) // 2)
    return resized.crop((left, top, left + target_w, top + target_h))


def block_noise(h: int, w: int, cells: float, seed: float) -> np.ndarray:
    gh = max(2, int(cells))
    gw = max(2, int(cells * w / max(1, h)))
    yy, xx = np.mgrid[0:gh, 0:gw]
    n = np.sin(xx * 12.9898 + yy * 78.233 + seed * 19.19) * 43758.5453
    n = n - np.floor(n)
    iy = np.minimum((np.arange(h) * gh / h).astype(np.int32), gh - 1)
    ix = np.minimum((np.arange(w) * gw / w).astype(np.int32), gw - 1)
    return n[iy[:, None], ix[None, :]].astype(np.float32)


def smooth_noise(h: int, w: int, cells: float, seed: float, blur: float) -> np.ndarray:
    noise = block_noise(h, w, cells, seed)
    return cv2.GaussianBlur(noise, (0, 0), blur).astype(np.float32)


def normalize01(field: np.ndarray) -> np.ndarray:
    low = float(field.min())
    high = float(field.max())
    if high - low < 1e-6:
        return np.zeros_like(field, dtype=np.float32)
    return ((field - low) / (high - low)).astype(np.float32)


def damage_mask(mask: np.ndarray, fg_rgb: np.ndarray, options: DamageOptions | None = None) -> np.ndarray:
    options = options or DamageOptions()
    h, w = mask.shape
    amount = float(np.clip(options.amount, 0.0, 2.0))
    edge_amount = float(np.clip(options.edge_amount, 0.0, 2.0))
    source_amount = float(np.clip(options.source_amount, 0.0, 2.0))
    random_amount = float(np.clip(options.random_amount, 0.0, 2.0))
    shape_mix = float(np.clip(options.shape_mix, 0.0, 1.0))
    hole_scale = float(np.clip(options.hole_scale, 0.35, 2.5))
    roughness = float(np.clip(options.roughness, 0.0, 2.0))
    pixelation = float(np.clip(options.pixelation, 0.0, 1.6))
    softness = float(np.clip(options.softness, 0.0, 1.5))
    seed = float(options.seed)

    threshold_block = block_noise(h, w, 44 * roughness + 8, 30.4 + seed * 3.1)
    threshold_smooth = smooth_noise(h, w, 28 / hole_scale, 33.9 + seed * 2.2, max(1.0, min(h, w) * 0.007))
    threshold_noise = normalize01(shape_mix * threshold_block + (1.0 - shape_mix) * threshold_smooth) - 0.5
    edge_uncertainty = np.clip(1.0 - np.abs(mask - 0.5) * 2.8, 0.0, 1.0)
    base = (mask > (0.42 + threshold_noise * edge_uncertainty * edge_amount * (0.10 + roughness * 0.08))).astype(np.float32)

    inside_dist = cv2.distanceTransform((base * 255).astype(np.uint8), cv2.DIST_L2, 5)
    edge_zone = np.exp(-inside_dist / max(1.0, min(h, w) * 0.025)).astype(np.float32)
    uncertain_mask = 1.0 - np.clip(np.abs(mask - 0.5) * 2.0, 0.0, 1.0)

    rgb = fg_rgb.astype(np.float32) / 255.0
    luma = (rgb[:, :, 0] * 0.2126 + rgb[:, :, 1] * 0.7152 + rgb[:, :, 2] * 0.0722).astype(np.float32)
    local_mean = cv2.GaussianBlur(luma, (0, 0), max(2.0, min(h, w) * 0.015))
    local_contrast = cv2.GaussianBlur(np.abs(luma - local_mean), (0, 0), max(1.0, min(h, w) * 0.008))
    low_contrast = 1.0 - cv2.normalize(local_contrast, None, 0.0, 1.0, cv2.NORM_MINMAX)
    highlights = np.clip((luma - 0.62) / 0.28, 0.0, 1.0)
    fragile = np.clip(
        source_amount * (0.38 * highlights + 0.30 * low_contrast + 0.18 * uncertain_mask)
        + edge_amount * 0.16 * edge_zone,
        0.0,
        1.0,
    )

    large_cells = max(3.0, 7.0 / hole_scale)
    mid_cells = max(6.0, 20.0 / hole_scale)
    small_cells = max(18.0, 56.0 / max(0.55, hole_scale))

    broad = smooth_noise(h, w, large_cells, 2.3 + seed, max(2.0, min(h, w) * 0.018 * hole_scale))
    mid_block = block_noise(h, w, mid_cells, 8.7 + seed * 1.7)
    mid_soft = smooth_noise(h, w, mid_cells, 9.9 + seed * 1.3, max(1.0, min(h, w) * 0.006 * hole_scale))
    coarse_block = block_noise(h, w, max(4.0, 12.0 / hole_scale), 14.1 + seed * 2.3)
    coarse_soft = smooth_noise(h, w, max(4.0, 10.0 / hole_scale), 17.1 + seed * 2.0, max(2.0, min(h, w) * 0.012 * hole_scale))
    fine = block_noise(h, w, small_cells * (0.75 + roughness * 0.45), 23.6 + seed * 4.1)

    organic_field = normalize01(0.52 * broad + 0.30 * mid_soft + 0.18 * coarse_soft)
    blocky_field = normalize01(0.30 * broad + 0.32 * mid_block + 0.26 * coarse_block + 0.12 * fine)
    shape_field = normalize01((1.0 - shape_mix) * organic_field + shape_mix * blocky_field)
    damage_field = normalize01(shape_field * (0.52 + 0.78 * fragile))

    edge_kernel_size = max(3, int(min(h, w) * (0.006 + 0.008 * hole_scale)))
    edge_shape = cv2.MORPH_RECT if shape_mix > 0.55 else cv2.MORPH_ELLIPSE
    edge_kernel = cv2.getStructuringElement(edge_shape, (edge_kernel_size, edge_kernel_size))
    edge_ring = base - cv2.erode(base.astype(np.uint8), edge_kernel, iterations=1).astype(np.float32)

    # Cutout damage can move between organic mask mistakes and hard old-software threshold errors.
    global_shift = (1.0 - amount) * 0.14
    edge_bites = (
        (damage_field + shape_mix * 0.20 * mid_block + roughness * 0.08 * fine)
        > (0.73 + global_shift - edge_amount * 0.16 + 0.18 * (1.0 - edge_zone))
    ) & (edge_ring > 0.0)
    interior_voids = (
        (damage_field > (0.71 + global_shift - source_amount * 0.10 - amount * 0.03))
        & (fragile > max(0.22, 0.40 - source_amount * 0.08))
        & (inside_dist > min(h, w) * (0.018 + 0.018 * hole_scale))
    )
    random_block = block_noise(h, w, max(8.0, 18.0 / hole_scale), 41.2 + seed)
    random_soft = smooth_noise(h, w, max(5.0, 14.0 / hole_scale), 43.6 + seed, max(1.5, min(h, w) * 0.010 * hole_scale))
    random_field = normalize01((1.0 - shape_mix) * random_soft + shape_mix * random_block + roughness * 0.18 * fine)
    random_voids = (
        (random_field > (0.88 + global_shift - random_amount * 0.12))
        & (inside_dist > min(h, w) * (0.032 + 0.018 * hole_scale))
        & (coarse_block < 0.52)
    )

    damaged = base.copy()
    damaged[edge_bites | interior_voids | random_voids] = 0.0

    # Larger missing islands are source-driven. Shape controls whether they feel blobby or digital.
    island_texture = normalize01(
        (1.0 - shape_mix) * smooth_noise(h, w, max(7.0, 22.0 / hole_scale), 53.8 + seed, max(2.0, min(h, w) * 0.014 * hole_scale))
        + shape_mix * block_noise(h, w, max(10.0, 32.0 / hole_scale), 53.8 + seed * 1.4)
    )
    island_field = normalize01(0.66 * damage_field * fragile + 0.34 * island_texture)
    islands = (
        (island_field > (0.66 + global_shift - source_amount * 0.10))
        & (inside_dist > min(h, w) * (0.024 + 0.018 * hole_scale))
    ).astype(np.uint8)
    island_kernel_size = max(3, int(min(h, w) * 0.004 * hole_scale))
    island_shape = cv2.MORPH_RECT if shape_mix > 0.60 else cv2.MORPH_ELLIPSE
    island_kernel = cv2.getStructuringElement(island_shape, (island_kernel_size, island_kernel_size))
    islands = cv2.morphologyEx(islands, cv2.MORPH_OPEN, island_kernel, iterations=1)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(islands, 8)
    min_area = max(45, int(h * w * 0.00030 * hole_scale))
    max_area = h * w * (0.030 + 0.030 * min(1.0, hole_scale))
    for label in range(1, num):
        area = stats[label, cv2.CC_STAT_AREA]
        if min_area <= area <= max_area:
            damaged[labels == label] = 0.0

    # Add small notches on the contour; rectangular only when the digital/pixel controls are high.
    notch_shape = cv2.MORPH_RECT if shape_mix + pixelation > 0.85 else cv2.MORPH_ELLIPSE
    notch_w = max(2, int(2 + roughness * 2 + pixelation * 2))
    notch_h = max(3, int(3 + roughness * 3 + hole_scale * 2))
    notch_kernel = cv2.getStructuringElement(notch_shape, (notch_w, notch_h))
    notches = ((fine > 0.93 - random_amount * 0.035 - roughness * 0.035) & (edge_ring > 0)).astype(np.uint8)
    notches = cv2.dilate(notches, notch_kernel, iterations=1)
    damaged[notches > 0] = 0.0

    if pixelation > 0.05:
        pixel = max(2, int(min(h, w) * (0.0012 + 0.0028 * pixelation) * (0.65 + shape_mix)))
        small = cv2.resize(
            damaged.astype(np.uint8),
            (max(1, w // pixel), max(1, h // pixel)),
            interpolation=cv2.INTER_NEAREST,
        )
        damaged = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    close_shape = cv2.MORPH_RECT if shape_mix > 0.65 else cv2.MORPH_ELLIPSE
    close_kernel = cv2.getStructuringElement(close_shape, (3, 3))
    damaged = cv2.morphologyEx(damaged.astype(np.uint8), cv2.MORPH_CLOSE, close_kernel, iterations=1)
    alpha = damaged.astype(np.float32)
    if softness > 0.02:
        alpha = cv2.GaussianBlur(alpha, (0, 0), 0.35 + softness * 1.6)
        alpha = np.clip(alpha, 0.0, 1.0)
    return alpha


def extract_person_mask(fg_img: Image.Image, model_name: str = "u2netp") -> np.ndarray:
    session = get_session(model_name)
    cutout = remove(fg_img, session=session)
    mask = np.asarray(cutout.convert("RGBA"))[:, :, 3].astype(np.float32) / 255.0
    return cv2.GaussianBlur(mask, (0, 0), 1.2)


def segment_person(
    fg_img: Image.Image,
    options: DamageOptions | None = None,
    model_name: str = "u2netp",
) -> np.ndarray:
    mask = extract_person_mask(fg_img, model_name)
    fg_rgb = np.asarray(fg_img).astype(np.uint8)
    return damage_mask(mask, fg_rgb, options)


def compose_with_mask(
    foreground: Image.Image,
    background: Image.Image,
    mask: np.ndarray,
    options: DamageOptions | None = None,
) -> tuple[Image.Image, Image.Image]:
    fg_img = ImageOps.exif_transpose(foreground).convert("RGB")
    bg_img = ImageOps.exif_transpose(background).convert("RGB")
    bg_img = cover_resize(bg_img, fg_img.size)

    fg = np.asarray(fg_img).astype(np.uint8)
    bg = np.asarray(bg_img).astype(np.uint8)
    alpha = damage_mask(mask, fg, options)

    composite = (
        fg.astype(np.float32) * alpha[:, :, None]
        + bg.astype(np.float32) * (1.0 - alpha[:, :, None])
    ).astype(np.uint8)

    rgba = np.dstack([fg, np.clip(alpha * 255, 0, 255).astype(np.uint8)])
    return Image.fromarray(composite, "RGB"), Image.fromarray(rgba, "RGBA")


def compose_cutout(
    foreground: Image.Image,
    background: Image.Image,
    options: DamageOptions | None = None,
    model_name: str = "u2netp",
) -> tuple[Image.Image, Image.Image]:
    fg_img = ImageOps.exif_transpose(foreground).convert("RGB")
    bg_img = ImageOps.exif_transpose(background).convert("RGB")
    mask = extract_person_mask(fg_img, model_name)
    return compose_with_mask(fg_img, bg_img, mask, options)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--foreground", required=True)
    parser.add_argument("--background", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--alpha-output")
    parser.add_argument("--amount", type=float, default=1.0)
    parser.add_argument("--edge-amount", type=float, default=1.0)
    parser.add_argument("--source-amount", type=float, default=1.0)
    parser.add_argument("--random-amount", type=float, default=1.0)
    parser.add_argument("--shape-mix", type=float, default=0.45)
    parser.add_argument("--hole-scale", type=float, default=1.0)
    parser.add_argument("--roughness", type=float, default=1.0)
    parser.add_argument("--pixelation", type=float, default=0.35)
    parser.add_argument("--softness", type=float, default=0.0)
    parser.add_argument("--seed", type=float, default=0.0)
    args = parser.parse_args()

    fg_img = ImageOps.exif_transpose(Image.open(args.foreground)).convert("RGB")
    bg_img = ImageOps.exif_transpose(Image.open(args.background)).convert("RGB")
    options = DamageOptions(
        amount=args.amount,
        edge_amount=args.edge_amount,
        source_amount=args.source_amount,
        random_amount=args.random_amount,
        shape_mix=args.shape_mix,
        hole_scale=args.hole_scale,
        roughness=args.roughness,
        pixelation=args.pixelation,
        softness=args.softness,
        seed=args.seed,
    )
    composite, alpha_image = compose_cutout(fg_img, bg_img, options)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    composite.save(output)

    if args.alpha_output:
        alpha_output = Path(args.alpha_output)
        alpha_output.parent.mkdir(parents=True, exist_ok=True)
        alpha_image.save(alpha_output)


if __name__ == "__main__":
    main()
