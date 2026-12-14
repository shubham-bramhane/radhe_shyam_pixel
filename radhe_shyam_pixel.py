"""Radhe Shyam — Interactive Mouse-Tracking LED Pixel Matrix (2K Native, 21s)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageFilter
import pygame

# ---------------- SETTINGS ----------------
W, H = 1440, 1420
CELL = 12
COLS, ROWS = 118, 112          # 1416 x 1344 glowing LED grid inside 1440 x 1420
GRID_W, GRID_H = COLS * CELL, ROWS * CELL
FPS = 60
BG = (3, 3, 9)
CYCLE_SEC = 21.0
SOURCE_ART = Path(__file__).resolve().parent / "radhe_shyam_source.png"
# ------------------------------------------

THEMES: list[dict[str, object]] = [
    {
        "name": "Vrindavan Gold",
        "tint": (255, 226, 178),
        "tint_mix": 0.0,
        "wave": (255, 224, 132),
        "flute_a": (255, 214, 102),
        "flute_b": (68, 228, 255),
        "cursor": (255, 224, 138),
        "flare": (255, 206, 118),
    },
    {
        "name": "Peacock Moonlight",
        "tint": (152, 228, 255),
        "tint_mix": 0.24,
        "wave": (118, 245, 255),
        "flute_a": (92, 248, 232),
        "flute_b": (255, 218, 128),
        "cursor": (138, 244, 255),
        "flare": (132, 226, 255),
    },
    {
        "name": "Saffron Bhakti",
        "tint": (255, 168, 86),
        "tint_mix": 0.26,
        "wave": (255, 206, 88),
        "flute_a": (255, 188, 72),
        "flute_b": (255, 98, 72),
        "cursor": (255, 202, 104),
        "flare": (255, 178, 92),
    },
]


@dataclass
class EyePatch:
    y0: int                    # Row slice start in 118x112 grid
    y1: int                    # Row slice end in 118x112 grid
    x0: int                    # Col slice start in 118x112 grid
    x1: int                    # Col slice end in 118x112 grid
    bg_2x: np.ndarray          # (2*H_p, 2*W_p, 3) float32 background patch
    u: np.ndarray              # (2*H_p, 2*W_p) local X relative to eye center
    v: np.ndarray              # (2*H_p, 2*W_p) local Y relative to eye center
    aperture: np.ndarray       # (2*H_p, 2*W_p) feathered almond eye mask (0..1)
    sclera_rgb: np.ndarray     # (2*H_p, 2*W_p, 3) shaded eyeball sclera color
    rx: float
    ry_top: float
    ry_bot: float


@dataclass
class PixelMatrixAssets:
    kernels: np.ndarray        # (16, CELL, CELL) uint16 scaled 0..256
    base_rgb: np.ndarray       # (ROWS, COLS, 3) float32
    lum: np.ndarray            # (ROWS, COLS) float32
    krishna_mask: np.ndarray   # (ROWS, COLS) float32
    nx: np.ndarray             # (ROWS, COLS) float32 (-1..1)
    ny: np.ndarray             # (ROWS, COLS) float32 (-1..1)
    dist_c: np.ndarray         # (ROWS, COLS) float32 radial from flute center
    phase: np.ndarray          # (ROWS, COLS) float32
    eyes: list[EyePatch]
    embers: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _smoothstep(x: float) -> float:
    u = max(0.0, min(1.0, x))
    return u * u * (3.0 - 2.0 * u)


def _build_led_kernels(levels: int = 16, cell: int = CELL) -> np.ndarray:
    """Precompute anti-aliased circular LED pixel kernels with dark grid spacing."""
    yy, xx = np.mgrid[0:cell, 0:cell].astype(np.float32)
    c = (cell - 1) * 0.5
    dist = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    kernels = np.zeros((levels, cell, cell), dtype=np.uint16)
    for lv in range(1, levels):
        rad = 0.75 + (cell * 0.455 - 0.75) * (lv / (levels - 1))
        aa = np.clip(rad + 0.65 - dist, 0.0, 1.0)
        core = 0.78 + 0.22 * np.clip(1.0 - (dist / max(0.5, rad)) ** 2, 0.0, 1.0)
        kernels[lv] = np.clip(aa * core * 256.0, 0, 256).astype(np.uint16)
    return kernels


def _build_eye_patch(rgb_2x: np.ndarray, cx_grid: float, cy_grid: float, rx_grid: float) -> EyePatch:
    """Precompute supersampled 2x eyeball sclera & almond mask for one eye."""
    x0 = max(0, int(math.floor(cx_grid - rx_grid - 2)))
    x1 = min(COLS, int(math.ceil(cx_grid + rx_grid + 2)))
    y0 = max(0, int(math.floor(cy_grid - 6)))
    y1 = min(ROWS, int(math.ceil(cy_grid + 7)))

    bg_2x = rgb_2x[y0 * 2:y1 * 2, x0 * 2:x1 * 2].copy()
    hp2, wp2 = bg_2x.shape[:2]
    gy2, gx2 = np.mgrid[0:hp2, 0:wp2].astype(np.float32)
    u = gx2 - (cx_grid - x0) * 2.0
    v = gy2 - (cy_grid - y0) * 2.0

    rx = rx_grid * 2.0
    ry_top, ry_bot = 6.8, 8.2
    taper = np.clip(1.0 - 0.16 * (u / rx) ** 2, 0.25, 1.0)
    ry_eff = np.where(v < 0.0, ry_top, ry_bot) * taper
    ell = np.sqrt((u / rx) ** 2 + (v / ry_eff) ** 2)
    aperture = np.clip((1.06 - ell) / 0.20, 0.0, 1.0).astype(np.float32)

    # Shaded warm ivory eyeball sclera with subtle upper-lid shadow & 3D curvature
    corner_shade = np.clip(1.0 - 0.28 * (u / rx) ** 2, 0.55, 1.0)
    lid_shadow = np.clip(0.62 + 0.38 * ((v + ry_top * 0.75) / (ry_top + 2.0)), 0.58, 1.0)
    base_sclera = np.array([232.0, 214.0, 186.0], dtype=np.float32)
    sclera_rgb = (base_sclera[None, None, :] * (corner_shade * lid_shadow)[:, :, None]).astype(np.float32)

    return EyePatch(
        y0=y0, y1=y1, x0=x0, x1=x1,
        bg_2x=bg_2x, u=u, v=v,
        aperture=aperture, sclera_rgb=sclera_rgb,
        rx=rx, ry_top=ry_top, ry_bot=ry_bot,
    )


def build_pixel_assets(seed: int = 108) -> PixelMatrixAssets:
    """Load Radhe Shyam artwork into a 118x112 glowing LED dot matrix with eye tracking."""
    if not SOURCE_ART.is_file():
        raise FileNotFoundError(f"Missing Radhe Shyam artwork: {SOURCE_ART}")

    rng = np.random.default_rng(seed)
    img = Image.open(SOURCE_ART).convert("RGB")
    target_ratio = COLS / ROWS
    src_ratio = img.width / img.height
    if src_ratio > target_ratio:
        new_w = int(round(img.height * target_ratio))
        x0 = (img.width - new_w) // 2
        img = img.crop((x0, 0, x0 + new_w, img.height))
    else:
        new_h = int(round(img.width / target_ratio))
        y0 = (img.height - new_h) // 2
        img = img.crop((0, y0, img.width, y0 + new_h))

    img_2x = img.resize((COLS * 2, ROWS * 2), Image.Resampling.LANCZOS)
    rgb_2x = np.clip((np.asarray(img_2x, dtype=np.float32) - 6.0) * 1.18 + 6.0, 0.0, 255.0).astype(np.float32)
    rgb = rgb_2x.reshape(ROWS, 2, COLS, 2, 3).mean(axis=(1, 3)).astype(np.float32)
    lum = np.clip((0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0, 0.0, 1.0)

    ny_g, nx_g = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
    nx = (nx_g / (COLS - 1)) * 2.0 - 1.0
    ny = (ny_g / (ROWS - 1)) * 2.0 - 1.0
    dist_c = np.sqrt((nx * 1.05) ** 2 + (ny - 0.06) ** 2).astype(np.float32)

    # Smooth mask isolating central Krishna silhouette between Radha Rani's eyes
    in_center = np.exp(-((nx / 0.25) ** 4)) * np.clip((ny + 0.42) / 0.25, 0.0, 1.0)
    is_blue_or_saffron = np.clip(
        np.maximum(
            (rgb[:, :, 2] - rgb[:, :, 0]) / 90.0,
            (rgb[:, :, 0] - rgb[:, :, 2]) / 120.0 * (lum > 0.28),
        ),
        0.0,
        1.0,
    )
    k_raw = np.clip(in_center * (0.45 + 0.75 * is_blue_or_saffron), 0.0, 1.0)
    k_img = Image.fromarray(np.clip(k_raw * 255.0, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=3))
    krishna_mask = (np.asarray(k_img, dtype=np.float32) / 255.0).astype(np.float32)

    # Exact calibrated eye positions in 118x112 grid coordinates
    eyes = [
        _build_eye_patch(rgb_2x, cx_grid=32.6, cy_grid=47.0, rx_grid=8.2),
        _build_eye_patch(rgb_2x, cx_grid=85.4, cy_grid=47.0, rx_grid=8.4),
    ]

    # Floating divine Bansuri flute embers (420 particles)
    n_emb = 420
    ex = rng.uniform(W * 0.22, W * 0.78, n_emb).astype(np.float32)
    ey = rng.uniform(40.0, H - 40.0, n_emb).astype(np.float32)
    ev = rng.uniform(28.0, 72.0, n_emb).astype(np.float32)
    es = rng.uniform(2.0, 5.2, n_emb).astype(np.float32)
    ep = rng.uniform(0.0, 2.0 * math.pi, n_emb).astype(np.float32)

    return PixelMatrixAssets(
        kernels=_build_led_kernels(16, CELL),
        base_rgb=rgb,
        lum=lum,
        krishna_mask=krishna_mask,
        nx=nx.astype(np.float32),
        ny=ny.astype(np.float32),
        dist_c=dist_c,
        phase=rng.uniform(0.0, 2.0 * math.pi, (ROWS, COLS)).astype(np.float32),
        eyes=eyes,
        embers=(ex, ey, ev, es, ep),
    )


def _blink_amount(t: float) -> float:
    """Gentle natural eye blink (0=open, 1=closed) roughly every 4.8s."""
    cycle = t % 4.8
    if cycle > 0.22:
        return 0.0
    return math.sin(math.pi * (cycle / 0.22))


def _render_tracked_eyes(assets: PixelMatrixAssets, gx: float, gy: float, blink_k: float) -> tuple[np.ndarray, np.ndarray]:
    """Composite supersampled moving irises & catchlights inside Radha Rani's eyes."""
    rgb = assets.base_rgb.copy()
    dx = max(-1.0, min(1.0, gx)) * 7.8
    dy = max(-1.0, min(1.0, gy)) * 2.6

    r_iris = 8.4
    r_pupil = 3.8
    col_limbal = np.array([22.0, 12.0, 8.0], dtype=np.float32)
    col_iris_dark = np.array([92.0, 42.0, 16.0], dtype=np.float32)
    col_iris_warm = np.array([178.0, 102.0, 40.0], dtype=np.float32)
    col_pupil = np.array([6.0, 4.0, 4.0], dtype=np.float32)
    col_glint = np.array([255.0, 252.0, 238.0], dtype=np.float32)
    col_lid = np.array([105.0, 62.0, 34.0], dtype=np.float32)

    for eye in assets.eyes:
        du = eye.u - dx
        dv = eye.v - dy
        d_iris = np.sqrt(du * du + dv * dv)
        ang = np.arctan2(dv, du)

        # Warm chestnut-amber iris color with lower crescent highlight + radial fiber texture
        fiber = 0.88 + 0.14 * np.sin(ang * 14.0)
        crescent = np.clip((dv / r_iris) * 0.65 + 0.45, 0.0, 1.0)
        iris_col = (col_iris_dark * (1.0 - crescent[:, :, None]) + col_iris_warm * crescent[:, :, None]) * fiber[:, :, None]

        # Limbal dark ring outer blend -> iris -> black pupil
        limbal_k = np.clip((d_iris / r_iris - 0.78) / 0.18, 0.0, 1.0)[:, :, None]
        inside_iris = iris_col * (1.0 - limbal_k) + col_limbal * limbal_k
        pupil_k = np.clip((r_pupil + 0.7 - d_iris) / 1.1, 0.0, 1.0)[:, :, None]
        inside_iris = inside_iris * (1.0 - pupil_k) + col_pupil * pupil_k

        # Sharp white-gold catchlight + subtle secondary pinpoint glint
        g1 = np.exp(-(((du + 2.4) ** 2 + (dv + 2.2) ** 2) / 3.0))
        g2 = 0.45 * np.exp(-(((du - 2.6) ** 2 + (dv - 2.3) ** 2) / 1.8))
        glint_k = np.clip(g1 + g2, 0.0, 1.0)[:, :, None]
        inside_iris = np.clip(inside_iris * (1.0 - glint_k) + col_glint * glint_k, 0.0, 255.0)

        iris_alpha = np.clip((r_iris + 0.8 - d_iris) / 1.4, 0.0, 1.0)[:, :, None]
        eye_2x = eye.sclera_rgb * (1.0 - iris_alpha) + inside_iris * iris_alpha

        # Natural blink lid sweep
        if blink_k > 0.01:
            lid_y = -eye.ry_top + (eye.ry_top + eye.ry_bot + 1.5) * blink_k
            closed = np.clip((lid_y - eye.v) / 1.6, 0.0, 1.0)[:, :, None]
            lash = np.exp(-((eye.v - lid_y) / 1.1) ** 2)[:, :, None]
            lid_shade = np.clip(col_lid[None, None, :] * (0.72 + 0.28 * np.sin((eye.u / eye.rx) * 1.5))[:, :, None] * (1.0 - 0.82 * lash), 0.0, 255.0)
            eye_2x = eye_2x * (1.0 - closed) + lid_shade * closed

        # Feathered almond blend back onto original kohl eyelashes & eyebrows
        ap = eye.aperture[:, :, None]
        comp_2x = eye.bg_2x * (1.0 - ap) + eye_2x * ap
        hp, wp = eye.y1 - eye.y0, eye.x1 - eye.x0
        rgb[eye.y0:eye.y1, eye.x0:eye.x1] = comp_2x.reshape(hp, 2, wp, 2, 3).mean(axis=(1, 3))

    lum = np.clip((0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0, 0.0, 1.0)
    return rgb, lum


def auto_gaze_state(t: float) -> tuple[tuple[float, float], tuple[int, int]]:
    """Return smooth demo gaze (gx, gy) and cursor pixel position (cx, cy) across 21s."""
    if t < 4.5:
        gx, gy = 0.0, 0.0
    elif t < 17.5:
        u = (t - 4.5) / 13.0
        gx = 0.92 * math.sin(u * 2.0 * math.pi * 1.25)
        gy = 0.72 * math.sin(u * 2.0 * math.pi * 2.0 + 0.6)
    else:
        fade = 1.0 - _smoothstep((t - 17.5) / 3.5)
        gx, gy = -0.55 * fade, -0.25 * fade
    cx = int(round(W * 0.5 + gx * (W * 0.40)))
    cy = int(round(H * 0.42 + gy * (H * 0.34)))
    return (gx, gy), (cx, cy)


def draw_radhe_frame(
    screen: pygame.Surface,
    assets: PixelMatrixAssets,
    theme_idx: int,
    t: float,
    gaze: tuple[float, float] = (0.0, 0.0),
    cursor_pos: tuple[int, int] | None = None,
) -> None:
    """Render one 2K frame (1440x1420) with real-time eye tracking."""
    theme = THEMES[theme_idx]
    screen.fill(BG)

    blink_k = _blink_amount(t)
    rgb_tracked, lum = _render_tracked_eyes(assets, gaze[0], gaze[1], blink_k)

    nx = assets.nx
    ny = assets.ny
    k_mask = assets.krishna_mask

    # ---- Phase 1 (0..2.8s): Radha Rani's eyes ignite outward across LED grid ----
    p1 = _smoothstep(min(1.0, t / 2.6))
    wave_rad = p1 * 1.48 - 0.12
    d_eye = np.sqrt((nx * 0.68) ** 2 + (ny * 1.05) ** 2)
    radha_vis = np.clip((wave_rad - d_eye + 0.22) / 0.26, 0.0, 1.0)
    eye_lead = np.exp(-((d_eye - wave_rad) / 0.075) ** 2) * (1.0 - _smoothstep(max(0.0, (t - 2.3) / 0.6)))

    # ---- Phase 2 (2.8..5.8s): Shri Krishna rises cleanly between her eyes ----
    p2 = _smoothstep(max(0.0, min(1.0, (t - 2.8) / 2.8)))
    k_wave_y = 1.15 - 2.25 * p2
    k_rise = np.clip((ny - k_wave_y + 0.24) / 0.28, 0.0, 1.0) if t >= 2.8 else np.zeros_like(ny)
    k_lead = (
        np.exp(-((ny - k_wave_y) / 0.10) ** 2) * k_mask * math.sin(math.pi * p2)
        if 2.8 <= t <= 5.8
        else np.zeros_like(ny)
    )

    base_k_dim = 0.16 + 0.84 * k_rise
    vis = radha_vis * ((1.0 - k_mask) + k_mask * base_k_dim)

    # ---- Phase 3..4: Gentle Bansuri Musical Ripple & Shimmer ----
    ripple_amp = _smoothstep(max(0.0, min(1.0, (t - 5.4) / 1.4)))
    ripple = 1.0 + 0.14 * ripple_amp * np.sin(assets.dist_c * 14.0 - t * 3.8)
    twinkle = 0.90 + 0.12 * np.sin(t * 4.5 + assets.phase)

    intensity = np.clip(lum * vis * ripple * twinkle, 0.0, 1.0)
    rad_idx = np.clip(np.rint((intensity ** 0.72) * 15.0).astype(np.int32), 0, 15)

    cur_rgb = rgb_tracked
    tmix = float(theme["tint_mix"])
    if tmix > 0.01:
        tcol = np.array(theme["tint"], dtype=np.float32)
        cur_rgb = cur_rgb * (1.0 - tmix) + (tcol[None, None, :] * lum[:, :, None] * 1.15) * tmix

    w_col = np.array(theme["wave"], dtype=np.float32)
    f_b = np.array(theme["flute_b"], dtype=np.float32)
    glow_boost = (0.45 * eye_lead)[:, :, None] * w_col + (0.65 * k_lead)[:, :, None] * f_b
    cell_col = np.clip(cur_rgb * vis[:, :, None] * (0.94 + 0.20 * ripple[:, :, None]) + glow_boost, 0.0, 255.0).astype(np.uint16)

    masks = assets.kernels[rad_idx]
    grid_px = ((cell_col[:, :, None, None, :] * masks[:, :, :, :, None]) >> 8).astype(np.uint8)
    rgb_full = grid_px.transpose(0, 2, 1, 3, 4).reshape(GRID_H, GRID_W, 3)

    led_surf = pygame.image.frombuffer(rgb_full.tobytes(), (GRID_W, GRID_H), "RGB")
    ox, oy = (W - GRID_W) // 2, (H - GRID_H) // 2
    screen.blit(led_surf, (ox, oy))

    # Optical LED Bloom
    bloom_tight = pygame.transform.smoothscale(pygame.transform.smoothscale(led_surf, (W // 4, H // 4)), (W, H))
    bloom_tight.fill((118, 118, 118), special_flags=pygame.BLEND_RGB_MULT)
    bloom_wide = pygame.transform.smoothscale(pygame.transform.smoothscale(led_surf, (W // 10, H // 10)), (W, H))
    bloom_wide.fill((88, 88, 88), special_flags=pygame.BLEND_RGB_MULT)
    screen.blit(bloom_wide, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    screen.blit(bloom_tight, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    # Floating Divine Bansuri Stardust Embers
    if t > 3.0:
        ef = _smoothstep((t - 3.0) / 1.5)
        ex, ey, ev, es, ep = assets.embers
        cur_ey = np.rint((ey - t * ev) % (H - 80) + 40).astype(np.int32)
        cur_ex = np.rint((ex + 32.0 * np.sin(t * 1.15 + ep)) % (W - 20) + 10).astype(np.int32)
        emb_buf = np.zeros((W, H, 3), dtype=np.uint8)
        fa = np.array(theme["flute_a"], dtype=np.float32)
        fb = np.array(theme["flute_b"], dtype=np.float32)
        mix = (0.5 + 0.5 * np.sin(ep * 1.7))[:, None]
        tw = ((0.45 + 0.55 * np.sin(t * 5.2 + ep)) * ef)[:, None]
        ecols = np.clip((fa * (1.0 - mix) + fb * mix) * tw, 0, 255).astype(np.uint8)
        emb_buf[cur_ex, cur_ey] = np.maximum(emb_buf[cur_ex, cur_ey], ecols)
        emb_buf[cur_ex + 1, cur_ey] = np.maximum(emb_buf[cur_ex + 1, cur_ey], ecols // 2)
        emb_buf[cur_ex, cur_ey + 1] = np.maximum(emb_buf[cur_ex, cur_ey + 1], ecols // 2)
        emb_surf = pygame.surfarray.make_surface(emb_buf)
        emb_bloom = pygame.transform.smoothscale(pygame.transform.smoothscale(emb_surf, (W // 5, H // 5)), (W, H))
        screen.blit(emb_bloom, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        screen.blit(emb_surf, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    # Glowing Starlight Cursor Halo (24-bit opaque additive, shows what eyes are tracking)
    if cursor_pos is not None:
        cx_p, cy_p = int(cursor_pos[0]), int(cursor_pos[1])
        if 20 <= cx_p < W - 20 and 20 <= cy_p < H - 20:
            cur_box = pygame.Surface((76, 76))
            cur_box.fill((0, 0, 0))
            cc = theme["cursor"]
            pygame.draw.circle(cur_box, tuple(int(v * 0.25) for v in cc), (38, 38), 24, 2)
            pygame.draw.line(cur_box, tuple(int(v * 0.55) for v in cc), (20, 38), (56, 38), 2)
            pygame.draw.line(cur_box, tuple(int(v * 0.55) for v in cc), (38, 20), (38, 56), 2)
            pygame.draw.circle(cur_box, (255, 252, 238), (38, 38), 5)
            screen.blit(cur_box, (cx_p - 38, cy_p - 38), special_flags=pygame.BLEND_RGB_ADD)


def phase_label(t: float) -> str:
    if t < 2.8:
        return "Phase 1: Radha Eyes"
    if t < 5.8:
        return "Phase 2: Shri Krishna"
    if t < 16.5:
        return "Phase 3: Eye Track & Ripple"
    return "Phase 4: Radhe Shyam"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Radhe Shyam Interactive Eye-Tracking LED Matrix.")
    parser.add_argument("--theme", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--frames", type=int, default=None)
    args = parser.parse_args(argv)

    pygame.init()
    try:
        win_w, win_h = 820, 808
        screen = pygame.display.set_mode((win_w, win_h))
        pygame.display.set_caption("Radhe Shyam — Interactive Eye Tracking (Move Mouse!)")
        canvas = pygame.Surface((W, H))
        assets = build_pixel_assets()

        theme_idx = args.theme
        elapsed, paused, auto_gaze = 5.0, False, False
        gaze_x, gaze_y = 0.0, 0.0
        clock = pygame.time.Clock()
        last = time.monotonic()
        frames = 0
        running = True
        while running:
            now = time.monotonic()
            dt = min(0.08, now - last)
            last = now
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_r:
                        elapsed = 0.0
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_a:
                        auto_gaze = not auto_gaze
                    elif event.key == pygame.K_c:
                        theme_idx = (theme_idx + 1) % len(THEMES)
                    elif event.key == pygame.K_1:
                        elapsed = 2.0
                    elif event.key == pygame.K_2:
                        elapsed = 5.5
                    elif event.key == pygame.K_3:
                        elapsed = 11.0
                    elif event.key == pygame.K_4:
                        elapsed = 18.0
            if not paused:
                elapsed = (elapsed + dt) % CYCLE_SEC
            if auto_gaze:
                (tgx, tgy), cur_px = auto_gaze_state(elapsed)
            else:
                mx, my = pygame.mouse.get_pos()
                cx_p = mx * (W / win_w)
                cy_p = my * (H / win_h)
                tgx = max(-1.0, min(1.0, (cx_p - W * 0.5) / (W * 0.42)))
                tgy = max(-1.0, min(1.0, (cy_p - H * 0.42) / (H * 0.38)))
                cur_px = (int(cx_p), int(cy_p)) if pygame.mouse.get_focused() else None
            ease = min(1.0, dt * 12.0)
            gaze_x += (tgx - gaze_x) * ease
            gaze_y += (tgy - gaze_y) * ease
            draw_radhe_frame(canvas, assets, theme_idx, elapsed, gaze=(gaze_x, gaze_y), cursor_pos=cur_px)
            screen.blit(pygame.transform.smoothscale(canvas, (win_w, win_h)), (0, 0))
            pygame.display.flip()
            frames += 1
            if args.frames is not None and frames >= args.frames:
                break
            clock.tick(FPS)
    finally:
        pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
