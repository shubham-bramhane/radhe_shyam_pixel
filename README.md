# Radhe Shyam LED Matrix

> Interactive mouse-tracking 2K LED pixel matrix & double-exposure Radhe Shyam art in pure Python.

![Python](https://img.shields.io/badge/Python-3.15-3776AB?style=flat-square&logo=python&logoColor=white)
![Pygame-CE](https://img.shields.io/badge/Pygame--CE-2.5.8-00D4FF?style=flat-square)
[![Instagram](https://img.shields.io/badge/Instagram-%40shubham.devlog-E4405F?style=flat-square&logo=instagram&logoColor=white)](https://www.instagram.com/shubham.devlog/)

---

## Highlights

- **Interactive Eye-Tracking LED Matrix**: Pupils smoothly follow your mouse cursor (or automated gaze sweep) inside glowing pixel cells
- **Double-Exposure Devotional Composition** sourced from [`radhe_shyam_source.png`](radhe_shyam_source.png)
- **3 Color Themes**: `Vrindavan Gold`, `Peacock Moonlight`, and `Saffron Bhakti`
- **1080p / 2K / 4K Studio**: Live code-to-LED studio preview & `60 FPS` MP4 exporter

---

## Tech Stack

- **Language:** Python 3.15
- **Graphics & Math:** `pygame-ce`, `numpy`, `Pillow`
- **Video Export *(optional)*:** `imageio-ffmpeg` (FFmpeg H.264)

## Quick Start

```bash
git clone https://github.com/shubham-bramhane/radhe_shyam_pixel.git
cd radhe_shyam_pixel
pip install -r requirements.txt
```

### Run Live Preview

```bash
python radhe_shyam_pixel.py
# Or launch the interactive 2K studio preview
python reel_export.py
```

### Export Video *(Optional)*

```bash
python reel_export.py --res 2k --export radhe_shyam_pixel_2k.mp4
```

---

## Keyboard Controls

| Key | Action |
| :--- | :--- |
| `A` | Toggle auto gaze vs interactive mouse cursor eye-tracking |
| `1`–`4` | Jump across timeline scenes |
| `C` | Cycle between the 3 color themes |
| `Space` | Pause / Resume animation |
| `R` | Restart from the beginning |
| `Esc` / `Q` | Quit window |

## Project Files

| File | Description |
| :--- | :--- |
| [`radhe_shyam_pixel.py`](radhe_shyam_pixel.py) | Core interactive eye-tracking LED matrix & 2K renderer |
| [`reel_export.py`](reel_export.py) | 1080p / 2K / 4K @ `60 FPS` studio preview & MP4 exporter |
| [`radhe_shyam_source.png`](radhe_shyam_source.png) | High-contrast double-exposure artwork source |
| [`requirements.txt`](requirements.txt) | Python dependencies (`pygame-ce`, `numpy`, `Pillow`, `imageio-ffmpeg`) |

---

## Connect

Built by **Shubham Bramhane** — follow **[@shubham.devlog](https://www.instagram.com/shubham.devlog/)** on Instagram and **[@shubham.devlog](https://www.youtube.com/@shubham.devlog)** on YouTube for more Python creative coding & 3D particle reels.
