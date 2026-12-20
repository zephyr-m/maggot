"""3D-комната после рождения (ZEP-97, питч docs/pitches/world3d.md): MuJoCo, два глаза, фовеа.

Без экрана (CI, облако) MuJoCo рисует через EGL (Mesa на CPU); с картой NVIDIA — через EGL на ней;
иначе — как настроено.
"""

import os
import sys
from pathlib import Path

headless = not os.environ.get("DISPLAY")
# карта NVIDIA: глаза рисует она, MuJoCo ставит её первой (ZEP-143)
nvidia = Path("/proc/driver/nvidia/version").exists()
if sys.platform == "linux" and (headless or nvidia):
    os.environ.setdefault("MUJOCO_GL", "egl")
