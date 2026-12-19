"""3D-комната после рождения (ZEP-97, питч docs/pitches/world3d.md): MuJoCo, два глаза, фовеа.

Без экрана (CI, облако) MuJoCo рисует через EGL (Mesa на CPU); с экраном — как настроено.
"""

import os
import sys

if sys.platform == "linux" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
