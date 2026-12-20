"""Прогон без очереди — Modal (ZEP-108): modal run tools/modal_run.py --config C --ref R.

Готовое: Modal (modal.com) — контейнер стартует за секунды, оплата посекундно (бесплатно $30 в
месяц). По умолчанию — 16 ядер без видеокарты: глаза рисует llvmpipe, как в официальном прогоне,
и цифры совпадают с ним; видеокарте Modal нужна привязанная карта оплаты (GPU = "T4"). Образ
(пакеты — ровно версии из uv.lock, ZEP-112; EGL) Modal собирает один раз и кэширует, пока uv.lock не
сменится; модели 3D-комнаты (ToddlerBot, сканы) лежат в томе maggot-cache. Функция клонирует
репозиторий на ревизии REF, проверяет, что глаза рисует видеокарта, гоняет runs.run по CONFIG и
возвращает вывод (журнал, results/) в OUT. Итог — аннотациями GitHub (видны в проверке PR).
Ключ — MODAL_TOKEN_ID + MODAL_TOKEN_SECRET (секреты репозитория; workflow .github/workflows/modal.yml).
"""

import subprocess
import sys
import time
from pathlib import Path

import modal

REPO = "https://github.com/zephyr-m/maggot.git"
GPU = None  # "T4" — видеокарта (нужна карта оплаты в Modal); None — процессор, как официальный прогон
CPU = 16.0
CACHE = "/cache"  # том maggot-cache: модели 3D-комнаты между прогонами
SKIP = (".ckpt", ".db")  # тяжёлое не возвращаем: в проверке PR нужны сводки и журнал
PROBE = (  # кто рисует глаза: видеокарта (NVIDIA) или процессор (llvmpipe)
    "import mujoco; from OpenGL import GL; c = mujoco.GLContext(64, 64); c.make_current();"
    "print(GL.glGetString(GL.GL_RENDERER).decode())"
)
ICD = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")  # EGL через NVIDIA, рецепт Colab MuJoCo
EGL = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'

app = modal.App("maggot")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libegl1", "libegl-mesa0", "libgl1", "libglvnd0", "espeak-ng")
    .uv_sync(str(Path(__file__).resolve().parents[1]), groups=["remote"])  # uv sync --frozen
    .run_commands(f"mkdir -p {ICD.parent} && echo '{EGL}' > {ICD}")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "NVIDIA_DRIVER_CAPABILITIES": "all"})
)
cache = modal.Volume.from_name("maggot-cache", create_if_missing=True)


@app.function(image=image, gpu=GPU, cpu=CPU, memory=16384, timeout=6 * 3600, volumes={CACHE: cache})
def run(ref, config):
    """Прогон: {путь: байты} вывода, код возврата, рендерер и хвост лога."""
    src, out = Path("/root/maggot"), Path("/root/out")
    subprocess.run(["git", "clone", "-q", "--depth", "50", "--branch", ref, REPO, str(src)], check=True)
    (src / ".cache").symlink_to(CACHE)
    probe = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, check=False)
    renderer = probe.stdout.strip() or probe.stderr.strip()[-300:]
    if GPU and (probe.returncode or "llvmpipe" in renderer.lower()):  # видеокарту просили — а её нет
        return {"code": "gpu", "renderer": renderer, "files": {}, "tail": ""}
    for mod in (
        "worlds.room3d.body",
        "worlds.room3d.scans",
        "worlds.room3d.meadow",
    ):  # уже скачанное в томе не качается
        subprocess.run([sys.executable, "-m", mod, "fetch"], cwd=src, check=True)
    cache.commit()
    start = time.time()
    cmd = [sys.executable, "-m", "runs.run", config, "--out", str(out)]
    lines = []
    with subprocess.Popen(cmd, cwd=src, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as done:
        for line in done.stdout:  # сразу в лог (Actions и modal.com), и копия — для итога
            print(line, end="", flush=True)
            lines.append(line)
    new = [f for f in (src / "results").glob("*") if f.stat().st_mtime > start]
    pairs = [(f, src) for f in new] + [(f, out) for f in out.rglob("*") if f.is_file()]
    files = {str(f.relative_to(base)): f.read_bytes() for f, base in pairs if f.suffix not in SKIP}
    tail = "".join(lines[-15:]).strip()
    return {"code": str(done.returncode), "renderer": renderer, "files": files, "tail": tail}


def note(kind, text):
    """Аннотация GitHub (видна в проверке PR без логов); переводы строк — %0A."""
    print(f"::{kind}::" + text.replace("%", "%25").replace("\n", "%0A"), flush=True)


def report(res, config, ref, out):
    """Вывод — в out, итог — аннотациями: кто рисовал, сводки results/, вердикт; код выхода."""
    for name, data in res["files"].items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(data)
    names = ", ".join(res["files"]) or "нет"
    note("notice", f"Modal {config} на {ref}: глаза рисует {res['renderer']}; файлы: {names}")
    for name, data in res["files"].items():
        if name.startswith("results/"):
            note("notice", f"{name}: {data.decode()[:1500]}")
    if res["code"] == "gpu":
        note("error", f"Modal без видеокарты: глаза рисует {res['renderer']}; прогон не запускался")
        return 1
    if res["code"] != "0":  # красная проверка — и сбой, и FAIL вехи: PR и агент узнают сразу (ZEP-121)
        what = "сбой прогона" if "Traceback" in res["tail"] else "вехи не пройдены"
        note("error", f"{what} (код {res['code']}); хвост лога:\n{res['tail']}")
        return 1
    note("notice", "вехи пройдены")
    return 0


@app.local_entrypoint()
def main(config: str = "runs/hands.json", ref: str = "main", out: str = "modal-out"):
    path = Path(out)
    path.mkdir(parents=True, exist_ok=True)
    if report(run.remote(ref, config), config, ref, path):
        sys.exit(1)
