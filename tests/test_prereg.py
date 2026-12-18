"""Пререгистрация (prereg/PREREGISTRATION.md): файл заморожен, сиды запечатаны."""
import glob
import hashlib
import json
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")

# Правишь PREREGISTRATION.md — отдельный коммит, запись в prereg/DEVIATIONS.md
# и новый хеш здесь же.
PREREG_SHA256 = "711748b3ebbea23e7413f0eb0825c35d81e828ed3196ef16ab3ce04ebad7ee72"


def _sha(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_prereg_frozen():
    assert _sha("prereg/PREREGISTRATION.md") == PREREG_SHA256, (
        "Пререгистрация изменена. Только отдельным коммитом с записью в "
        "prereg/DEVIATIONS.md; обнови PREREG_SHA256 в том же коммите.")


def test_prereg_thresholds_hash_matches_or_deviation_logged():
    """Хеш порогов в пререгистрации совпадает с текущим, иначе правка записана."""
    text = open(os.path.join(ROOT, "prereg/PREREGISTRATION.md"), encoding="utf-8").read()
    registered = re.search(r"SHA-256\s*\n?\s*`([0-9a-f]{64})`", text).group(1)
    current = _sha("milestones/thresholds.py")
    if current != registered:
        dev = open(os.path.join(ROOT, "prereg/DEVIATIONS.md"), encoding="utf-8").read()
        assert current in dev, "Пороги изменены, но отклонение не записано в prereg/DEVIATIONS.md"


def test_sealed_seeds_unused():
    from prereg.sealed import CONFIRM_SEEDS
    from milestones.thresholds import HELDOUT_SEEDS
    assert len(CONFIRM_SEEDS) == 10
    assert not set(CONFIRM_SEEDS) & set(HELDOUT_SEEDS)
    for cfg in glob.glob(os.path.join(ROOT, "runs", "*.json")):
        seeds = json.dumps(json.load(open(cfg)))
        for s in CONFIRM_SEEDS:
            assert not re.search(rf"\b{s}\b", seeds), f"запечатанный сид {s} в {cfg}"
