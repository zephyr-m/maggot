"""Пререгистрация (prereg/PREREGISTRATION.md): файл заморожен, сиды запечатаны."""

import glob
import hashlib
import json
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")

# Правишь PREREGISTRATION.md — отдельный коммит, запись в prereg/DEVIATIONS.md
# и новый хеш здесь же.
PREREG_SHA256 = "a70f73562e5ea6db3c483f79847b9a6a51dc2ac3107861359a154c2c2d82e216"


def _sha(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_prereg_frozen():
    assert _sha("prereg/PREREGISTRATION.md") == PREREG_SHA256, (
        "Пререгистрация изменена. Только отдельным коммитом с записью в "
        "prereg/DEVIATIONS.md; обнови PREREG_SHA256 в том же коммите."
    )


def test_prereg_thresholds_hash_matches_or_deviation_logged():
    """Хеш порогов в пререгистрации совпадает с текущим, иначе правка записана."""
    text = open(os.path.join(ROOT, "prereg/PREREGISTRATION.md"), encoding="utf-8").read()
    registered = re.search(r"SHA-256\s*\n?\s*`([0-9a-f]{64})`", text).group(1)
    current = _sha("milestones/thresholds.py")
    if current != registered:
        dev = open(os.path.join(ROOT, "prereg/DEVIATIONS.md"), encoding="utf-8").read()
        assert current in dev, "Пороги изменены, но отклонение не записано в prereg/DEVIATIONS.md"


def test_sealed_seeds_unused():
    from milestones.thresholds import HELDOUT_SEEDS
    from prereg.sealed import CONFIRM_SEEDS

    assert len(CONFIRM_SEEDS) == 10
    assert not set(CONFIRM_SEEDS) & set(HELDOUT_SEEDS)
    for cfg in glob.glob(os.path.join(ROOT, "runs", "*.json")):
        seeds = json.dumps(json.load(open(cfg)))
        for s in CONFIRM_SEEDS:
            assert not re.search(rf"\b{s}\b", seeds), f"запечатанный сид {s} в {cfg}"
