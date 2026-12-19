"""Пререгистрация (prereg/PREREGISTRATION.md): файл заморожен, сиды запечатаны."""

import hashlib
import json
import re
from pathlib import Path

from milestones.thresholds import HELDOUT_SEEDS
from prereg.sealed import CONFIRM_SEEDS, H3_PRIME_SEEDS, SEALED

ROOT = Path(__file__).resolve().parents[2]

# Правишь PREREGISTRATION.md — отдельный коммит, запись в prereg/DEVIATIONS.md
# и новый хеш здесь же.
PREREG_SHA256 = "a70f73562e5ea6db3c483f79847b9a6a51dc2ac3107861359a154c2c2d82e216"


def _sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def test_prereg_frozen():
    assert _sha("prereg/PREREGISTRATION.md") == PREREG_SHA256, (
        "Пререгистрация изменена. Только отдельным коммитом с записью в "
        "prereg/DEVIATIONS.md; обнови PREREG_SHA256 в том же коммите."
    )


def test_prereg_thresholds_hash_matches_or_deviation_logged():
    """Хеш порогов в пререгистрации совпадает с текущим, иначе правка записана."""
    text = (ROOT / "prereg/PREREGISTRATION.md").read_text(encoding="utf-8")
    registered = re.search(r"SHA-256\s*\n?\s*`([0-9a-f]{64})`", text).group(1)
    current = _sha("milestones/thresholds.py")
    if current != registered:
        dev = (ROOT / "prereg/DEVIATIONS.md").read_text(encoding="utf-8")
        assert current in dev, "Пороги изменены, но отклонение не записано в prereg/DEVIATIONS.md"


def test_sealed_seeds_unused():
    assert len(CONFIRM_SEEDS) == 10
    assert len(H3_PRIME_SEEDS) == 10 and not set(CONFIRM_SEEDS) & set(H3_PRIME_SEEDS)
    assert not set(SEALED) & set(HELDOUT_SEEDS)
    for cfg in (ROOT / "runs").glob("*.json"):
        seeds = json.dumps(json.loads(cfg.read_text()))
        for s in SEALED:
            assert not re.search(rf"\b{s}\b", seeds), f"запечатанный сид {s} в {cfg}"
