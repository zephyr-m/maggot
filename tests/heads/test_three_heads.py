"""УЗИ «три головы» (ZEP-71): срез голов по ночам почкования."""

import json
from pathlib import Path

import numpy as np
from week36 import grown

from heads.bud import bud
from heads.meta import collect
from heads.nest import Nest
from ultrasound import heads

ROOT = Path(__file__).resolve().parents[2]


def _data(parent, meta, clips):
    X, E, _ = collect(parent, clips, meta.value)
    y = (meta.tau > E).astype(float)
    return (X, y), (X, 1 - y)


def test_night_zero_heads_are_copies():
    """Сразу после почкования головы — копии метакогниции: CKA всех пар ≈ 1."""
    parent, _, meta, _, test = grown()
    nest = bud(Nest(parent, meta), parent)
    out = heads.night(meta, nest.places, _data(parent, meta, test[:3]))
    assert all(out[k] > 0.99 for k in out if k.startswith("cka_"))
    assert {"auc_subconscious", "auc_consciousness"} <= set(out)


def test_nights_are_curves_and_read_only():
    """Срезы по ночам — кривые одной длины; срез головы не меняет."""
    parent, _, meta, _, test = grown()
    nest = bud(Nest(parent, meta), parent)
    data = _data(parent, meta, test[:3])
    w0 = nest.places["subconscious"].bud.W1.copy()
    snaps = [nest.places, nest.places]
    curves = heads.nights(meta, snaps, data)
    assert all(len(v) == 2 for v in curves.values())
    assert np.array_equal(nest.places["subconscious"].bud.W1, w0)


def test_last_night_is_milestone_1_5():
    """Последняя ночь УЗИ — та же точка, что веха 1.5 того же сида (results/)."""
    three = json.loads((ROOT / "results" / "ultrasound.json").read_text())["heads"]
    m15 = json.loads((ROOT / "results" / "parent_stage1.json").read_text())["1.5"]["metrics"]["max_cka"]
    cka = [k for k in three if k.startswith("cka_")]
    last = [max(three[k][s][-1] for k in cka) for s in range(len(m15))]
    first = [min(three[k][s][0] for k in cka) for s in range(len(m15))]
    assert np.allclose(last, m15, rtol=1e-6)
    assert min(first) > 0.99
