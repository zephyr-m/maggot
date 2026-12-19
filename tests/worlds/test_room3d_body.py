"""Тело Maggot (ZEP-99): ToddlerBot сидит, своя кисть с 4 пальцами, моторный лепет, хват, детерминизм."""

import mujoco
import numpy as np
import pytest

from worlds.room3d import body, hand, scans
from worlds.room3d.room import FPS, SIZE, Room


@pytest.fixture(scope="module")
def fetched():
    return body.fetch(), scans.fetch()


def _act(room, name):
    return room.model.actuator(f"{room.prefix}{name}").id


def test_toddlerbot_sits_still_with_four_finger_hands(fetched):
    room = Room([], seed=1001)
    m, d = room.model, room.data
    for _ in range(2 * FPS):
        room.step()
    assert float(np.abs(d.qvel).max()) < 0.05
    for joint, angle in body.SIT.items():
        assert d.qpos[m.joint(f"{room.prefix}{joint}").qposadr[0]] == pytest.approx(
            angle, abs=0.2
        )  # ноги лежат на полу
    for side in ("left", "right"):
        for j in hand.joints():
            m.joint(f"{room.prefix}{side}_{j}")  # 3 пальца по 3 фаланги и большой из 2
        assert m.actuator(f"{room.prefix}{side}_сжать").trntype == mujoco.mjtTrn.mjTRN_TENDON
    assert len(hand.joints()) == 11
    assert room.raw().shape == (2, SIZE, SIZE, 3)


def test_babbling_moves_arms_within_joints_without_jitter(fetched):
    room = Room([], seed=1001)
    m, d = room.model, room.data
    plan = room.babble(np.random.default_rng(1001), 6 * FPS)
    lo, hi = m.actuator_ctrlrange[room.motors].T
    assert np.all((plan >= lo - 1e-9) & (plan <= hi + 1e-9))
    alone = [
        room.motors.index(_act(room, f"{s}_{f}")) for s in ("left", "right") for f in ("палец0", "большой")
    ]
    assert np.all(plan[:, alone] == 0)  # пальцы по отдельности молчат: этому он учится сам
    start = d.qpos.copy()
    joints = [
        m.actuator_trnid[a, 0] for a in room.motors if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
    ]
    lo_q, hi_q = m.jnt_range[joints].T
    for k in range(len(plan)):
        room.act(plan[k])
        room.step()
        q = d.qpos[m.jnt_qposadr[joints]]
        assert np.all((q >= lo_q - 0.05) & (q <= hi_q + 0.05))
        assert float(np.abs(d.qvel).max()) < 30
    assert np.abs(d.qpos - start).max() > 0.3  # руки правда двигались
    assert d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number == 0


def test_hand_grips_together_holds_by_friction_and_drops_when_open(fetched):
    room = Room(["лампа"], seed=1001)
    m, d = room.model, room.data
    d.ctrl[_act(room, "left_shoulder_pitch")] = -1.6  # рука вперёд
    for _ in range(FPS):
        room.step()
    grip, palm = _act(room, "left_сжать"), m.geom(f"{room.prefix}left_ладонь").id
    q, v = room._joint("лампа")
    for k in range(int(0.8 * FPS)):  # мама вкладывает предмет в ладонь, кисть сжимается вся вместе
        d.ctrl[grip] = min(1.0, k / (0.4 * FPS)) * m.actuator_ctrlrange[grip, 1]
        for _ in range(25):
            rot = d.geom_xmat[palm].reshape(3, 3)
            d.qpos[q : q + 3] = d.geom_xpos[palm] + 0.02 * rot[:, 1] - 0.03 * rot[:, 2]
            d.qvel[v : v + 6] = 0
            mujoco.mj_step(m, d)
    curls = [d.qpos[m.joint(f"{room.prefix}left_палец{i}_0").qposadr[0]] for i in range(3)]
    assert min(curls) > 0.2  # пальцы сжались вместе
    for _ in range(2 * FPS):
        room.step()
    assert room.where("лампа")[2] > 0.12  # держится трением, мама отпустила
    d.ctrl[grip] = 0
    for _ in range(2 * FPS):
        room.step()
    assert room.where("лампа")[2] < 0.05  # разжал — упала


def test_same_seed_same_babbling_same_day(fetched):
    def day():
        room = Room(["чашка"], seed=1001)
        plan = room.babble(np.random.default_rng(7), 2 * FPS)
        for k in range(len(plan)):
            room.act(plan[k])
            room.step()
        return room.data.qpos.copy(), room.raw()

    (qa, ea), (qb, eb) = day(), day()
    assert np.array_equal(qa, qb)
    assert np.array_equal(ea, eb)
