"""Тяга к маме (ZEP-115, CARE/PANIC, Panksepp): растёт без мамы, утихает от голоса и объятия, зовёт."""

from heads.subconscious import CALL, CALL_EVERY, MISS_TAU, Longing


def test_grows_alone_and_calls_with_pauses():
    alone = Longing()
    calls = 0
    for _ in range(int(6 * MISS_TAU)):  # 12 мин без мамы, такт 1 с
        alone.step(1.0, voice=False, hug=False)
        calls += alone.calls()
    assert alone.level > 0.95 and alone.level >= CALL
    assert 1 < calls <= 6 * MISS_TAU / CALL_EVERY + 1  # зовёт, но не каждый такт


def test_hug_soothes_faster_than_voice():
    voice, hug = Longing(0.9), Longing(0.9)
    for _ in range(10):
        voice.step(1.0, voice=True, hug=False)
        hug.step(1.0, voice=False, hug=True)
    assert hug.level < voice.level < 0.9
    assert not hug.calls()  # утешили — не зовёт


def test_calm_learns_full_steps():
    assert Longing(0.0).steps(3) == 3 and Longing(1.0).steps(3) == 1
