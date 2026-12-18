"""Прогон вехи по отложенным сидам с общим вердиктом.

    from milestones import suite, m1_1_habituation as m11
    res = suite.run(m11.check, make_model=my_factory)
    print(res, res.details["summary"])
"""
from milestones.seeds import aggregate
from milestones.thresholds import HELDOUT_SEEDS


def run(check, seeds=HELDOUT_SEEDS, **kw):
    return aggregate([check(seed=s, **kw) for s in seeds])
