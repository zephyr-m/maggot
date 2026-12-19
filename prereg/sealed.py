"""Запечатанные сиды подтверждения (пререгистрация, prereg/PREREGISTRATION.md §4).

Эти сиды НЕ используются ни в настройке, ни в отладке, ни в обычных прогонах.
Их запускают один раз на подтверждающий прогон гипотезы, после заморозки кода.
Тест tests/milestones/test_prereg.py следит, чтобы они не попали в конфиги runs/ и в код.
"""

CONFIRM_SEEDS = tuple(range(2001, 2011))  # 10 сидов
H3_PRIME_SEEDS = tuple(range(3001, 3011))  # H3′: 1.3 без потолка (prereg/DEVIATIONS.md, ZEP-82)
SEALED = CONFIRM_SEEDS + H3_PRIME_SEEDS
