"""Прогоны (ZEP-2..4, ZEP-38): единственная точка входа экспериментов, конфиг, чекпоинты, журнал.

python -m runs.run runs/stage1.json       # вехи стадии 1 + SEEKING → results/parent_stage1.json
python -m runs.run runs/ultrasound.json   # УЗИ от зачатия до рождения → results/ultrasound.*
python -m runs.run runs/v4.json           # ночной тест v4 (organism), сверка с results/
python -m runs.run CONFIG --unseal        # confirm: подтверждающий прогон на запечатанных сидах
"""

import os

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # MLflow (ZEP-43) не ходит в сеть
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # и не шумит подсказками в логах прогонов
