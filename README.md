# Common-Adv API

Сервис для [исследования универсальных возмущений на CIFAR-10](https://github.com/VelvetApparatus/common-adv).

FastAPI читает результаты завершённых экспериментов, сравнивает модели и выполняет
предсказания на CPU. Метрики и параметры хранятся в PostgreSQL, исходные артефакты —
в MinIO или локальном каталоге. Сервис не обучает модели. Исследовательский репозиторий
не нужен для запуска API.

## Быстрый старт без MinIO

Нужны Docker Compose v2 и OpenSSL. Из корня новой копии создайте `.env`, не перезаписывая
существующий файл. Список настроек — в [.env.example](.env.example).

```bash
if [ ! -e .env ]; then
  (umask 077; {
    echo 'API_USERNAME=researcher'
    for key in JWT_SECRET API_PASSWORD POSTGRES_PASSWORD; do
      echo "$key=$(openssl rand -hex 32)"
    done
  } > .env)
fi
docker compose up --build -d --wait
BASE=http://127.0.0.1:8000
curl -fsS "$BASE/health"
curl -fsS "$BASE/info"
curl -fsS "$BASE/experiments?method=sga"
curl -fsS "$BASE/models/compare?metric=fooling_rate&model=densenet121_10"
```

**Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
`docker compose down` останавливает контейнеры, сохраняя том PostgreSQL.
Приложение слушает только localhost. PostgreSQL не публикует порт на хосте.
Для пароля БД используйте hex: пароль подставляется в URL. При уже созданном томе
смена `POSTGRES_PASSWORD` в `.env` не изменит пароль в самой БД.

`SEED_DEMO=true` заполняет **пустой** каталог при запуске. В `demo/` находятся сокращённые
конфигурации и метрики [шести реальных запусков пилота](https://github.com/VelvetApparatus/common-adv/tree/b4cde166b49e751349728e6eb4abd0dc3f54c763/results/pilot_5000),
без весов и тензоров. SGA на DenseNet-121 должен дать `2850/9406 ≈ 0.3030`.
Без подключённых моделей работают все сценарии, кроме предсказаний (`503`).

## API

| Маршрут | Назначение |
|---|---|
| `GET /info`, `GET /health` | Исследование и проверка доступности схемы БД, включая пустой каталог |
| `GET /experiments` | Список запусков и параметров; фильтр `method` |
| `GET /experiments/{id}` | Параметры, путь к артефактам, версия датасета и статус |
| `GET /experiments/{id}/metrics` | Итоговые метрики по архитектурам и нормы δ |
| `GET /models` | Проверка наличия файлов ONNX в выбранном хранилище |
| `GET /models/compare` | Сравнение по `metric`, фильтры `model` и `method` |
| `POST /forward` | PNG/JPEG 32×32, до 1 МиБ, опционально применение δ |
| `POST /auth/token` | Выдача JWT на 30 минут по логину и паролю |
| `POST /experiments/import` | **JWT**. Импорт `config.yaml` и `metrics.json` в одной транзакции |
| `DELETE /experiments/{id}` | **JWT**. Удаление записи и метрик из БД, без удаления файлов |

Метрики — доли от 0 до 1. Сравнение сортирует по убыванию `clean_accuracy`,
`adversarial_accuracy`, `fooling_rate` или `targeted_asr`. Targeted SPGD оценивается по
`targeted_asr`, остальные методы — по `fooling_rate`. Учитывайте `norm` и `epsilon`:
у DeepFool ограничение L2, у остальных методов пилота — L∞.

### Авторизация и импорт

В Swagger нажмите **Authorize** и введите `API_USERNAME` и `API_PASSWORD` из `.env`.
Поля клиента не нужны. В терминале с настройками из быстрого старта:

```bash
TOKEN=$(curl -fsS "$BASE/auth/token" --data-urlencode 'username=researcher' \
  --data-urlencode "password=$(sed -n 's/^API_PASSWORD=//p' .env)" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')
curl -i "$BASE/experiments/import" -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"experiment_path":"experiments/pilot_5000/sga"}'
```

Ответ `201` содержит ID. На заполненной демобазе ожидается `409`: имя или путь уже есть.
Для повторной проверки на тестовой базе удалите запись через Swagger и выполните импорт снова.
`400` — несогласованные файлы или неверное изображение, `401` — нет действительного JWT,
`403` — нет прав, `404` — нет записи или файла импорта, `413` — превышен размер изображения,
`422` — некорректные параметры, `503` — недоступна БД, модель или хранилище.

## Подключение MinIO

В `.env` задайте `STORAGE_BACKEND=minio`, `SEED_DEMO=false`, `MINIO_HOST` (S3-адрес, не
веб-консоль), `MINIO_SECURE=true`, `MINIO_BUCKET`, `MINIO_PREFIX`, `MINIO_ACCESS_KEY` и
`MINIO_SECRET_KEY`. Допускаются названия `MINIO_PUBLIC_KEY` и `MINIO_PRIVATE_KEY` из
исследовательского проекта. Для сервиса используйте отдельную учётную запись с правами
чтения нужного префикса и получения региона бакета. Не храните секреты в Git.
Если указан `http://` или `https://`, схема адреса имеет приоритет над `MINIO_SECURE`.

При стандартном бакете `model-weights` и префиксе `common-adv` структура такая:

```text
model-weights/common-adv/
├── models/
│   ├── resnet18.onnx
│   └── densenet121.onnx
└── experiments/pilot_5000/sga/
    ├── config.yaml
    ├── metrics.json
    └── perturbation.npy
```

В запросе используйте путь **относительно префикса**. Файлы метаданных — до 1 МиБ каждый,
[пример формата](demo/experiments/pilot_5000/sga/). Для регистрации нового запуска используйте
уникальные `experiment_name` и путь; данные берутся по запросу импорта, не фоновым опросом.

После изменения `.env` запустите `docker compose up -d --wait`. Переход на MinIO не удаляет
уже импортированные демозаписи. Если нужен отдельный пустой том, остановите демосервис
и запустите `docker compose -p common-adv-research up --build -d --wait`.

### Подготовка моделей и возмущений (опционально)

API использует ONNX Runtime, а не PyTorch. Если модели уже есть в MinIO в формате ONNX,
экспорт не нужен. Если есть только `.pt`, **вне контейнера**, из корня этого проекта на машине
с локальной копией исследования, весами `data/weights/pretrained/{resnet18,densenet121}.pt`
и данными `results/pilot_5000/runs/` выполните:

```bash
uv run --no-project --python 3.13 --with 'torch==2.15.0' --with 'torchvision==0.29.2' \
  --with onnx --with onnxruntime python tools/export.py ../common-adv
```

`tools/export.py` использует существующий код моделей, включает нормализацию в граф,
проверяет выходы ONNX и PyTorch и пишет файлы в игнорируемый каталог `artifacts/`.
Модель должна принимать RGB float32 `[N,3,32,32]` в `[0,1]` и возвращать логиты `[N,10]`.
Возмущение — NumPy float32 `[1,3,32,32]`, загружается без pickle. В локальном режиме
`artifacts/` уже монтируется только для чтения. В режиме MinIO разместите содержимое каталога
под выбранным префиксом, например через MinIO Console. Сервис сам ничего не загружает **в**
хранилище. После замены ONNX перезапустите API: сессии кэшируются.

```bash
ID=$(curl -fsS "$BASE/experiments?method=sga" | python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["id"])')
curl -fsS "$BASE/experiments/$ID/metrics"
curl -fsS "$BASE/forward" -F 'model=resnet18_10' -F "experiment_id=$ID" -F 'image=@sample.png'
```

Без `experiment_id` возвращается только `clean`; с ним — также `perturbed` после
`clip(image + δ, 0, 1)`. Если нет `perturbation.npy`, доступно только чистое предсказание.

## Разработка

Используйте `.env` из быстрого старта. Для запуска без Compose по умолчанию используется
SQLite (`api.sqlite3`), можно задать `DATABASE_URL`. Миграции в Compose применяются автоматически.

```bash
uv sync --locked
uv run alembic upgrade head
uv run alembic check
uv run ruff check .
uv run mypy
uv run pytest -q
uv run uvicorn src.main:app --port 8001
```

`src/routers/` — маршруты, `src/schemas/` — контракты Pydantic, `src/services/` — импорт,
сравнение, хранение и инференс, `src/database/` — ORM и внедряемая сессия,
`src/security.py` — выдача и проверка JWT. `migrations/` управляется Alembic.
Строгая типизация проверяется для API, миграций и тестов. Тесты не используют внешние
ключи, не требуют весов и применяют миграции к временной БД.
