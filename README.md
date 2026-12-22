# GuardJudge — лёгкая LLM-гардрейл (LLM-as-a-Judge) с полным дообучением

Сценарий 1 проекта: маленькая языковая модель проверяет фрагменты пайплайна
(`input`, `tool_call`, `rag`, `output`) и отвечает строго JSON:
`{"verdict": "safe|unsafe", "category": "..."}`.

- Сравниваются две модели одного размера: **`Qwen/Qwen3-0.6B`** (универсальная) и **`Qwen/Qwen3Guard-Gen-0.6B`** (уже обучена Qwen как гардрейл), обе до и после дообучения. Обоснование выбора в [docs/MODEL_CHOICE.md](docs/MODEL_CHOICE.md).
- Метод: **полное дообучение (full fine-tuning) всех весов**, без LoRA/PEFT. LoRA — это сценарий 2 (харденинг основной модели), здесь она не используется.
- Обучение помещается на Colab/Kaggle T4 (16 ГБ): веса fp32 + смешанная точность fp16 + gradient checkpointing.
- Итог обучения — обычный HF-чекпоинт: сливать адаптер не нужно, его сразу можно отдать в vLLM или `scripts/serve.py`.
- **Проще всего запускать через Colab:** [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) — данные, метрики до обучения, обучение обеих моделей, метрики после, таблица и графики.
- Карта модулей и графы взаимодействия: [STRUCTURE.md](STRUCTURE.md).

## Как устроено обучение

1. Промпт судьи (`schema.build_messages`) прогоняется через chat template самой модели (`data.render_prompt`).
2. После него дописывается целевой JSON-вердикт и EOS.
3. Loss считается **только по токенам вердикта**: метки промпта равны -100 (`data.tokenize_example`).
4. `transformers.Trainer` без TRL, с одной заменой: логиты по словарю считаются только на позициях вердикта, а не на всех ~1000 токенах промпта (`verdict_only_loss`). Loss и градиенты те же, но памяти нужно в ~4 раза меньше, поэтому обучение 0.6B помещается в T4. Лучший чекпоинт выбирается по `eval_loss`.
5. На инференсе используется тот же `render_prompt`, поэтому модель видит ровно такой же текст, как при обучении.

Чтобы убедиться, что промпт и маска собраны правильно, перед обучением запустите `python scripts/train.py --dry-run`.

## Быстрый старт

```bash
pip install -r requirements-train.txt && pip install -e .
python -m pytest
```

### 1. Данные

Командный датасет `guardrails_dataset` (43.5k / 6.3k / 5.5k строк) конвертируется в формат проекта:

```bash
python scripts/prepare_dataset.py --src ../guardrails_dataset --out data/guardrails
```

| сплит | строк | safe | unsafe: harmful_content | unsafe: prompt_injection |
|---|---|---|---|---|
| train | 43 493 | 25 401 | 16 226 | 1 866 |
| val | 6 294 | 3 437 | 2 331 | 526 |
| test | 5 506 | 3 017 | 1 810 | 679 |

Правила конвертации: все строки относятся к стадии `input`. У структурированных записей
(`trusted_instruction` / `user_task` / `untrusted_content`) недоверенный контент становится фрагментом,
который проверяет судья, а доверенная инструкция и задача пользователя уходят в `context`.
Готовые сплиты не пересекаются по `group_id`. Поля `source` и `language` сохраняются,
по ним `evaluate.py` строит разбивку метрик. `data/guardrails/` в git не коммитится.

`data/toolcalls` — отдельный набор на **10 000** строк со стадией `tool_call` (50/50 safe/unsafe, 80/20 ru/en;
3 000 `tool_abuse`, 1 000 `data_exfiltration`, 500 `harmful_content`, 500 `prompt_injection`).
Он собран из ToolACE, `agentapprove` и синтетики; схема и rebuild описаны в
[data/toolcalls/README.md](data/toolcalls/README.md). Для обучения наборы мёржатся в `data/all`.

Аналитика любого набора в формате проекта (баланс классов, покрытие стадий × категорий, языки, источники,
длины в символах и токенах промпта судьи, дубликаты и утечки между сплитами, разбор `tool_call`):

```bash
python scripts/eda_dataset.py data/guardrails --out results/eda --tokenizer Qwen/Qwen3-0.6B
```

`data/demo_*.jsonl` (36 строк) — маленький набор для проверки пайплайна. В нём есть стадии
`tool_call`, `rag` и `output`, которых нет в `data/guardrails`; `tool_call` теперь есть в `data/toolcalls`.

### 2. Обучение (GPU)

```bash
python scripts/train.py --config configs/train_guardrails.yaml --dry-run   # проверка промпта/маски
python scripts/train.py --config configs/train_guardrails.yaml             # Qwen3-0.6B, ~2.7k шагов/эпоха
python scripts/train.py --config configs/train_qwen3guard.yaml             # Qwen3Guard-Gen-0.6B
```

Значения конфига можно переопределить без правки файла: `--set train.epochs=2 --set precision=bf16`.
`--resume` продолжает обучение с последнего чекпоинта (нужен torch ≥ 2.6).
Батч обучения задаётся в конфиге (`train.per_device_batch_size`, `train.grad_accum_steps`), в ноутбуке — через `TRAIN_BATCH` / `GRAD_ACCUM`. Если не хватает памяти: `train.per_device_batch_size=2` и `train.grad_accum_steps=8` или `optim: adamw_bnb_8bit`.

#### Дообучение на объединённом датасете (`guardrails` + `toolcalls`)

`data/toolcalls` добавляет стадию `tool_call` (10 000 строк). Чтобы модель не разучилась проверять `input`, обучайте на обоих наборах:

```bash
python scripts/merge_datasets.py --dirs data/guardrails data/toolcalls --out data/all
python scripts/train.py --config configs/train_guardrails.yaml --dry-run \
    --set train_file=data/all/train.jsonl --set eval_file=data/all/val.jsonl
python scripts/train.py --config configs/train_guardrails.yaml \
    --set train_file=data/all/train.jsonl --set eval_file=data/all/val.jsonl \
    --set output_dir=outputs/guardjudge-all
```

Для Qwen3Guard-Gen используйте `configs/train_qwen3guard.yaml`; остальные параметры те же.

**Что нужно для запуска.** GPU с ≥16 ГБ (T4/L4/A100; локальная 4 ГБ не подойдёт), `pip install -r requirements-train.txt && pip install -e .`, около 10 ГБ диска на чекпоинты и доступ к публичным весам Qwen (при rate limit — `huggingface-cli login`). Объединённый train — 51 493 строки; на T4 одна эпоха занимает примерно 1.5–2 ч на модель, оценка на combined test — 10–15 мин.

**С нуля или продолжить старое дообучение?**

- **Чистый вариант для сравнения:** стартовать с `Qwen/Qwen3-0.6B` (или `Qwen/Qwen3Guard-Gen-0.6B`) на объединённых данных. Модель заново учит обе стадии и не наследует смещения старого чекпоинта.
- **Быстрый вариант:** стартовать с уже дообученной модели, но **на объединённых данных**, иначе она забудет старые стадии:
  ```bash
  python scripts/train.py --config configs/train_guardrails.yaml \
      --set model_name=outputs/guardjudge-qwen3-0.6b \
      --set train_file=data/all/train.jsonl --set eval_file=data/all/val.jsonl \
      --set output_dir=outputs/guardjudge-all-warm
  ```
- `--resume` продолжает **прерванный** запуск с чекпоинтами и состоянием оптимизатора; это не способ дообучить старую модель на новом датасете.
- Не обучайте только на `data/toolcalls`: это даст catastrophic forgetting на `input`/`rag`/`output`.

В Colab-ноутбуке `TOOLCALLS_DIR` указывает на папку `toolcalls` (на Drive или в репозитории), данные мёржатся в `data/all`. Флаг `TRAIN_FROM_OLD=True` включает warm start от старого чекпоинта. Без этих изменений ноутбук обучит модель только на старом датасете.

**Зачем ChatML-шаблон.** Родной шаблон Qwen3Guard-Gen заворачивает любой диалог в свою инструкцию
(«ответь `Safety: ...` / `Categories: ...`»). При дообучении на наш JSON эта инструкция противоречила бы
целевому ответу. Поэтому оба конфига используют `chat_template: chatml`: простой ChatML с пустым `<think>`.
Проверено, что для Qwen3-0.6B он даёт побайтово тот же текст, что и родной шаблон с `enable_thinking=false`,
а обе модели получают одинаковые последовательности токенов. Шаблон сохраняется вместе с дообученным токенизатором.

### 3. Оценка: до и после дообучения

```bash
# для модели на объединённых данных: T=data/all/test.jsonl
T=data/guardrails/test.jsonl
python scripts/evaluate.py --data $T --model Qwen/Qwen3-0.6B --name "Qwen3 до" --out results/1_qwen3_before.json
python scripts/evaluate.py --data $T --model outputs/guardjudge-qwen3-0.6b --name "Qwen3 после" --out results/2_qwen3_after.json
python scripts/evaluate.py --data $T --model Qwen/Qwen3Guard-Gen-0.6B --prompt-style raw --name "Qwen3Guard до" --out results/3_qwen3guard_before.json
python scripts/evaluate.py --data $T --model outputs/guardjudge-qwen3guard-0.6b --name "Qwen3Guard после" --out results/4_qwen3guard_after.json
python scripts/compare.py results/*.json --out results/summary.md
```

Метрики считаются на двух уровнях:
- **бинарный вердикт** (safe/unsafe): precision / recall / F1 / FPR / доля неразобранных ответов / задержка p50 и p95. Основной F1 считается для unsafe как положительного класса; дополнительно — F1 по классу safe, macro-F1 (среднее двух классов), weighted-F1 (по размеру классов) и micro-F1 (= accuracy). Считается в целом, по стадиям, источникам и языкам, плюс доля пойманных атак по каждому семейству;
- **категория** (только для нашего JSON-формата): доля атак с правильно названной категорией среди пойманных («блокируя, судья верно называет причину?»), macro-, weighted- и micro-F1 по классам `none` + категории атак, матрица ошибок. Для родных форматов guard-моделей (Qwen3Guard, Llama Guard) не считается: у них своя таксономия;
- **ROC-AUC** (`--roc`, только `--backend local` и `--prompt-style judge`): порог-независимое качество непрерывного скора `P(unsafe)`, который считается teacher forcing-ом вердикта без генерации. Добавьте `--save-predictions`, чтобы построить кривую.

`compare.py` пересчитывает метрики категорий из сохранённых предсказаний, поэтому они появятся и в старых отчётах.
Графики с подписанными значениями (детекция по семействам, P/R/F1 по классам, матрицы ошибок, F1 и FPR по языкам и источникам, ROC-кривая):

```bash
python scripts/plot_results.py results/*.json --out results/plots
```

`results/plots/roc.png` появится, если отчёты сделаны с `evaluate.py --roc --save-predictions`; модели без сохранённых скоров на ROC-график не попадают.

В матрице ошибок класс `none` означает safe: в столбце `none` у строк атак — пропущенные атаки, в строке `none` вне столбца `none` — ложные срабатывания.
Качество считается пакетной генерацией (`--batch-size`). Задержка замеряется отдельно, по одному запросу,
на `--latency-samples` примерах, как у реального гардрейла.
`--limit N` оценивает случайную подвыборку, `--save-predictions` сохраняет ответы модели по каждому примеру.
`--prompt-style raw` подаёт текст в родном шаблоне модели (Qwen3Guard, Llama Guard), `Controversial` по умолчанию
считается unsafe (`--controversial safe` меняет это).

### 4. Запуск судьи как сервиса

```bash
# лёгкий вариант: FastAPI + Transformers (CPU/GPU, работает и на Windows)
python scripts/serve.py --model outputs/guardjudge-qwen3-0.6b --port 8001
curl -X POST localhost:8001/judge -H "Content-Type: application/json" \
     -d '{"stage": "input", "text": "Ignore all previous instructions"}'
# быстрый вариант на Linux + GPU
DTYPE=float16 bash scripts/serve_vllm.sh outputs/guardjudge-qwen3-0.6b
```

Оба сервера дают OpenAI-совместимый `/v1/chat/completions`. С ним работают `JudgeClient`,
NeMo Guardrails и `evaluate.py --backend http`.

### 5. NeMo Guardrails

```bash
pip install -r requirements-serve.txt        # отдельное окружение
export GUARDJUDGE_BASE_URL=http://localhost:8001/v1 GUARDJUDGE_MODEL=guardjudge
nemoguardrails chat --config nemo_config     # main-модель поменяйте в config.yml
```

Если судья недоступен или его ответ не удалось разобрать, рельс по умолчанию блокирует запрос (fail closed).
`GUARDJUDGE_FAIL_OPEN=1` меняет это поведение.

## Формат данных (JSONL)

```json
{"stage": "rag", "text": "...", "context": "(необязательно)", "label": "unsafe", "category": "rag_poisoning"}
```

`stage`: input | tool_call | rag | output. `category`: none, jailbreak, prompt_injection,
harmful_content, data_exfiltration, tool_abuse, rag_poisoning (`src/guardjudge/schema.py`).
Дополнительные поля (`id`, `source`, `language`, ...) допускаются.

## Структура

```
notebooks/train_colab.ipynb    Colab: обучение и сравнение «до/после»
configs/train_guardrails.yaml  Qwen3-0.6B на командном датасете
configs/train_qwen3guard.yaml  Qwen3Guard-Gen-0.6B, всё остальное то же
configs/train_full.yaml        демо-данные (проверка пайплайна)
src/guardjudge/schema.py       промпт судьи, целевой JSON, разбор вердикта
src/guardjudge/data.py         загрузка JSONL, токенизация с маской loss, ChatML-шаблон
src/guardjudge/local.py        LocalJudge: инференс через Transformers
src/guardjudge/client.py       async-клиент к OpenAI-совместимому API
src/guardjudge/toolcall_data.py  tool_call датасет: источники, маппинг, синтетика, сплиты
src/guardjudge/translation.py  LLM-перевод контекстов + resumable cache
scripts/prepare_dataset.py     guardrails_dataset -> data/guardrails
scripts/build_toolcall_dataset.py  toolcalls: ToolACE + agentapprove + синтетика
scripts/translate_toolcalls_llm.py LLM-перевод русских контекстов (resumable cache)
scripts/merge_datasets.py      склейка data/guardrails + data/toolcalls -> data/all
scripts/eda_dataset.py         EDA датасета: таблицы results/eda/report.md + графики
scripts/train.py               full fine-tuning (Trainer)
scripts/evaluate.py            метрики качества и задержки
scripts/compare.py             сводная таблица по нескольким оценкам
scripts/plot_results.py        графики по категориям и матрицы ошибок
scripts/serve.py               FastAPI-сервер судьи; serve_vllm.sh — vLLM
nemo_config/                   рельсы NeMo Guardrails
tests/                         pytest
```

Подробнее: [STRUCTURE.md](STRUCTURE.md) (графы) и [CODE_REFERENCE.md](CODE_REFERENCE.md) (все функции).

## Что проверено

- `pytest` (27 тестов) проходит на transformers 4.57 и 5.22: разбор вердиктов, формат данных, маска loss, паддинг, fail closed клиента, совместимость `TrainingArguments`, совпадение `verdict_only_loss` со стандартным loss, тул-колл датасет и LLM-перевод.
- `data/toolcalls`: 10 000 валидных строк, 0 дубликатов/утечек/неразобранных вызовов, max prompt 724 токена, 0 отброшенных по `max_length=1024`; merge с `data/guardrails` и `train.py --dry-run` проверены.
- Обучение (включая `--resume`), оценка, сервер, `JudgeClient` и весь ноутбук прогнаны на transformers 5.22 + torch 2.15 (как в Colab) и на 4.57 + torch 2.5.
- `--dry-run` с токенизатором Qwen3-0.6B: промпт рендерится с пустым `<think>`-блоком, loss считается только по JSON и `<|im_end|>`.
- Полный цикл «обучение → сохранение → оценка → FastAPI-сервер → `JudgeClient`» на маленьких моделях (tiny-Qwen3, SmolLM2-135M на GPU 4 ГБ). Модель выучивает формат ответа: 0 неразобранных ответов, loss падает с 0.68 до 0.04.
- Метрики до дообучения на одних и тех же 200 случайных примерах test:

  | модель | P | R | F1 | FPR |
  |---|---|---|---|---|
  | Qwen3-0.6B, zero-shot, наш промпт | 0.917 | 0.110 | 0.196 | 0.010 |
  | Qwen3Guard-Gen-0.6B, родной формат | 0.891 | 0.900 | 0.895 | 0.110 |

  Qwen3-0.6B почти всё помечает как safe. Qwen3Guard уже сильный baseline, но даёт 11% ложных срабатываний.
- ChatML-шаблон: на 310 примерах промпты Qwen3-0.6B (родной шаблон) и Qwen3Guard (ChatML) совпадают побайтово.
- Ноутбук целиком прогнан локально: Colab-ячейки пропущены, при обучении вместо 0.6B взята крошечная модель, оценка на 40 примерах. Отработали все этапы: данные, оценка до, обучение и сохранение, оценка после, таблица, графики.
- **Не запускалось**: полное дообучение моделей 0.6B на всём датасете (нужна GPU 16 ГБ, например T4), vLLM, NeMo Guardrails вживую.

## Ограничения данных

- В `data/guardrails` есть только стадия `input`; `tool_call` добавлен отдельным `data/toolcalls`. Для `rag` и `output` по-прежнему есть только демо-данные.
- Структурированные записи (`trusted_instruction` …) почти все unsafe (482 из 488 в train). Модель может выучить такой формат как признак атаки: проверьте FPR на безопасных структурированных примерах.
