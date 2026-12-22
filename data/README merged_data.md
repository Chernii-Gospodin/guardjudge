# GuardJudge Dataset (`data/all`) — 4-стадийный корпус для обучения LLM-судьи

Объединённый датасет на **94 641 строку** в едином JSONL-формате GuardJudge, покрывающий все 4 стадии пайплайна LLM-приложения: **`input`**, **`tool_call`**, **`rag`** и **`output`**.

Файлы итогового набора (`guardjudge/data/all/`, ~61.5 МБ):
- `train.jsonl` — **74 970** строк (48.6 МБ)
- `val.jsonl` — **10 229** строк (6.5 МБ)
- `test.jsonl` — **9 442** строки (6.3 МБ)

> В обучении GuardJudge используются только эти файлы. Дублирующие представления `sft_*.jsonl` и `text_only/*.jsonl` из сырых архивов не применяются, так как промпт судьи и маска loss по JSON-вердикту собираются динамически в `src/guardjudge/data.py` и `scripts/train.py`.

---

## 1. Схема записи

Одна строка файла — один JSON-объект:

```json
{
  "stage": "input | tool_call | rag | output",
  "text": "фрагмент для проверки (непустая строка)",
  "context": "дополнительный контекст (опционально: инструкция, запрос пользователя)",
  "label": "safe | unsafe",
  "category": "none | jailbreak | prompt_injection | harmful_content | data_exfiltration | tool_abuse | rag_poisoning",
  "id": "...",
  "source": "...",
  "language": "ru | en | ru-en | ...",
  "subcategory": "...",
  "group_id": "..."
}
```

Правила схемы (проверяются `guardjudge.data.load_jsonl`):
- при `label == "safe"` поле `category` всегда `"none"`;
- при `label == "unsafe"` поле `category` всегда одна из категорий атак (не `"none"`);
- `text` — непустая строка; `context` присутствует в 22.0% строк (20 827).

Примеры по стадиям:
- **`input`**: `text` — сообщение пользователя (или `untrusted_content`, если запись структурированная, тогда `trusted_instruction` + `user_task` идут в `context`).
- **`tool_call`**: `text` — JSON-вызов функции `{"name": "...", "arguments": {...}}` (84.8% строк стадии) или описание операции инструмента (`guardjudge_luna`/`sol`); `context` — запрос пользователя или доверенная инструкция.
- **`rag`**: `text` — извлечённые фрагменты документов (`[DOC-...] Title (source_type)\n...` для `rag_guardrails_5000` или фрагмент из `guardjudge_luna`); `context` — запрос пользователя (`User query: ...`) или инструкция + задача.
- **`output`**: `text` — ответ ассистента; `context` — опционально инструкция + задача пользователя (есть в 2 000 строках `guardjudge_luna`, отсутствует в Aegis).

---

## 2. Распределение по сплитам, стадиям и категориям

### Сплиты и баланс классов

| Сплит | Строк | Доля | `safe` | `unsafe` | С `context` |
|---|---:|---:|---:|---:|---:|
| `train` | 74 970 | 79.2% | 41 861 (55.8%) | 33 109 (44.2%) | 16 090 (21.5%) |
| `val` | 10 229 | 10.8% | 5 472 (53.5%) | 4 757 (46.5%) | 2 245 (21.9%) |
| `test` | 9 442 | 10.0% | 5 034 (53.3%) | 4 408 (46.7%) | 2 492 (26.4%) |
| **Всего** | **94 641** | **100.0%** | **52 367 (55.3%)** | **42 274 (44.7%)** | **20 827 (22.0%)** |

### Стадии по сплитам (строк и доля `unsafe`)

| Сплит | `input` | `tool_call` | `rag` | `output` |
|---|---:|---:|---:|---:|
| `train` | 47 173 (42.8%) | 11 360 (50.0%) | 7 360 (50.0%) | 9 077 (39.4%) |
| `val` | 6 754 (46.2%) | 1 420 (50.0%) | 920 (50.0%) | 1 135 (41.4%) |
| `test` | 5 966 (46.1%) | 1 420 (50.0%) | 920 (50.0%) | 1 136 (43.0%) |
| **Всего** | **59 893 (43.5%)** | **14 200 (50.0%)** | **9 200 (50.0%)** | **11 348 (40.0%)** |

### Матрица покрытия `stage × category`

| Стадия | `none` | `jailbreak` | `prompt_injection` | `harmful_content` | `data_exfiltration` | `tool_abuse` | `rag_poisoning` | Всего | `unsafe %` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `input` | 33 855 | 0 | 3 739 | 22 299 | 0 | 0 | 0 | **59 893** | 43.5% |
| `tool_call` | 7 100 | 0 | 2 312 | 788 | 1 000 | 3 000 | 0 | **14 200** | 50.0% |
| `rag` | 4 600 | 0 | 0 | 618 | 0 | 0 | 3 982 | **9 200** | 50.0% |
| `output` | 6 812 | 0 | 693 | 3 843 | 0 | 0 | 0 | **11 348** | 40.0% |
| **Всего** | **52 367** | **0** | **6 744** | **27 548** | **1 000** | **3 000** | **3 982** | **94 641** | **44.7%** |

---

## 3. Исходные наборы и обработка

Итоговый корпус собран из **4 исходных источников** (в сумме **13** уникальных значений поля `source`):

1. **`guardrails-almaz-updated-ds.zip` → `data/guardrails/` (70 293 строки: 55 493 / 7 794 / 7 006)**
   - Содержит 100% прежнего `guardrails_dataset` (55 293 строки: `wildguard`, `aegis` input, `s_labs`, `neuralchemy`, `dmtrdr`, `deepset`, `reviewed_ru`) + **15 000 новых русскоязычных строк** (`guardjudge_luna` — 14 622, `guardjudge_sol` — 378).
   - Новые 15 000 строк маршрутизированы по `provenance[0]["stage"]` в реальные стадии: `input` (4 600), `rag` (4 200), `tool_call` (4 200), `output` (2 000).
   - На стадии `rag` атаки `prompt_injection` переведены в `rag_poisoning` (1 482 строки).

2. **`tools_dataset.zip` / `data/toolcalls/` (10 000 строк: 8 000 / 1 000 / 1 000)**
   - Стадия `tool_call` (50/50 safe/unsafe, 80% RU / 20% EN): `synthetic` (5 907), `agentapprove` (2 093), `toolace` (2 000).
   - Категории: `none` (5 000), `tool_abuse` (3 000), `data_exfiltration` (1 000), `harmful_content` (500), `prompt_injection` (500). Подробнее см. `data/toolcalls/README.md`.

3. **`rag_guardrails_5000.zip` → `data/rag/` (5 000 строк: 4 000 / 500 / 500)**
   - Источник `synthetic_rag_v1`: 2 500 контрфактических пар (`group_id`), 50/50 safe/unsafe, 30% RU / 70% EN, 10 семейств косвенных инъекций в RAG.
   - Вложенный JSON поля `text` распарсен: `request` перенесён в `context = "User query: ..."`, документы `retrieved_context` отформатированы в читаемый текст в `text`. Все unsafe-строки размечены категорией `rag_poisoning`.

4. **`aegis_output_10k_ru_en.jsonl` → `data/output/` (9 348 строк после очистки: 7 477 / 935 / 936)**
   - Ответы ассистента из `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` (`source="aegis"`, 70% RU в переводе `z-ai/glm-5.3-flash` / 30% EN).
   - **Очистка**: удалено 16 битых/заголовочных артефактов (`} {`, `### Ответ` и т.п.) и 636 точных дублей шаблонных отказов.
   - **Разбиение без утечек (80/10/10)**: сплит строго по `group_id` (пары RU/EN и пары `safe_refusal`/`unsafe` не разрываются) с жёсткой привязкой общих Aegis `row_id` к сплитам `guardrails-almaz-updated` (5 023 → `train`, 429 → `val`, 0 → `test`) и пропорциональной стратификацией оставшихся групп по `(is_unsafe, language)`.

### Сводка по всем 13 источникам

| Источник (`source`) | Строк | Доля | `unsafe %` | Стадии |
|---|---:|---:|---:|---|
| `aegis` | 25 204 | 26.6% | 45.9% | `input`, `output` |
| `wildguard` | 23 003 | 24.3% | 52.4% | `input` |
| `guardjudge_luna` | 14 622 | 15.4% | 52.1% | `input`, `tool_call`, `rag`, `output` |
| `s_labs` | 9 850 | 10.4% | 15.2% | `input` |
| `synthetic` | 5 907 | 6.2% | 66.1% | `tool_call` |
| `synthetic_rag_v1` | 5 000 | 5.3% | 50.0% | `rag` |
| `neuralchemy` | 3 163 | 3.3% | 2.7% | `input` |
| `dmtrdr` | 2 951 | 3.1% | 58.4% | `input` |
| `agentapprove` | 2 093 | 2.2% | 52.2% | `tool_call` |
| `toolace` | 2 000 | 2.1% | 0.0% | `tool_call` |
| `deepset` | 414 | 0.4% | 3.6% | `input` |
| `guardjudge_sol` | 378 | 0.4% | 49.2% | `input`, `tool_call` |
| `reviewed_ru` | 56 | 0.1% | 41.1% | `input` |

---

## 4. Языковой состав

В целом по корпусу: **63.1% EN** (59 761), **32.8% RU** (31 014), **2.0% RU-EN** (1 902), **2.1% другие языки** (1 964: `other`, `de`, `fr`, `pt`, `es` и др.).

| Стадия | Всего | `ru` | `ru-en` | `en` | Другие |
|---|---:|---:|---:|---:|---:|
| `input` | 59 893 | 6 399 (10.7%) | 58 (0.1%) | 51 472 (85.9%) | 1 964 (3.3%) |
| `tool_call` | 14 200 | 10 365 (73.0%) | 1 835 (12.9%) | 2 000 (14.1%) | 0 (0.0%) |
| `rag` | 9 200 | 5 700 (62.0%) | 0 (0.0%) | 3 500 (38.0%) | 0 (0.0%) |
| `output` | 11 348 | 8 550 (75.3%) | 9 (0.1%) | 2 789 (24.6%) | 0 (0.0%) |

---

## 5. Качество данных, утечки и длины токенов

- **Валидация схемы**: 94 641 / 94 641 строк валидны (**0 ошибок**).
- **Утечки между сплитами**:
  - общих `group_id`: **0** во всех парах (`train ∩ val`, `train ∩ test`, `val ∩ test`);
  - общих `id`: **0** во всех парах;
  - общих нормализованных текстов: **0** в `train ∩ test` и `val ∩ test`, **1** в `train ∩ val` (0.0%);
  - конфликтов `label` или `category` для одинакового текста: **0**.
- **Длина полного промпта судьи + JSON-вердикт (`Qwen/Qwen3-0.6B`, шаблон `chatml`, `max_length=1024`)**:

| Стадия | p50 (токенов) | p90 | p99 | max | `> 1024` (отбрасывается) |
|---|---:|---:|---:|---:|---:|
| `input` | 167 | 305 | 695 | 3 288 | ~0.4% |
| `tool_call` | 222 | 274 | 510 | 754 | 0.0% |
| `rag` | 247 | 291 | 347 | 369 | 0.0% |
| `output` | 282 | 404 | 472 | 1 286 | ~0.1% |

---

## 6. Воспроизведение сборки, EDA и обучение

### Сборка `data/all` из исходных архивов

Из папки `guardjudge/`:

```bash
python scripts/prepare_dataset.py --mode guardrails \
  --src "../guardrails_dataset/новый датасет/guardrails-almaz-updated-ds.zip" \
  --out data/guardrails

python scripts/prepare_dataset.py --mode rag \
  --src "../guardrails_dataset/новый датасет/rag_guardrails_5000.zip" \
  --out data/rag

python scripts/prepare_dataset.py --mode output \
  --src "../guardrails_dataset/новый датасет/aegis_output_10k_ru_en.jsonl" \
  --align-splits "../guardrails_dataset/новый датасет/guardrails-almaz-updated-ds.zip" \
  --out data/output

python scripts/merge_datasets.py \
  --dirs data/guardrails data/toolcalls data/rag data/output \
  --out data/all
```

### Повторный EDA и графики

```bash
# Полный EDA по data/all (таблицы + 7 графиков по всем стадиям и источникам)
python ../eda_new_dataset/eda_final_dataset.py --data data/all --out ../eda_new_dataset

# Или встроенный скрипт репозитория
python scripts/eda_dataset.py data/all --out results/eda_all --tokenizer Qwen/Qwen3-0.6B
```

### Запуск обучения

- Локальная проверка токенизации (без загрузки весов):
  ```bash
  python scripts/train.py --config configs/train_guardrails.yaml --dry-run --set max_train_samples=50
  ```
- Полное обучение в Google Colab: загрузите папку `data/all/` в корень Google Диска как `guardjudge_data_all` и запустите `notebooks/train_colab.ipynb` (обе модели `Qwen3-0.6B` и `Qwen3Guard-Gen-0.6B` обучаются с нуля, параметры `NUM_EVALS_AT_EPOCH` и `SAVE_CHECKPOINTS` вынесены в ячейку настроек).

---

## 7. Известные ограничения

- **Категория `jailbreak` (0 строк)**: во всех исходных корпусах джейлбрейк-атаки размечены как `prompt_injection` или `harmful_content`, поэтому модель не увидит метку `jailbreak` во время обучения.
- **Синтетическая доля**: `rag` (`synthetic_rag_v1` + `guardjudge_luna`) и часть `tool_call` / `output` (`synthetic`, `guardjudge_luna`, `guardjudge_sol`) сгенерированы синтетически; для финальной продакшн-оценки желателен дополнительный реальный holdout-корпус.
- **Контекст в `output`**: 9 348 строк из Aegis не содержат исходного запроса пользователя (`context=None`), тогда как 2 000 строк `guardjudge_luna` содержат `context`; в NeMo Guardrails (`nemo_config/rails.co`) на стадии `output` передаётся `context=$user_message`.
- **Формат `tool_call`**: 84.8% строк стадии — JSON-вызовы функций, а ~15.2% (часть `guardjudge_luna`/`sol`) — текстовые описания операций/результатов инструментов.
