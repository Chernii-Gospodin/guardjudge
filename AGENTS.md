# Agent notes

- **Never run or fine-tune large models locally.** This machine has a 4 GB
  laptop GPU; loading 0.6B+ weights for training/evaluation will exhaust memory.
  Use Colab/Kaggle or a remote GPU for `scripts/train.py` and full-model
  `scripts/evaluate.py` runs.
- Dataset building uses the cached LLM translations in
  `data/toolcalls/translations_ru.json`; no model runs during the build. The
  small CPU Marian model (`Helsinki-NLP/opus-mt-en-ru`, ~77M) is only a fallback
  and the tokenizer is used for EDA. That is the intended local scope.
- Do not start vLLM, 0.6B inference, or full training just to verify a data
  change. Validate the JSONL with `pytest` and `scripts/eda_dataset.py`
  (tokenizer only) instead.
