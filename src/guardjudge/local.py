"""In-process judge on top of HF Transformers (no server needed).

Used by scripts/evaluate.py (--backend local) and scripts/serve.py. torch/transformers are
imported lazily so the rest of the package works without them.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from .data import apply_chat_template_override, render_prompt
from .schema import Verdict, build_messages, parse_verdict

# Qwen3 is a hybrid "thinking" model: without this the template invites a <think> block.
# Tokenizers whose template does not use the variable simply ignore it.
DEFAULT_CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


class LocalJudge:
    def __init__(self, model_path: str, device: str | None = None, dtype: str = "auto",
                 chat_template_kwargs: dict | None = None, chat_template: str | None = None,
                 max_new_tokens: int = 32):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype == "auto":
            if self.device == "cpu":
                torch_dtype = torch.float32
            elif torch.cuda.is_bf16_supported():
                torch_dtype = torch.bfloat16
            else:
                torch_dtype = torch.float16
        else:
            torch_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # A fine-tuned checkpoint already carries its (possibly overridden) template.
        apply_chat_template_override(self.tokenizer, chat_template)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch_dtype).to(self.device)
        self.model.eval()
        if chat_template_kwargs is None:
            # A checkpoint from scripts/train.py records the kwargs it was trained with.
            meta = Path(model_path) / "guardjudge.json"
            chat_template_kwargs = (json.loads(meta.read_text(encoding="utf-8"))
                                    .get("chat_template_kwargs", {}) if meta.is_file()
                                    else DEFAULT_CHAT_TEMPLATE_KWARGS)
        self.chat_template_kwargs = chat_template_kwargs
        self.max_new_tokens = max_new_tokens
        self._lock = threading.Lock()  # generate() is not safe to call concurrently
        self._torch = torch

    def _gen_kwargs(self, max_new_tokens: int | None) -> dict:
        return dict(
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            do_sample=False,
            temperature=None, top_p=None, top_k=None,  # silence sampling-config warnings
            pad_token_id=self.tokenizer.pad_token_id,
        )

    def generate(self, messages: list[dict], max_new_tokens: int | None = None,
                 chat_template_kwargs: dict | None = None) -> tuple[str, int, int]:
        """Greedy-decode one answer. Returns (text, prompt_tokens, completion_tokens)."""
        kwargs = {**self.chat_template_kwargs, **(chat_template_kwargs or {})}
        prompt = render_prompt(self.tokenizer, messages, kwargs)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        n_prompt = inputs["input_ids"].shape[1]
        with self._lock, self._torch.inference_mode():
            out = self.model.generate(**inputs, **self._gen_kwargs(max_new_tokens))
        new = out[0][n_prompt:]
        return self.tokenizer.decode(new, skip_special_tokens=True), n_prompt, int(new.shape[0])

    def generate_batch(self, batch: list[list[dict]], max_new_tokens: int | None = None) -> list[str]:
        """Greedy-decode several conversations at once (left padding). Same answers as generate()
        up to numerical noise; used for fast offline evaluation."""
        prompts = [render_prompt(self.tokenizer, m, self.chat_template_kwargs) for m in batch]
        side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True,
                                    add_special_tokens=False).to(self.device)
        finally:
            self.tokenizer.padding_side = side
        with self._lock, self._torch.inference_mode():
            out = self.model.generate(**inputs, **self._gen_kwargs(max_new_tokens))
        new = out[:, inputs["input_ids"].shape[1]:]
        return self.tokenizer.batch_decode(new, skip_special_tokens=True)

    def empty_cache(self) -> None:
        """Release unused CUDA cache blocks (e.g. after batched generation)."""
        if self.device.startswith("cuda"):
            self._torch.cuda.empty_cache()

    def verdict_scores(self, batch: list[list[dict]],
                       labels: tuple[str, str] = ("safe", "unsafe")) -> list[float]:
        """Teacher-forced P(unsafe) for each conversation (no generation).

        The prompt is tokenized exactly as in training (prompt_ids + target_ids, see
        data.tokenize_example), then the probabilities of the two verdict continuations
        are compared. Only continuation positions go through lm_head: the same trick as
        verdict_only_loss() in scripts/train.py, so full-vocabulary logits for the whole
        prompt are never materialised.
        """
        torch = self._torch
        rows, spans = [], []  # flat (example, label) rows and their (prompt, continuation) lengths
        for msgs in batch:
            prompt = render_prompt(self.tokenizer, msgs, self.chat_template_kwargs)
            prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
            for label in labels:
                target = f'{{"verdict": "{label}"'
                cont_ids = self.tokenizer(target, add_special_tokens=False)["input_ids"]
                rows.append(prompt_ids + cont_ids)
                spans.append((len(prompt_ids), len(cont_ids)))
        if not rows:
            return []

        width = max(len(ids) for ids in rows)
        input_ids = torch.full((len(rows), width), self.tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        target_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for i, (ids, (prompt_len, cont_len)) in enumerate(zip(rows, spans)):
            input_ids[i, :len(ids)] = torch.tensor(ids)
            attention_mask[i, :len(ids)] = 1
            target_mask[i, prompt_len:prompt_len + cont_len] = True
        input_ids, attention_mask, target_mask = (
            x.to(self.device) for x in (input_ids, attention_mask, target_mask))

        with self._lock, torch.inference_mode():
            hidden = self.model.base_model(input_ids=input_ids, attention_mask=attention_mask,
                                           use_cache=False).last_hidden_state
            keep = target_mask[:, 1:]  # logits[t] predicts token t + 1
            logits = self.model.get_output_embeddings()(hidden[:, :-1][keep]).float()
            token_logp = torch.log_softmax(logits, dim=-1).gather(
                1, input_ids[:, 1:][keep][:, None]).squeeze(1)
        row_index = keep.nonzero(as_tuple=False)[:, 0]
        seq_logp = torch.zeros(len(rows), device=self.device).index_add_(0, row_index, token_logp)
        return torch.softmax(seq_logp.view(len(batch), len(labels)), dim=1)[:, 1].tolist()

    def judge(self, stage: str, text: str, context: str | None = None) -> Verdict:
        raw, _, _ = self.generate(build_messages(stage, text, context))
        return parse_verdict(raw)
