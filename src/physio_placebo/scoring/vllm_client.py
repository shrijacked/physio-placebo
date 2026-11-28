"""vLLM logprob client. Importing this module does not import vLLM until load()."""

from __future__ import annotations

import io
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from physio_placebo.paths import configs_dir
from physio_placebo.scoring.client import ScoreRequest
from physio_placebo.scoring.logprob import load_label_spec
from physio_placebo.scoring.vllm_extract import extract_label_logprobs, single_token_id


def load_model_spec() -> dict:
    return yaml.safe_load((configs_dir() / "models.yaml").read_text())


def _hub_cache_dir() -> Path:
    raw = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if raw:
        return Path(raw)
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _local_snapshot_ids(hf_id: str) -> list[str]:
    snaps = _hub_cache_dir() / ("models--" + hf_id.replace("/", "--")) / "snapshots"
    if not snaps.is_dir():
        return []
    return sorted(path.name for path in snaps.iterdir() if path.is_dir())


def _snapshot_from_disk(hf_id: str) -> str:
    """One commit directory, or an explicit ambiguity. Never pick among several."""
    found = _local_snapshot_ids(hf_id)
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        return "ambiguous:" + ",".join(found)
    return "not-in-hf-cache"


def hf_snapshot_id(hf_id: str) -> str:
    """Directory name of the local Hugging Face snapshot. No download.

    An incomplete snapshot (weights present, LICENSE and README absent) makes
    ``snapshot_download(local_files_only=True)`` raise IncompleteSnapshotError.
    That class subclasses LocalEntryNotFoundError, so the weights are still
    on disk. Read the snapshot directory in that case.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return "huggingface_hub-not-installed"
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError:  # huggingface_hub < 0.25
        from huggingface_hub.utils import LocalEntryNotFoundError
    try:
        path = snapshot_download(hf_id, local_files_only=True)
    except LocalEntryNotFoundError:
        return _snapshot_from_disk(hf_id)
    return Path(path).name


def prepare_vllm_runtime() -> None:
    """This box has no ninja; FlashInfer sampler JIT then kills engine warmup.

    Logprob scoring does not need that sampler.
    """
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")


def llm_engine_kwargs(spec: dict, model_cfg: dict) -> dict[str, Any]:
    """LLM() kwargs. Omit null quantization — vLLM 0.29 has no bitsandbytes."""
    kw: dict[str, Any] = {
        "model": model_cfg["hf_id"],
        "dtype": spec.get("dtype", "float16"),
        "max_logprobs": max(int(spec["logprobs_topk"]), 32),
    }
    quant = spec.get("quantization")
    if quant:
        kw["quantization"] = quant
    if model_cfg.get("max_model_len") is not None:
        kw["max_model_len"] = int(model_cfg["max_model_len"])
    elif spec.get("max_model_len") is not None:
        kw["max_model_len"] = int(spec["max_model_len"])
    if model_cfg.get("limit_mm_per_prompt"):
        kw["limit_mm_per_prompt"] = dict(model_cfg["limit_mm_per_prompt"])
    # vLLM 0.29 asks for 0.92 of the card. A shared A6000 with other jobs
    # free will not have that. Set VLLM_GPU_MEMORY_UTILIZATION to fit.
    util = os.environ.get("VLLM_GPU_MEMORY_UTILIZATION")
    if util:
        kw["gpu_memory_utilization"] = float(util)
    return kw


def pngs_to_pils(images: Sequence[bytes]) -> list[Any]:
    return [Image.open(io.BytesIO(b)).convert("RGB") for b in images]


def vl_user_content(prompt: str, n_images: int) -> list[dict[str, Any]]:
    """Images first, then the text prompt. Chat-template placeholder list."""
    if n_images < 1:
        return [{"type": "text", "text": prompt}]
    content: list[dict[str, Any]] = [{"type": "image"} for _ in range(n_images)]
    content.append({"type": "text", "text": prompt})
    return content


def vl_placeholder_prefix(n_images: int) -> str:
    return "".join("<|vision_start|><|image_pad|><|vision_end|>" for _ in range(n_images))


def build_sampling_params(SamplingParams: Any, label_ids: list[int], spec: dict) -> Any:
    """Full-vocab softmax; request label ids if this vLLM build supports it.

    Never sets allowed_token_ids — that renormalizes and is not the OSF rule.
    """
    base: dict[str, Any] = {
        "temperature": float(spec["temperature"]),
        "max_tokens": int(spec["max_tokens"]),
    }
    attempts: tuple[dict[str, Any], ...] = (
        {**base, "logprobs": len(label_ids), "logprob_token_ids": label_ids},
        {**base, "logprobs": -1},
        {**base, "logprobs": int(spec["logprobs_topk"])},
        base,
    )
    for kwargs in attempts:
        try:
            return SamplingParams(**kwargs)
        except (TypeError, ValueError):
            continue
        except Exception as exc:
            if type(exc).__name__ != "VLLMValidationError":
                raise
            continue
    return SamplingParams(**base)


class VLLMLogprobClient:
    def __init__(self, model_key: str, *, llm: Any | None = None, tokenizer: Any | None = None):
        self.model_key = model_key
        self.spec = load_model_spec()
        self.model_cfg = self.spec["models"][model_key]
        self.tokens: list[str] = list(load_label_spec()["tokens"])
        self._llm = llm
        self._tokenizer = tokenizer
        self._token_ids: dict[str, int] | None = None
        self.hf_snapshot = "not-loaded"

    def load(self) -> None:
        prepare_vllm_runtime()
        from vllm import LLM

        if self._llm is None:
            self._llm = LLM(**llm_engine_kwargs(self.spec, self.model_cfg))
        if self._tokenizer is None:
            self._tokenizer = self._llm.get_tokenizer()
        self._token_ids = {t: single_token_id(self._tokenizer, t) for t in self.tokens}
        self.hf_snapshot = hf_snapshot_id(self.model_cfg["hf_id"])

    def _wrap_chat(self, prompt: str) -> str:
        tok = self._tokenizer
        kwargs = dict(self.model_cfg.get("chat_kwargs") or {})
        if hasattr(tok, "apply_chat_template"):
            try:
                return tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    **kwargs,
                )
            except TypeError:
                kwargs.pop("enable_thinking", None)
                return tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    **kwargs,
                )
        return prompt

    def _wrap_vl(self, prompt: str, images: Sequence[bytes]) -> dict[str, Any]:
        pils = pngs_to_pils(images)
        tok = self._tokenizer
        kwargs = dict(self.model_cfg.get("chat_kwargs") or {})
        if tok is not None and hasattr(tok, "apply_chat_template"):
            try:
                text = tok.apply_chat_template(
                    [{"role": "user", "content": vl_user_content(prompt, len(pils))}],
                    tokenize=False,
                    add_generation_prompt=True,
                    **kwargs,
                )
            except TypeError:
                text = self._wrap_chat(vl_placeholder_prefix(len(pils)) + "\n" + prompt)
        else:
            text = self._wrap_chat(vl_placeholder_prefix(len(pils)) + "\n" + prompt)
        mm: Any = pils[0] if len(pils) == 1 else pils
        return {"prompt": text, "multi_modal_data": {"image": mm}}

    def _wrap_messages(self, messages: Sequence[tuple[str, str]]) -> str:
        """Chat-template a multi-turn prompt. No system message is added."""
        chat = [{"role": role, "content": content} for role, content in messages]
        if any(turn["role"] == "system" for turn in chat):
            raise ValueError("Phase 2 prompts do not use a system message")
        tok = self._tokenizer
        kwargs = dict(self.model_cfg.get("chat_kwargs") or {})
        if tok is not None and hasattr(tok, "apply_chat_template"):
            try:
                return tok.apply_chat_template(
                    chat,
                    tokenize=False,
                    add_generation_prompt=True,
                    **kwargs,
                )
            except TypeError:
                kwargs.pop("enable_thinking", None)
                return tok.apply_chat_template(
                    chat,
                    tokenize=False,
                    add_generation_prompt=True,
                    **kwargs,
                )
        parts = [f"{role}: {content}" for role, content in messages]
        return "\n".join(parts) + "\nassistant:"

    def render_request(self, req: ScoreRequest) -> Any:
        """The string or multimodal payload for one score request."""
        if req.messages and req.images:
            raise ValueError("Phase 2 messages cannot be combined with images")
        if req.messages:
            return self._wrap_messages(req.messages)
        if req.images:
            return self._wrap_vl(req.prompt, req.images)
        return self._wrap_chat(req.prompt)

    def score_prompts(self, prompts: Sequence[str]) -> list[dict[str, float]]:
        return self.score_requests([ScoreRequest(p) for p in prompts])

    def score_requests(self, requests: Sequence[ScoreRequest]) -> list[dict[str, float]]:
        from vllm import SamplingParams

        if self._llm is None or self._token_ids is None:
            self.load()
        assert self._llm is not None and self._token_ids is not None
        payloads: list[Any] = [self.render_request(req) for req in requests]
        params = build_sampling_params(
            SamplingParams, list(self._token_ids.values()), self.spec
        )
        outputs = self._llm.generate(payloads, params)
        tables: list[dict[str, float]] = []
        for out in outputs:
            step = out.outputs[0].logprobs[0]
            tables.append(extract_label_logprobs(step, self._token_ids))
        return tables
