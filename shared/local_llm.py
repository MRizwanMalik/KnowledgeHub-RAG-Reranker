"""Local Hugging Face causal LM helpers (no API keys)."""
from __future__ import annotations

from shared.hf_cache import ensure_hf_cache_writable

ensure_hf_cache_writable()

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_CATALOG: dict[str, str] = {
    "Qwen2.5 0.5B Instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "TinyLlama 1.1B Chat": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Phi-2": "microsoft/phi-2",
}

DEFAULT_MODEL_KEY = "Qwen2.5 0.5B Instruct"


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_local_llm(model_id: str):
    device = _pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return tokenizer, model, device


def _format_contexts(contexts: list[str], max_chars: int = 6000) -> str:
    parts: list[str] = []
    total = 0
    for i, ctx in enumerate(contexts, 1):
        block = f"[{i}] {ctx.strip()}"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def rag_generate(
    tokenizer,
    model,
    device: str,
    system_prompt: str,
    user_query: str,
    contexts: list[str],
    *,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
) -> str:
    context_block = _format_contexts(contexts)
    user_block = (
        f"Context:\n{context_block}\n\nQuestion:\n{user_query}\n\n"
        "Answer using only the context above. If the answer is not in the context, say so."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_block},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = f"{system_prompt}\n\n{user_block}\n\nAssistant:"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 0.01),
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return text.strip()


def generate_local(
    tokenizer,
    model,
    device: str,
    system_prompt: str,
    user_text: str,
    *,
    history: list[dict] | None = None,
    max_new_tokens: int = 256,
    temperature: float = 0.4,
) -> str:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for turn in history or []:
        role = turn.get("role", "user")
        if role in ("user", "assistant"):
            messages.append({"role": role, "content": str(turn.get("content", ""))})
    messages.append({"role": "user", "content": user_text})
    if hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = system_prompt + "\n\nUser: " + user_text + "\n\nAssistant:"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 0.01),
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
