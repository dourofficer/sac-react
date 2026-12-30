"""OpenAI-compatible vLLM client supporting multi-replica round-robin, model selection, and thinking toggle."""
import itertools
import os
import re
import threading
import time

import requests

_lock = threading.Lock()
_ports_str = None
_ports_cycle = None


def _next_port() -> int:
    global _ports_str, _ports_cycle
    raw = os.environ.get("SAC_PORTS", "18410,18411")
    with _lock:
        if raw != _ports_str or _ports_cycle is None:
            _ports_str = raw
            _ports_cycle = itertools.cycle(int(p.strip()) for p in raw.split(",") if p.strip())
        return next(_ports_cycle)


def chat(messages, model=None, max_tokens=2048, enable_thinking=False):
    model = model or os.environ.get("SAC_MODEL", "qwen3.5-9b")
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
    }
    # Pass enable_thinking only for Qwen3 / Qwen3.5 models (Llama doesn't use it)
    if "qwen3" in model.lower():
        body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
        if enable_thinking and max_tokens < 4096:
            body["max_tokens"] = 4096

    for attempt in range(5):
        port = _next_port()
        try:
            resp = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, timeout=300)
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            text = (msg.get("content") or "").strip()
            # Strip inline <think>...</think> blocks if server did not separate reasoning_content
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            usage = data.get("usage") or {}
            return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 16))
