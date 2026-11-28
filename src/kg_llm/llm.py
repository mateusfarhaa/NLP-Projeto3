"""Chamada ao LLM professor (Gemini, cota gratuita do Google AI Studio).

ask_json(prompt, cache_name) manda o prompt ao Gemini pedindo resposta em JSON
(temperatura 0) e devolve o JSON já convertido (lista ou dict), ou None se o
modelo devolveu um JSON inválido.

Cache em disco: data/interim/llm_cache/<cache_name>.jsonl, uma linha por
chamada, com a chave sha1(modelo + prompt) e o texto bruto da resposta. Uma
chamada que já está no cache não usa a rede, então dá pra rodar tudo de novo
(até sem a chave) e reaproveitar as respostas.

A chave GEMINI_API_KEY vem do ambiente ou do arquivo .env na raiz do repo. Ela
vai só no cabeçalho x-goog-api-key, nunca na URL nem em prints.

Limite de taxa: intervalo mínimo entre chamadas (LLM_RPM por minuto, padrão
12). Erros 429/500/503 são repetidos com esperas crescentes; se a cota diária
acabou, o script para com uma mensagem (rodar de novo continua pelo cache).
"""

from __future__ import annotations

import hashlib
import json
import os
import time

import requests

from kg_llm.config import DATA_INTERIM, LLM_MODEL, ROOT

CACHE_DIR = DATA_INTERIM / "llm_cache"
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RPM = float(os.environ.get("LLM_RPM", 12))
WAITS = [10, 30, 60, 120, 240]  # segundos de espera entre as tentativas

stats = {"calls": 0, "cached": 0, "invalid_json": 0}  # chamadas de verdade x respostas do cache
_caches = {}
_last_call = 0.0


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    env_file = ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip().removeprefix("export ").strip() == "GEMINI_API_KEY":
                key = value.strip().strip("'\"")
    if not key:
        raise SystemExit("GEMINI_API_KEY não encontrada (nem no ambiente nem no .env)")
    return key


def load_cache(cache_name: str) -> dict:
    if cache_name not in _caches:
        cache = {}
        path = CACHE_DIR / f"{cache_name}.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    item = json.loads(line)
                    cache[item["key"]] = item["response"]
        _caches[cache_name] = cache
    return _caches[cache_name]


def call_gemini(prompt: str) -> str:
    """Uma chamada ao generateContent, com limite de taxa e novas tentativas."""
    global _last_call
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    headers = {"x-goog-api-key": api_key(), "Content-Type": "application/json"}
    for attempt in range(len(WAITS) + 1):
        wait = _last_call + 60 / RPM - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        stats["calls"] += 1
        try:
            resp = requests.post(URL.format(model=LLM_MODEL), headers=headers, json=body, timeout=180)
        except requests.RequestException as error:
            status, message = "rede", type(error).__name__
        else:
            if resp.status_code == 200:
                # sem "candidates" (resposta bloqueada) vira texto vazio, ou seja, JSON inválido
                candidate = (resp.json().get("candidates") or [{}])[0]
                parts = candidate.get("content", {}).get("parts", [])
                return "".join(p.get("text", "") for p in parts if not p.get("thought"))
            status, message = resp.status_code, resp.text[:300]
            if status == 429 and "PerDay" in resp.text:
                raise SystemExit("cota diária do Gemini esgotada; rode de novo amanhã (o cache guarda o que já foi feito)")
            if status not in (429, 500, 503):
                raise SystemExit(f"erro {status} do Gemini: {message}")
        if attempt == len(WAITS):
            break
        print(f"  erro {status}; nova tentativa em {WAITS[attempt]} s")
        time.sleep(WAITS[attempt])
    raise SystemExit(f"o Gemini falhou {len(WAITS) + 1} vezes seguidas (último erro {status}: {message})")


def ask_json(prompt: str, cache_name: str):
    cache = load_cache(cache_name)
    key = hashlib.sha1((LLM_MODEL + "\n" + prompt).encode("utf-8")).hexdigest()
    if key in cache:
        stats["cached"] += 1
        text = cache[key]
    else:
        text = call_gemini(prompt)
        cache[key] = text
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(CACHE_DIR / f"{cache_name}.jsonl", "a") as f:
            f.write(json.dumps({"key": key, "response": text}, ensure_ascii=False) + "\n")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        stats["invalid_json"] += 1
        print(f"  aviso: resposta com JSON inválido ({len(text)} caracteres)")
        return None
