"""Rotula pares candidatos com o LLM professor (Gemini).

Lê um CSV no formato "pares" do P2, manda os pares em lotes de LLM_BATCH_SIZE
(prompt zero-shot ou few-shot de prompts.py) e salva
data/interim/llm_labels/<nome>_<modo>.csv com as colunas pair_id e llm_label.

Cada rótulo é conferido: se não é permitido para o tipo do par vira NONE
(conta como inválido), e par que não voltou na resposta também vira NONE
(conta como faltando). As respostas ficam no cache llm_cache/<nome>_<modo>.jsonl,
então rodar de novo não gasta cota.

Uso:
    PYTHONPATH=src python -m kg_llm.label_pairs --pairs data/interim/train_subset.csv --mode few --name train
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from kg_llm import llm
from kg_llm.config import DATA_INTERIM, LLM_BATCH_SIZE, NONE_LABEL
from kg_llm.prompts import allowed_labels, build_prompt

OUT_DIR = DATA_INTERIM / "llm_labels"


def answers_to_dict(answer) -> dict:
    """Converte a resposta do modelo em {id: rótulo}; aceita lista ou dict com uma lista dentro."""
    if isinstance(answer, dict):
        answer = next((v for v in answer.values() if isinstance(v, list)), [])
    labels = {}
    for item in answer or []:
        if isinstance(item, dict) and "id" in item:
            labels[str(item["id"])] = str(item.get("label", "")).strip().upper()
    return labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--mode", choices=["zero", "few"], required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--batch-size", type=int, default=LLM_BATCH_SIZE)
    args = parser.parse_args()

    pairs = pd.read_csv(args.pairs)
    pairs["pair_id"] = pairs["pair_id"].astype(str)
    cache_name = f"{args.name}_{args.mode}"
    start = time.time()

    labels, invalid, missing = [], 0, 0
    n_batches = (len(pairs) + args.batch_size - 1) // args.batch_size
    for b in range(n_batches):
        batch = pairs.iloc[b * args.batch_size:(b + 1) * args.batch_size]
        answer = answers_to_dict(llm.ask_json(build_prompt(batch, args.mode), cache_name))
        for row in batch.itertuples():
            label = answer.get(row.pair_id)
            if label is None:
                missing += 1
                label = NONE_LABEL
            elif label not in allowed_labels(row.pair_type):
                invalid += 1
                label = NONE_LABEL
            labels.append(label)
        print(f"lote {b + 1}/{n_batches}: {len(answer)} respostas ({time.time() - start:.0f} s)")

    out = pd.DataFrame({"pair_id": pairs["pair_id"], "llm_label": labels})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_DIR / f"{cache_name}.csv", index=False)

    print("\nRótulos do LLM:")
    print(out["llm_label"].value_counts().to_string())
    print("\nPor tipo de par:")
    print(pd.crosstab(pairs["pair_type"], out["llm_label"]).to_string())
    print(f"\ninválidos (rótulo não permitido -> NONE): {invalid}")
    print(f"faltando (id sem resposta -> NONE): {missing}")
    print(f"respostas com JSON inválido: {llm.stats['invalid_json']}")
    print(f"chamadas ao Gemini: {llm.stats['calls']} (+ {llm.stats['cached']} lotes do cache)")
    print(f"tempo: {time.time() - start:.0f} s")
    print(f"salvo em {OUT_DIR / f'{cache_name}.csv'}")


if __name__ == "__main__":
    main()
