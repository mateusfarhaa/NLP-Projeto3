"""Sorteia o subconjunto de treino que o LLM professor vai rotular.

Pega LLM_TRAIN_SIZE (5.000) dos 39.596 pares de treino do P2, estratificado
por tipo de par: cada tipo recebe uma cota proporcional ao seu tamanho, com um
mínimo de FLOOR pares para que os tipos raros também apareçam. O que sobra ou
falta para fechar o total sai do tipo mais frequente. As colunas são as mesmas
do arquivo de entrada.

Uso: PYTHONPATH=src python -m kg_llm.sample_train
"""

from __future__ import annotations

import pandas as pd

from kg_llm.config import DATA_INTERIM, LLM_TRAIN_SIZE, P2_TRAIN_PAIRS, SEED

FLOOR = 400
OUT_FILE = DATA_INTERIM / "train_subset.csv"


def main() -> None:
    pairs = pd.read_csv(P2_TRAIN_PAIRS)
    counts = pairs["pair_type"].value_counts()
    quota = (counts / counts.sum() * LLM_TRAIN_SIZE).round().astype(int).clip(lower=FLOOR)
    quota[quota.idxmax()] += LLM_TRAIN_SIZE - quota.sum()

    sample = pd.concat([
        group.sample(n=min(quota[pair_type], len(group)), random_state=SEED)
        for pair_type, group in pairs.groupby("pair_type")
    ])
    sample = sample.sort_index()  # mantém a ordem do P2 (pares da mesma frase ficam juntos)
    sample.to_csv(OUT_FILE, index=False)

    print(pd.DataFrame({"total": counts, "sorteados": sample["pair_type"].value_counts()}).to_string())
    print(f"{len(sample)} pares salvos em {OUT_FILE}")


if __name__ == "__main__":
    main()
