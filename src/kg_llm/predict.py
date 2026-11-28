"""Predições dos seis sistemas de relação em todos os conjuntos de pares.

Para cada conjunto grava data/processed/predictions/<conjunto>.csv com pair_id,
uma coluna por sistema (config.SYSTEMS) e <sistema>_score = probabilidade do
rótulo escolhido para os modelos (p2_logreg, logreg_llm, biomedbert). A coluna
extra p2_logreg_5k é o controle (LogReg do P2 nos mesmos 5.000 pares).

- p1_rules: coluna p1_label dos pares (regra do P1)
- p2_logreg: modelo salvo do P2 (kg_ml.features.predict_allowed)
- llm_zero / llm_few: rótulos de data/interim/llm_labels/ quando existem
  (vazio nos pares que o LLM não rotulou; no train_all só os 5.000 do subconjunto)
- logreg_llm, p2_logreg_5k: train_logreg.py;  biomedbert: train_bert.py

Outro escopo (grafo) espera estes arquivos, então cada um é gravado uma vez só,
no fim, com todas as colunas: primeiro num nome temporário e depois renomeado.

Uso: PYTHONPATH=src python -m kg_llm.predict [--datasets maccrobat diag ...]
"""

from __future__ import annotations

import argparse
import os
import time

import joblib
import numpy as np
import pandas as pd

from kg_llm.config import DATA_INTERIM, DATA_PROCESSED, NONE_LABEL, P2_MODEL, P2_TEST_PAIRS, P2_TRAIN_PAIRS, ROOT
from kg_llm.train_bert import load_student
from kg_llm.train_bert import predict as bert_predict
from kg_ml.features import predict_allowed, prepare

OUT_DIR = DATA_PROCESSED / "predictions"
LLM_DIR = DATA_INTERIM / "llm_labels"

# conjunto -> (arquivo de pares, prefixo dos arquivos de rótulos do LLM)
DATASETS = {
    "maccrobat": (DATA_INTERIM / "maccrobat_pairs.csv", "maccrobat"),
    "multicare_test": (P2_TEST_PAIRS, "multicare_test"),
    "diag": (DATA_INTERIM / "diag_pairs.csv", None),
    "train_all": (P2_TRAIN_PAIRS, "train"),
}


def logreg_predict(model, pairs: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Rótulo do predict_allowed do P2 e a probabilidade desse rótulo."""
    labels, _ = predict_allowed(model, pairs)  # o score do P2 é 1 - P(NONE); aqui queremos P(rótulo)
    proba = model.predict_proba(prepare(pairs))
    classes = list(model.classes_)
    scores = proba[np.arange(len(labels)), [classes.index(l) for l in labels]]
    return labels, np.round(scores, 4)


def llm_column(prefix, mode: str, pair_ids: pd.Series) -> pd.Series:
    path = LLM_DIR / f"{prefix}_{mode}.csv"
    if prefix is None or not path.exists():
        return pd.Series(np.nan, index=pair_ids.index, dtype=object)
    labels = pd.read_csv(path, dtype=str).set_index("pair_id")["llm_label"]
    return pair_ids.map(labels)


def predict_dataset(name: str, models: dict) -> pd.DataFrame:
    path, prefix = DATASETS[name]
    pairs = pd.read_csv(path)
    out = pd.DataFrame({"pair_id": pairs["pair_id"].astype(str)})
    out["p1_rules"] = pairs["p1_label"].fillna(NONE_LABEL)
    out["p2_logreg"], out["p2_logreg_score"] = logreg_predict(models["p2_logreg"], pairs)
    out["llm_zero"] = llm_column(prefix, "zero", out["pair_id"])
    out["llm_few"] = llm_column(prefix, "few", out["pair_id"])
    out["logreg_llm"], out["logreg_llm_score"] = logreg_predict(models["logreg_llm"], pairs)
    start = time.time()
    labels, scores = bert_predict(models["bert"], models["tokenizer"], pairs)
    out["biomedbert"], out["biomedbert_score"] = labels, np.round(scores, 4)
    print(f"  BiomedBERT em {len(pairs)} pares: {time.time() - start:.0f} s")
    out["p2_logreg_5k"], _ = logreg_predict(models["p2_logreg_5k"], pairs)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    args = parser.parse_args()

    bert, tokenizer = load_student()
    models = {
        "p2_logreg": joblib.load(P2_MODEL),
        "logreg_llm": joblib.load(DATA_PROCESSED / "logreg_llm.joblib"),
        "p2_logreg_5k": joblib.load(ROOT / "models" / "p2_logreg_5k.joblib"),
        "bert": bert, "tokenizer": tokenizer,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        start = time.time()
        out = predict_dataset(name, models)
        tmp = OUT_DIR / f"{name}.csv.tmp"
        out.to_csv(tmp, index=False)
        os.replace(tmp, OUT_DIR / f"{name}.csv")
        llm_rows = out["llm_few"].notna().sum()
        print(f"{name}: {len(out)} pares ({llm_rows} com rótulo do LLM) em {time.time() - start:.0f} s "
              f"-> {OUT_DIR / f'{name}.csv'}")
        systems = ["p1_rules", "p2_logreg", "llm_few", "logreg_llm", "biomedbert"]
        relations = out[systems].notna() & (out[systems] != NONE_LABEL)
        print("  pares com relação: " + ", ".join(f"{c} {relations[c].sum()}" for c in systems))


if __name__ == "__main__":
    main()
