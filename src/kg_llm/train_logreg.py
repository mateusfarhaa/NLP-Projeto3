"""Estudante 1: a mesma Regressão Logística do P2, treinada nos rótulos do LLM.

O modelo é exatamente o melhor do P2 (make_model("logreg", 2) em
kg_ml.train: TF-IDF de uni+bigramas do trecho entre as entidades, palavras de
contexto e tipo/ordem/distância, LogReg balanceada). Só muda o rótulo de treino:
em vez dos rótulos fracos do P2, os rótulos few-shot do LLM professor nos 5.000
pares de train_subset.csv. Assim a diferença P2 -> logreg_llm é o efeito dos
rótulos.

Controle p2_logreg_5k: o mesmo modelo, nos mesmos 5.000 pares, mas com os
rótulos fracos do P2. Separa o efeito dos rótulos do efeito do tamanho do
treino (o P2 treinou em ~22.700 pares). Como no P2, os pares em que as funções
de rotulagem se abstiveram (weak_label vazio) ficam fora do treino.

Também mede a concordância com o professor: treina uma cópia em 90% do
subconjunto (a mesma divisão do BiomedBERT) e compara com o LLM nos 10%
restantes. O modelo salvo usa os 5.000 pares.

Saídas: data/processed/logreg_llm.joblib, models/p2_logreg_5k.joblib,
linhas de data/processed/relation_teacher_agreement.csv
Uso: PYTHONPATH=src python -m kg_llm.train_logreg
"""

from __future__ import annotations

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import train_test_split

from kg_llm.config import DATA_INTERIM, DATA_PROCESSED, P2_TRAIN_LABELED, ROOT, SEED
from kg_ml.features import predict_allowed, prepare
from kg_ml.train import make_model, relation_scores

LLM_LABELS = DATA_INTERIM / "llm_labels" / "train_few.csv"
MODELS = ROOT / "models"
AGREEMENT_FILE = DATA_PROCESSED / "relation_teacher_agreement.csv"


def load_subset() -> pd.DataFrame:
    """Os 5.000 pares de treino com o rótulo do LLM (llm_label) e o rótulo fraco do P2 (weak_label)."""
    subset = pd.read_csv(DATA_INTERIM / "train_subset.csv")
    llm = pd.read_csv(LLM_LABELS)
    weak = pd.read_csv(P2_TRAIN_LABELED, usecols=["pair_id", "weak_label"])
    subset = subset.merge(llm, on="pair_id", how="left").merge(weak, on="pair_id", how="left")
    if subset["llm_label"].isna().any():
        raise SystemExit(f"{subset['llm_label'].isna().sum()} pares sem rótulo do LLM em {LLM_LABELS}")
    return subset


def teacher_split(subset: pd.DataFrame):
    """90% treino / 10% para medir a concordância com o professor (estratificado pelo rótulo do LLM)."""
    return train_test_split(subset, test_size=0.1, stratify=subset["llm_label"], random_state=SEED)


def agreement_row(model_name: str, n_train: int, teacher, pred) -> dict:
    """Concordância com o professor nos 10% separados (o LLM faz o papel de gabarito)."""
    scores = relation_scores(list(teacher), list(pred))
    return {
        "model": model_name, "n_train": n_train, "n_holdout": len(teacher),
        "accuracy": round(accuracy_score(teacher, pred), 3),
        "kappa": round(float(cohen_kappa_score(teacher, pred)), 3),
        "precision": scores["precision"], "recall": scores["recall"], "f1": scores["f1"],
    }


def save_agreement(row: dict) -> None:
    """Atualiza a linha deste modelo na tabela de concordância (a do outro estudante fica)."""
    table = pd.read_csv(AGREEMENT_FILE) if AGREEMENT_FILE.exists() else pd.DataFrame()
    if len(table):
        table = table[table["model"] != row["model"]]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_csv(AGREEMENT_FILE, index=False)


def main() -> None:
    subset = load_subset()
    print("rótulos do LLM nos 5.000 pares:")
    print(subset["llm_label"].value_counts().to_string())

    # concordância com o professor (modelo treinado só em 90%)
    train, holdout = teacher_split(subset)
    model = make_model("logreg", 2).fit(prepare(train), train["llm_label"])
    pred, _ = predict_allowed(model, holdout)
    row = agreement_row("logreg_llm", len(train), holdout["llm_label"], pred)
    save_agreement(row)
    print(f"\nconcordância com o professor (10% separados): {row}")

    # modelo final: os 5.000 pares
    logreg_llm = make_model("logreg", 2).fit(prepare(subset), subset["llm_label"])
    joblib.dump(logreg_llm, DATA_PROCESSED / "logreg_llm.joblib")
    print(f"logreg_llm treinado em {len(subset)} pares -> {DATA_PROCESSED / 'logreg_llm.joblib'}")

    # controle: mesmos pares, rótulos fracos do P2 (sem os pares em que o P2 se absteve)
    weak = subset[subset["weak_label"].notna()]
    control = make_model("logreg", 2).fit(prepare(weak), weak["weak_label"])
    MODELS.mkdir(exist_ok=True)
    joblib.dump(control, MODELS / "p2_logreg_5k.joblib")
    print(f"p2_logreg_5k treinado em {len(weak)} pares com rótulo fraco "
          f"({len(subset) - len(weak)} abstenções fora) -> {MODELS / 'p2_logreg_5k.joblib'}")

    both = subset[subset["weak_label"].notna()]
    same = (both["weak_label"] == both["llm_label"]).mean()
    print(f"\nrótulo fraco do P2 = rótulo do LLM em {same:.1%} dos {len(both)} pares com os dois")
    print(pd.crosstab(both["weak_label"], both["llm_label"]).to_string())


if __name__ == "__main__":
    main()
