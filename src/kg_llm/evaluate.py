"""Avaliação das relações: os seis sistemas (+ o controle p2_logreg_5k).

Métrica de relação do P2 (kg_ml.train.relation_scores): acerto = mesmo rótulo
que o gabarito, NONE não conta como relação. Avaliamos em:

(a) MACCROBAT (gabarito humano): geral, sem symptom-diagnosis (gabarito
    parcial, CAUSE é raro) e por tipo de par, com intervalo de confiança de
    95% do F1 por bootstrap de documentos (1.000 sorteios);
(b) os 210 pares revisados do P2 ("silver"): geral e por tipo. A pré-anotação
    foi feita por um LLM e revisada pela equipe, então esse gabarito favorece
    os sistemas que imitam um LLM; serve só como conferência;
(c) kappa de Cohen entre os sistemas (multicare_test e MACCROBAT);
(d) negação no MACCROBAT: fração dos pares com entidade negada que cada
    sistema marca como relação;
(e) matrizes de confusão do llm_few e do biomedbert no silver (CONFIRMS /
    EXCLUDES / REVEALS só existem lá).

Linha extra nas métricas (a) e (b): p2_and_llm, uma combinação feita depois de
ver os resultados (post-hoc) de dois sistemas que já existem. Só vira relação
quando o p2_logreg e o llm_few marcam relação; o rótulo é o do llm_few. A ideia
é juntar o viés de distância do P2 com a leitura da frase (negação) do LLM.
Não entra nas tabelas de kappa e negação nem nos arquivos de predição.

Entradas: data/processed/predictions/{maccrobat,multicare_test}.csv
Saídas: data/processed/relation_*.csv e assets/images/relation_*.png
Uso: PYTHONPATH=src python -m kg_llm.evaluate
"""

from __future__ import annotations

import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from kg_llm.config import DATA_INTERIM, DATA_PROCESSED, IMAGES, LABELS, NONE_LABEL, P2_SILVER, SEED, SYSTEMS
from kg_ml.train import relation_scores

PRED_DIR = DATA_PROCESSED / "predictions"
ALL_SYSTEMS = SYSTEMS[:2] + ["p2_logreg_5k"] + SYSTEMS[2:]  # na ordem da cadeia, com o controle
COMBO = "p2_and_llm"
EVAL_SYSTEMS = ALL_SYSTEMS + [COMBO]  # sistemas das tabelas de métricas e das figuras
NAMES = {
    "p1_rules": "P1\nregras", "p2_logreg": "P2\nLogReg", "p2_logreg_5k": "P2 LogReg 5k\n(controle)",
    "llm_zero": "LLM\nzero-shot", "llm_few": "LLM\nfew-shot",
    "logreg_llm": "LogReg\nrótulos LLM", "biomedbert": "BiomedBERT\nrótulos LLM",
    COMBO: "P2 e LLM\n(post-hoc)",
}
# cor pela origem dos rótulos: regras (P1/P2), LLM professor, estudantes; controle em cinza
COLORS = {"p1_rules": "#257de0", "p2_logreg": "#257de0", "p2_logreg_5k": "#9e9e9e",
          "llm_zero": "#f47230", "llm_few": "#f47230", "logreg_llm": "#00b894", "biomedbert": "#00b894",
          COMBO: "#6a4ce2"}
N_BOOT = 1000
SILVER_NOTE = "silver: pré-anotação de LLM revisada pela equipe (favorece sistemas tipo LLM)"
COMBO_NOTE = "combinação post-hoc de dois sistemas existentes (llm_few quando p2_logreg e llm_few marcam relação)"


# ---------- dados ----------

def load_maccrobat() -> pd.DataFrame:
    pairs = pd.read_csv(DATA_INTERIM / "maccrobat_pairs.csv", dtype={"case_id": str})
    pred = pd.read_csv(PRED_DIR / "maccrobat.csv", dtype={"pair_id": str})
    df = pairs[["pair_id", "case_id", "pair_type", "gold_label", "e1_negated", "e2_negated"]].merge(pred, on="pair_id")
    return df.rename(columns={"gold_label": "gold"})


def load_silver() -> pd.DataFrame:
    sheet = pd.read_csv(P2_SILVER, dtype=str).fillna("")
    sheet["gold"] = np.where(sheet["gold_label"] != "", sheet["gold_label"], sheet["suggested_label"])  # como no P2
    pred = pd.read_csv(PRED_DIR / "multicare_test.csv", dtype={"pair_id": str})
    return sheet[["pair_id", "case_id", "pair_type", "gold"]].merge(pred, on="pair_id")


def add_combo(df: pd.DataFrame) -> pd.DataFrame:
    """p2_and_llm: rótulo do llm_few quando o P2 e o LLM marcam relação; senão NONE."""
    both = (df["p2_logreg"] != NONE_LABEL) & df["llm_few"].notna() & (df["llm_few"] != NONE_LABEL)
    df[COMBO] = np.where(both, df["llm_few"], NONE_LABEL)
    return df


# ---------- métricas ----------

def bootstrap_f1(df: pd.DataFrame, system: str) -> tuple[float, float]:
    """IC de 95% do F1 sorteando documentos inteiros com reposição.

    tp/fp/fn por par com a mesma definição de relation_scores, somados por documento.
    """
    gold, pred = df["gold"].to_numpy(), df[system].to_numpy()
    tp = (gold == pred) & (pred != NONE_LABEL)
    fp = (pred != NONE_LABEL) & (pred != gold)
    fn = (gold != NONE_LABEL) & (pred != gold)
    per_doc = pd.DataFrame({"tp": tp, "fp": fp, "fn": fn, "doc": df["case_id"].to_numpy()}).groupby("doc").sum()
    counts = per_doc.to_numpy()
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, len(counts), size=(N_BOOT, len(counts)))
    tp_s, fp_s, fn_s = counts[sample].sum(axis=1).T
    f1 = np.divide(2 * tp_s, 2 * tp_s + fp_s + fn_s, out=np.zeros(N_BOOT), where=(2 * tp_s + fp_s + fn_s) > 0)
    return round(float(np.percentile(f1, 2.5)), 3), round(float(np.percentile(f1, 97.5)), 3)


def score_rows(df: pd.DataFrame, dataset: str, note: str = "") -> list[dict]:
    rows = []
    for system in EVAL_SYSTEMS:
        if df[system].isna().any():
            print(f"  aviso: {system} sem predição em {df[system].isna().sum()} pares de {dataset}; pulado")
            continue
        s = relation_scores(list(df["gold"]), list(df[system]))
        low, high = bootstrap_f1(df, system)
        rows.append({"dataset": dataset, "system": system, "precision": s["precision"], "recall": s["recall"],
                     "f1": s["f1"], "f1_low": low, "f1_high": high, "n": len(df),
                     "n_gold": int((df["gold"] != NONE_LABEL).sum()), "n_pred": s["predicted_relations"],
                     "detect_f1": s["detect_f1"],
                     "note": "; ".join(n for n in [note, COMBO_NOTE if system == COMBO else ""] if n)})
    return rows


def by_type_rows(df: pd.DataFrame, dataset: str, notes: dict) -> list[dict]:
    rows = []
    for pair_type, group in df.groupby("pair_type"):
        for row in score_rows(group, dataset, notes.get(pair_type, "")):
            rows.append({"pair_type": pair_type, **row})
    return rows


def agreement_rows(df: pd.DataFrame, dataset: str) -> list[dict]:
    rows = []
    for a, b in itertools.combinations(ALL_SYSTEMS, 2):
        ok = df[a].notna() & df[b].notna()
        rows.append({"dataset": dataset, "system_a": a, "system_b": b, "n": int(ok.sum()),
                     "agreement": round(float((df.loc[ok, a] == df.loc[ok, b]).mean()), 3),
                     "kappa": round(float(cohen_kappa_score(df.loc[ok, a], df.loc[ok, b])), 3)})
    return rows


def negation_rows(df: pd.DataFrame) -> list[dict]:
    """Pares com alguma entidade negada (POLARITY NEG) que viram relação."""
    negated = df["e1_negated"].astype(bool) | df["e2_negated"].astype(bool)
    rows = []
    for system in ["gold"] + ALL_SYSTEMS:
        positive = df[system].notna() & (df[system] != NONE_LABEL)
        correct = positive & (df[system] == df["gold"])
        rows.append({"system": system, "n_negated": int(negated.sum()),
                     "positive_negated": int((positive & negated).sum()),
                     "share_negated": round(float(positive[negated].mean()), 3),
                     "share_not_negated": round(float(positive[~negated].mean()), 3),
                     "precision_negated": round(float(correct[negated].sum() / max((positive & negated).sum(), 1)), 3)})
    return rows


def save_confusion(df: pd.DataFrame, system: str) -> None:
    labels = [l for l in LABELS if l in set(df["gold"]) | set(df[system])]
    cm = confusion_matrix(df["gold"], df[system], labels=labels)
    table = pd.DataFrame(cm, index=[f"gold_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
    table.to_csv(DATA_PROCESSED / f"relation_confusion_{system}.csv")
    print(f"\nconfusão {system} no silver:\n{table.to_string()}")


# ---------- figuras ----------

def plot_f1(metrics: pd.DataFrame) -> None:
    panels = [("maccrobat", "MACCROBAT (gabarito humano, 1.993 pares)"),
              ("p2_silver", "Silver do P2 (210 pares, viesado para LLM)")]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.5), sharey=True)
    for ax, (dataset, title) in zip(axes, panels):
        m = metrics[metrics["dataset"] == dataset].set_index("system").reindex(EVAL_SYSTEMS).dropna(subset=["f1"])
        x = np.arange(len(m))
        err = [m["f1"] - m["f1_low"], m["f1_high"] - m["f1"]]
        bars = ax.bar(x, m["f1"], width=0.6, color=[COLORS[s] for s in m.index],
                      yerr=err, capsize=4, error_kw={"elinewidth": 1, "ecolor": "#444444"})
        if "p2_logreg_5k" in m.index:
            bars[list(m.index).index("p2_logreg_5k")].set_hatch("//")
        for xi, (f1, high) in enumerate(zip(m["f1"], m["f1_high"])):
            ax.text(xi, high + 0.02, f"{f1:.2f}", ha="center", fontsize=9)
        ax.set_xticks(x, [NAMES[s] for s in m.index], fontsize=8.5)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("F1 de relação (IC 95%, bootstrap por documento)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ["#257de0", "#f47230", "#00b894", "#9e9e9e", "#6a4ce2"]]
    fig.legend(handles, ["rótulos de regra (P1/P2)", "LLM professor", "estudantes (rótulos do LLM)",
                         "controle (P2, 5k pares)", "P2 e LLM juntos (post-hoc)"],
               loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(IMAGES / "relation_f1_ci.png", dpi=150)
    plt.close(fig)


def plot_by_type(by_type: pd.DataFrame) -> None:
    panels = [("maccrobat", "MACCROBAT"), ("p2_silver", "Silver do P2 (30 pares por tipo)")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True, gridspec_kw={"width_ratios": [4, 7]})
    for ax, (dataset, title) in zip(axes, panels):
        d = by_type[by_type["dataset"] == dataset]
        table = d.pivot(index="system", columns="pair_type", values="f1").reindex(EVAL_SYSTEMS)
        image = ax.imshow(table.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i, j in itertools.product(range(table.shape[0]), range(table.shape[1])):
            value = table.iat[i, j]
            if not np.isnan(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if value > 0.6 else "black")
        columns = [c.replace("-", "-\n").replace("_", "\n")
                   + ("\n(parcial)" if dataset == "maccrobat" and c == "symptom-diagnosis" else "")
                   for c in table.columns]
        ax.set_xticks(range(table.shape[1]), columns, fontsize=8)
        ax.set_title(title, fontsize=11)
    axes[0].set_yticks(range(len(EVAL_SYSTEMS)), [NAMES[s].replace("\n", " ") for s in EVAL_SYSTEMS], fontsize=9)
    fig.colorbar(image, ax=axes, fraction=0.025, label="F1 de relação")
    fig.savefig(IMAGES / "relation_f1_by_type.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    maccrobat = add_combo(load_maccrobat())
    silver = add_combo(load_silver())
    multicare = pd.read_csv(PRED_DIR / "multicare_test.csv", dtype={"pair_id": str})
    print(f"MACCROBAT: {len(maccrobat)} pares de {maccrobat['case_id'].nunique()} documentos; silver: {len(silver)} pares")

    partial = {"symptom-diagnosis": "gabarito parcial (CAUSE é raro no MACCROBAT)"}
    metrics = pd.DataFrame(
        score_rows(maccrobat, "maccrobat", "gabarito humano")
        + score_rows(maccrobat[maccrobat["pair_type"] != "symptom-diagnosis"], "maccrobat_3types",
                     "gabarito humano, sem symptom-diagnosis")
        + score_rows(silver, "p2_silver", SILVER_NOTE))
    by_type = pd.DataFrame(by_type_rows(maccrobat, "maccrobat", partial) + by_type_rows(silver, "p2_silver", {}))
    agreement = pd.DataFrame(agreement_rows(multicare, "multicare_test") + agreement_rows(maccrobat, "maccrobat"))
    negation = pd.DataFrame(negation_rows(maccrobat))

    metrics.to_csv(DATA_PROCESSED / "relation_metrics.csv", index=False)
    by_type.to_csv(DATA_PROCESSED / "relation_metrics_by_type.csv", index=False)
    agreement.to_csv(DATA_PROCESSED / "relation_agreement.csv", index=False)
    negation.to_csv(DATA_PROCESSED / "relation_negation.csv", index=False)
    for system in ["llm_few", "biomedbert"]:
        save_confusion(silver, system)

    cols = ["dataset", "system", "precision", "recall", "f1", "f1_low", "f1_high", "n_pred"]
    print("\n" + metrics[cols].to_string(index=False))
    print("\npor tipo de par (F1):")
    print(by_type.pivot_table(index="system", columns=["dataset", "pair_type"], values="f1").reindex(EVAL_SYSTEMS).to_string())
    kappa = agreement[agreement["dataset"] == "multicare_test"].pivot(index="system_a", columns="system_b", values="kappa")
    print(f"\nkappa no multicare_test:\n{kappa.to_string()}")
    print(f"\nnegação no MACCROBAT:\n{negation.to_string(index=False)}")
    teacher = DATA_PROCESSED / "relation_teacher_agreement.csv"
    if teacher.exists():
        print(f"\nconcordância com o professor (10% separados):\n{pd.read_csv(teacher).to_string(index=False)}")

    IMAGES.mkdir(parents=True, exist_ok=True)
    plot_f1(metrics)
    plot_by_type(by_type)
    print(f"\ntabelas em {DATA_PROCESSED}/relation_*.csv, figuras em {IMAGES}/relation_*.png")


if __name__ == "__main__":
    main()
