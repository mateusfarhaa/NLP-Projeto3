"""Monta o grafo de conhecimento agregado dos 4.000 casos de treino, um por sistema.

Para cada extrator de relações com predição em todos os 39.596 pares
(p1_rules, p2_logreg, logreg_llm, biomedbert) ficam os pares com predição
diferente de NONE, agregados por (e1_type, e1_label, relation, e2_type, e2_label):
- n_cases: em quantos casos de treino a aresta aparece; n_mentions: em quantos pares;
- mean_score: média do <sistema>_score (probabilidade do rótulo escolhido), quando existe;
- uma sentença de exemplo (a do par de maior score) e o case_id dela;
- primekg: True/False para as arestas TREATED_BY e SUPPORTS (a aresta existe
  em primekg_pairs.csv?), vazio nas outras relações.
llm_zero e llm_few ficam de fora: só rotularam 5.000 pares, o grafo seria menor
por falta de cobertura e não por escolha do extrator.

Linha de base "cooccurrence": todo par candidato vira uma aresta CO_OCCURS, sem
extrator nenhum. Ela dá a taxa base de concordância com o PrimeKG. Se as arestas
que um extrator escolhe estão no PrimeKG mais vezes que pares quaisquer da
mesma frase, o extrator está escolhendo relações mais "verdadeiras". É uma
aproximação de precisão que não precisa de anotação humana. Só contamos as
arestas que o PrimeKG consegue julgar (as duas pontas aparecem no
primekg_pairs.csv para aquela relação), porque uma doença que não está no
PrimeKG nunca seria confirmada.

Saídas em data/processed/graph/: kg_<sistema>.csv, nodes.csv (em quantos casos
de treino cada entidade aparece, igual para todos os sistemas) e
graph_summary.csv; figura assets/images/graph_primekg.png.

Uso: PYTHONPATH=src python -m kg_llm.build_graph [--predictions outro.csv]
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kg_llm.config import DATA_INTERIM, DATA_PROCESSED, IMAGES, NONE_LABEL, P2_TRAIN_PAIRS

from kg_extraction.config import GAZETTEER_FILES

GRAPH_DIR = DATA_PROCESSED / "graph"
PREDICTIONS = DATA_PROCESSED / "predictions" / "train_all.csv"
GRAPH_SYSTEMS = ["p1_rules", "p2_logreg", "logreg_llm", "biomedbert"]
KEYS = ["e1_type", "e1_label", "relation", "e2_type", "e2_label"]
# tipo do par -> relação do PrimeKG que julga aquele par
PRIMEKG_PAIR = {("diagnosis", "treatment"): "TREATED_BY", ("symptom", "diagnosis"): "SUPPORTS"}
NAMES = {"cooccurrence": "Coocorrência", "p1_rules": "Regras P1", "p2_logreg": "LR P2",
         "logreg_llm": "LR + LLM", "biomedbert": "BiomedBERT"}


def aggregate(pairs: pd.DataFrame, relation, score) -> pd.DataFrame:
    """Agrega os pares em arestas; a sentença de exemplo é a do par de maior score."""
    df = pairs.assign(relation=relation, score=score).sort_values("score", ascending=False, kind="stable")
    edges = df.groupby(KEYS, sort=False).agg(
        n_cases=("case_id", "nunique"), n_mentions=("pair_id", "size"), mean_score=("score", "mean"),
        example_sentence=("sentence", "first"), example_case=("case_id", "first"),
    ).reset_index()
    return edges.sort_values(["n_cases", "n_mentions"], ascending=False, kind="stable").reset_index(drop=True)


def diagnosis_and_other(row) -> tuple[str, str, str] | None:
    """(relação do PrimeKG, doença, outra ponta) para os pares que o PrimeKG julga."""
    relation = PRIMEKG_PAIR.get((row.e1_type, row.e2_type))
    if relation == "TREATED_BY":
        return relation, row.e1_label, row.e2_label
    if relation == "SUPPORTS":
        return relation, row.e2_label, row.e1_label
    return None


def add_primekg(edges: pd.DataFrame, primekg: pd.DataFrame) -> pd.DataFrame:
    known = set(zip(primekg["relation"], primekg["diagnosis_label"], primekg["other_label"]))
    diseases = set(zip(primekg["relation"], primekg["diagnosis_label"]))
    others = set(zip(primekg["relation"], primekg["other_label"]))
    flags, judged = [], []
    for row in edges.itertuples():
        key = diagnosis_and_other(row)
        if key is None:
            flags.append(None)
            judged.append(False)
            continue
        relation, disease, other = key
        flags.append(key in known)
        judged.append((relation, disease) in diseases and (relation, other) in others)
    return edges.assign(primekg=pd.array(flags, dtype="boolean"), primekg_judged=judged)


def wilson(k: int, n: int) -> tuple[float, float]:
    """Intervalo de 95% de Wilson para uma proporção k/n."""
    p, z = k / n, 1.96
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - half, center + half


def summarize(system: str, edges: pd.DataFrame) -> list[dict]:
    """Arestas por (tipo do par, relação) e concordância com o PrimeKG."""
    rows = []
    edges = edges.assign(pair_type=edges["e1_type"] + "-" + edges["e2_type"])
    for (pair_type, relation), group in edges.groupby(["pair_type", "relation"]):
        row = {"system": system, "pair_type": pair_type, "relation": relation,
               "n_edges": len(group), "n_edges_min2": int((group["n_cases"] >= 2).sum())}
        judged = group[group["primekg_judged"]]
        if len(judged):
            judged2 = judged[judged["n_cases"] >= 2]
            low, high = wilson(int(judged["primekg"].sum()), len(judged))
            row.update({"pk_judged": len(judged), "pk_share": judged["primekg"].mean(), "pk_lo": low, "pk_hi": high,
                        "pk_judged_min2": len(judged2),
                        "pk_share_min2": judged2["primekg"].mean() if len(judged2) else np.nan})
        rows.append(row)
    return rows


def plot_primekg(summary: pd.DataFrame) -> None:
    """Concordância com o PrimeKG por sistema, com a coocorrência como taxa base."""
    systems = [s for s in NAMES if s in set(summary["system"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (pair_type, title) in zip(axes, [("diagnosis-treatment", "TREATED_BY (doença → tratamento)"),
                                             ("symptom-diagnosis", "SUPPORTS (sintoma → doença)")]):
        part = summary[(summary["pair_type"] == pair_type) & summary["pk_judged"].notna()].set_index("system")
        part = part.reindex(systems)
        x = np.arange(len(systems))
        errors = 100 * np.array([part["pk_share"] - part["pk_lo"], part["pk_hi"] - part["pk_share"]])
        ax.bar(x - 0.2, 100 * part["pk_share"], width=0.38, color="#257de0", label="todas as arestas (IC 95%)",
               yerr=errors, error_kw={"elinewidth": 1, "capsize": 2, "ecolor": "#444444"})
        ax.bar(x + 0.2, 100 * part["pk_share_min2"], width=0.38, color="#f47230", label="arestas em ≥ 2 casos")
        base = 100 * part.loc["cooccurrence", "pk_share"]
        ax.axhline(base, color="#666666", linestyle="--", linewidth=1, label="taxa base (coocorrência, todas)")
        for xi, value, high in zip(x, part["pk_share"], part["pk_hi"]):
            ax.text(xi - 0.2, 100 * high, f"{100 * value:.1f}", ha="center", va="bottom", fontsize=7)
        for xi, value in zip(x, part["pk_share_min2"]):
            ax.text(xi + 0.2, 100 * value, f"{100 * value:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, [NAMES[s] for s in systems], fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% das arestas julgáveis confirmadas no PrimeKG")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Concordância das arestas do grafo de treino com o PrimeKG", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "graph_primekg.png", dpi=150)
    plt.close(fig)


def entity_nodes(pairs: pd.DataFrame) -> pd.DataFrame:
    """Em quantos casos de treino cada entidade aparece (em algum par candidato)."""
    ends = [pairs[["case_id", f"{e}_type", f"{e}_label"]].set_axis(["case_id", "type", "label"], axis=1)
            for e in ("e1", "e2")]
    nodes = pd.concat(ends).groupby(["type", "label"])["case_id"].nunique().rename("n_cases").reset_index()
    mesh_ui = {}
    for etype, path in GAZETTEER_FILES.items():
        gazetteer = pd.read_csv(path)
        mesh_ui.update({(etype, label): ui for label, ui in zip(gazetteer["canonical"], gazetteer["mesh_ui"])})
    nodes["mesh_ui"] = [mesh_ui.get((t, l), "") for t, l in zip(nodes["type"], nodes["label"])]
    return nodes.sort_values("n_cases", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default=str(PREDICTIONS))
    args = parser.parse_args()

    pairs = pd.read_csv(P2_TRAIN_PAIRS, usecols=["pair_id", "case_id", "sentence", "e1_type", "e1_label",
                                                 "e2_type", "e2_label"])
    predictions = pd.read_csv(args.predictions)
    pairs = pairs.merge(predictions, on="pair_id", how="left")
    primekg = pd.read_csv(DATA_INTERIM / "primekg_pairs.csv")
    print(f"{len(pairs)} pares de treino, {pairs['case_id'].nunique()} casos com pares; predições de {args.predictions}")

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    entity_nodes(pairs).to_csv(GRAPH_DIR / "nodes.csv", index=False)

    rows = []
    for system in ["cooccurrence"] + GRAPH_SYSTEMS:
        if system == "cooccurrence":
            edges = aggregate(pairs, "CO_OCCURS", np.nan)
        elif system not in pairs.columns or pairs[system].isna().mean() > 0.01:
            print(f"{system}: sem predição em todos os pares, fica de fora")
            continue
        else:
            related = pairs[pairs[system].notna() & (pairs[system] != NONE_LABEL)]
            score = related[f"{system}_score"] if f"{system}_score" in related.columns else np.nan
            edges = aggregate(related, related[system], score)
        edges = add_primekg(edges, primekg)
        edges.drop(columns="primekg_judged").to_csv(GRAPH_DIR / f"kg_{system}.csv", index=False)
        rows.extend(summarize(system, edges))
        print(f"{system}: {len(edges)} arestas ({int((edges['n_cases'] >= 2).sum())} em ≥ 2 casos)")

    summary = pd.DataFrame(rows)
    base = summary[summary["system"] == "cooccurrence"].set_index("pair_type")["pk_share"]
    summary["pk_lift"] = summary["pk_share"] / summary["pair_type"].map(base)
    summary.to_csv(GRAPH_DIR / "graph_summary.csv", index=False)
    plot_primekg(summary)

    print("\nArestas por relação:")
    print(summary.pivot_table(index="relation", columns="system", values="n_edges", aggfunc="sum")
          .reindex(columns=list(NAMES)).dropna(axis=1, how="all").fillna(0).astype(int).to_string())
    print("\nConcordância com o PrimeKG (arestas julgáveis; lift = em relação à coocorrência):")
    cols = ["system", "pair_type", "relation", "n_edges", "pk_judged", "pk_share", "pk_lo", "pk_hi", "pk_judged_min2", "pk_share_min2", "pk_lift"]
    print(summary[summary["pk_judged"].notna()][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
