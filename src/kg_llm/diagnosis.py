"""Modo diagnóstico: esconde os diagnósticos de um caso novo e tenta adivinhá-los pelo grafo.

Para cada um dos 200 casos de teste (diag_cases.csv), os achados são os rótulos
distintos das entidades de sintoma, exame e sítio anatômico do caso. Ficam
escondidos os diagnósticos (é o que queremos adivinhar), os tratamentos (dão a
resposta: quem toma levotiroxina tem hipotireoidismo) e também os achados cujo
descritor MeSH é uma doença do gabarito (o NER marca p.ex. "Atrial
Fibrillation" como sintoma, e aí o caso entregaria a própria resposta).
Cuidado com os exames: o NER do P1 reclassifica como exame um termo do
gazetteer de tratamento seguido de valor e unidade. Com unidade de concentração
("creatinine 2.1 mg/dL", "CRP 32 mg/l", "%") é exame de laboratório e fica;
com unidade de dose ("methylprednisolone 500 mg", "dapsone 100 mg") é remédio
e sai junto com os tratamentos.

Cada doença ligada a algum achado no grafo de treino vira candidata. Regra de
pontuação (a mesma para todos os grafos, escolhida antes de ver os resultados):

    score(d) = soma sobre os achados f de  idf(f) * w(f, d)  /  sqrt(n(d))

- w(f, d): soma do n_cases das arestas entre f e d (em quantos casos de treino
  o extrator ligou os dois), com sinal negativo para EXCLUDES. Arestas usadas:
  SUPPORTS (sintoma -> doença), REVEALS/CONFIRMS/EXCLUDES (exame -> doença),
  LOCATED_IN (doença -> sítio); no grafo de coocorrência, CO_OCCURS.
- idf(f) = log(D / df(f)): D = nº de doenças do grafo ligadas a algum achado,
  df(f) = nº de doenças diferentes ligadas a f. Um achado ligado a quase todas
  as doenças ("Pain", "Blood") pesa quase zero.
- n(d): em quantos casos de treino a doença aparece (nodes.csv, o mesmo para
  todos os grafos). Como w(f, d) / n(d) estima P(f | d), o score é
  sqrt(n(d)) * soma idf(f) * P(f | d): o quão típicos os achados são da doença,
  vezes uma priori atenuada pela raiz. Sem dividir, as doenças mais frequentes
  ganham sempre (têm arestas com tudo); dividindo por n(d) inteiro, ganham as
  doenças vistas uma vez só (P = 1 com um caso). A raiz fica no meio, como a
  normalização do cosseno no TF-IDF.

Linhas de base: "popularity" (as doenças mais frequentes no treino, a mesma
lista para todo caso) e o grafo de coocorrência (sem extrator de relações).

Acerto: a doença prevista casa com uma do gabarito pelo descritor MeSH (exact)
ou pela árvore do MeSH, sendo ancestral ou descendente dela (tree). Na árvore
não vale casar pelas raízes de categoria (C04 Neoplasms, C01 Infections...):
"Neoplasms" acertaria qualquer câncer. Métricas: hit@1, hit@5 e MRR@5 (as
listas do LLM têm 5 nomes), com IC de 95% por bootstrap nos casos; no conjunto
todo e no subconjunto com alguma doença do gabarito presente no treino.

Saídas: data/processed/diagnosis/rankings.csv (top-10 por método e caso, com
as arestas que explicam cada candidato) e metrics.csv; figura
assets/images/diagnosis_hits.png. Depois rode kg_llm.diagnosis_llm, que
acrescenta os métodos com LLM aos mesmos arquivos.

Uso: PYTHONPATH=src python -m kg_llm.diagnosis
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kg_llm.build_graph import GRAPH_DIR, GRAPH_SYSTEMS, NAMES
from kg_llm.config import DATA_INTERIM, DATA_PROCESSED, IMAGES, SEED

from kg_extraction.config import GAZETTEER_FILES

OUT_DIR = DATA_PROCESSED / "diagnosis"
FINDING_TYPES = ["symptom", "exam", "anatomical_site"]
SIGN = {"SUPPORTS": 1, "REVEALS": 1, "CONFIRMS": 1, "LOCATED_IN": 1, "CO_OCCURS": 1, "EXCLUDES": -1}
TOP = 10
K = 5  # hit@5 e MRR@5
N_BOOT = 2000
METHODS = ["popularity", "cooccurrence"] + GRAPH_SYSTEMS + ["llm_only", "llm_graph", "llm_graph_hint"]
METHOD_NAMES = {"popularity": "Popularidade", **NAMES, "llm_only": "Só LLM", "llm_graph": "LLM reordena grafo",
                "llm_graph_hint": "LLM + dicas do grafo"}


def load_cases() -> pd.DataFrame:
    cases = pd.read_csv(DATA_INTERIM / "diag_cases.csv")
    cases["gold_uis"] = cases["gold_mesh_ui"].str.split(" | ", regex=False)
    return cases


def case_findings(cases: pd.DataFrame) -> dict:
    """case_id -> lista de (tipo, rótulo) dos achados visíveis."""
    entities = pd.read_csv(DATA_INTERIM / "diag_entities.csv")
    entities = entities[entities["type"].isin(FINDING_TYPES)]
    # "exame" que veio do gazetteer de tratamento com unidade de dose (mg, g, UI...) é remédio: sai
    exam_labels = set(pd.read_csv(GAZETTEER_FILES["exam"])["canonical"])
    unit = entities["result"].fillna("").str.split(" ", n=1).str[1].fillna("")
    dose = (entities["type"] == "exam") & ~entities["label"].isin(exam_labels) & ~unit.str.contains("/|%", regex=True)
    print(f"exames com unidade de dose (remédios, escondidos): {dose.sum()} menções")
    entities = entities[~dose]
    gold = dict(zip(cases["case_id"], cases["gold_uis"]))
    masked = [ui in gold[c] for c, ui in zip(entities["case_id"], entities["mesh_ui"])]
    print(f"achados iguais a uma doença do gabarito (escondidos): {sum(masked)} menções em "
          f"{entities.loc[masked, 'case_id'].nunique()} casos")
    entities = entities[~np.array(masked)].drop_duplicates(["case_id", "type", "label"])
    findings = {c: [] for c in cases["case_id"]}
    for row in entities.sort_values(["case_id", "type", "label"]).itertuples():
        findings[row.case_id].append((row.type, row.label))
    return findings


def mesh_trees() -> dict:
    tree = pd.read_csv(DATA_INTERIM / "mesh_tree.csv").fillna("")
    return {ui: [t for t in trees.split(" | ") if t] for ui, trees in zip(tree["descriptor_ui"], tree["tree_numbers"])}


def is_ancestor(a: list, b: list) -> bool:
    """a é ancestral de b em algum ramo; raízes de categoria (sem ponto, ex. C04) não contam."""
    return any(tb.startswith(ta + ".") for ta in a if "." in ta for tb in b)


def add_hits(rankings: pd.DataFrame, cases: pd.DataFrame, trees: dict) -> pd.DataFrame:
    gold = dict(zip(cases["case_id"], cases["gold_uis"]))
    exact, tree = [], []
    for case_id, ui in zip(rankings["case_id"], rankings["mesh_ui"]):
        if not isinstance(ui, str) or not ui:
            exact.append(False)
            tree.append(False)
            continue
        exact.append(ui in gold[case_id])
        tree.append(ui in gold[case_id] or any(is_ancestor(trees.get(ui, []), trees.get(g, [])) or
                                               is_ancestor(trees.get(g, []), trees.get(ui, [])) for g in gold[case_id]))
    return rankings.assign(hit_exact=exact, hit_tree=tree)


def finding_links(edges: pd.DataFrame) -> pd.DataFrame:
    """Arestas achado–doença do grafo, já com o sinal e o idf do achado."""
    parts = []
    for f_type in FINDING_TYPES:
        if f_type == "anatomical_site":
            part = edges[(edges["e1_type"] == "diagnosis") & (edges["e2_type"] == f_type)]
            part = part.rename(columns={"e2_label": "f_label", "e1_label": "d_label"})
        else:
            part = edges[(edges["e1_type"] == f_type) & (edges["e2_type"] == "diagnosis")]
            part = part.rename(columns={"e1_label": "f_label", "e2_label": "d_label"})
        parts.append(part.assign(f_type=f_type)[["f_type", "f_label", "relation", "d_label", "n_cases"]])
    links = pd.concat(parts)
    links = links[links["relation"].isin(SIGN)].copy()
    n_diagnoses = links["d_label"].nunique()
    df = links.groupby(["f_type", "f_label"])["d_label"].nunique()
    links["idf"] = np.log(n_diagnoses / df.loc[list(zip(links["f_type"], links["f_label"]))].to_numpy())
    links["weight"] = links["relation"].map(SIGN) * links["idf"] * links["n_cases"]
    return links


def rank_case(links: pd.DataFrame, findings: list, n_cases: pd.Series) -> pd.DataFrame:
    """Top-10 doenças de um caso, com a pontuação e as 3 arestas que mais contribuíram."""
    mine = links[pd.MultiIndex.from_frame(links[["f_type", "f_label"]]).isin(findings)]
    if mine.empty:
        return pd.DataFrame(columns=["diagnosis", "score", "evidence"])
    score = mine.groupby("d_label")["weight"].sum() / np.sqrt(n_cases.reindex(mine["d_label"].unique()))
    score = score[score > 0].sort_values(ascending=False).head(TOP)
    rows = []
    for d_label, value in score.items():
        best = mine[mine["d_label"] == d_label].sort_values("weight", key=abs, ascending=False).head(3)
        evidence = "; ".join(f"{r.f_label} –{r.relation}→ ({r.n_cases} casos)" for r in best.itertuples())
        rows.append({"diagnosis": d_label, "score": round(value, 4), "evidence": evidence})
    return pd.DataFrame(rows)


def graph_rankings(system: str, findings: dict, n_cases: pd.Series) -> pd.DataFrame:
    links = finding_links(pd.read_csv(GRAPH_DIR / f"kg_{system}.csv"))
    parts = []
    for case_id, case_findings_ in findings.items():
        ranked = rank_case(links, case_findings_, n_cases)
        parts.append(ranked.assign(method=system, case_id=case_id, rank=np.arange(1, len(ranked) + 1)))
    return pd.concat(parts)


def popularity_rankings(cases: pd.DataFrame, n_cases: pd.Series) -> pd.DataFrame:
    top = n_cases.sort_values(ascending=False).head(TOP)
    ranked = pd.DataFrame({"diagnosis": top.index, "score": top.to_numpy(), "rank": np.arange(1, TOP + 1),
                           "evidence": [f"aparece em {n} casos de treino" for n in top]})
    return pd.concat([ranked.assign(method="popularity", case_id=c) for c in cases["case_id"]])


def first_hit(rankings: pd.DataFrame, column: str, case_ids) -> np.ndarray:
    """Posição do primeiro acerto de cada caso (inf se não acertou no top-K)."""
    hits = rankings[rankings[column] & (rankings["rank"] <= K)].groupby("case_id")["rank"].min()
    return hits.reindex(case_ids).fillna(np.inf).to_numpy()


def evaluate(rankings: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    """hit@1, hit@5 e MRR@5 com IC de 95% por bootstrap (os mesmos sorteios para todos os métodos)."""
    rng = np.random.default_rng(SEED)
    subsets = {"all": cases, "gold_in_train": cases[cases["gold_in_train"] > 0]}
    rows = []
    for subset, part in subsets.items():
        boot = rng.integers(0, len(part), size=(N_BOOT, len(part)))
        for method in [m for m in METHODS if m in set(rankings["method"])]:
            mine = rankings[rankings["method"] == method]
            n_ranked = int(part["case_id"].isin(set(mine["case_id"])).sum())  # casos com algum candidato
            for match in ["exact", "tree"]:
                rank = first_hit(mine, f"hit_{match}", part["case_id"])
                row = {"method": method, "subset": subset, "match": match, "n_cases": len(part), "n_ranked": n_ranked}
                for name, values in [("hit1", rank == 1), ("hit5", rank <= K), ("mrr", 1 / rank)]:
                    means = values[boot].mean(axis=1)
                    row.update({name: values.mean(), f"{name}_lo": np.percentile(means, 2.5),
                                f"{name}_hi": np.percentile(means, 97.5)})
                rows.append(row)
    return pd.DataFrame(rows).round(4)


def plot_metrics(metrics: pd.DataFrame) -> None:
    part = metrics[metrics["subset"] == "all"]
    methods = [m for m in METHODS if m in set(part["method"])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (match, title) in zip(axes, [("exact", "acerto exato (mesmo descritor MeSH)"),
                                         ("tree", "acerto pela árvore MeSH (ancestral/descendente)")]):
        m = part[part["match"] == match].set_index("method").reindex(methods)
        x = np.arange(len(methods))
        for shift, name, label, color in [(-0.2, "hit1", "hit@1", "#257de0"), (0.2, "hit5", "hit@5", "#f47230")]:
            errors = 100 * np.array([m[name] - m[f"{name}_lo"], m[f"{name}_hi"] - m[name]])
            ax.bar(x + shift, 100 * m[name], width=0.38, color=color, label=f"{label} (IC 95%)", yerr=errors,
                   error_kw={"elinewidth": 1, "capsize": 2, "ecolor": "#444444"})
            for xi, value, high in zip(x, m[name], m[f"{name}_hi"]):
                ax.text(xi + shift, 100 * high + 0.5, f"{100 * value:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, [METHOD_NAMES[s] for s in methods], rotation=30, ha="right", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% dos 200 casos")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle("Modo diagnóstico: doença do gabarito entre as primeiras do ranking", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "diagnosis_hits.png", dpi=150)
    plt.close(fig)


def save(rankings: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    """Grava rankings.csv e metrics.csv (todos os métodos presentes) e refaz a figura."""
    columns = ["method", "case_id", "rank", "diagnosis", "mesh_ui", "score", "hit_exact", "hit_tree", "evidence"]
    rankings = rankings.assign(order=rankings["method"].map(METHODS.index))
    rankings = rankings.sort_values(["order", "case_id", "rank"])[columns]
    metrics = evaluate(rankings, cases)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rankings.to_csv(OUT_DIR / "rankings.csv", index=False)
    metrics.to_csv(OUT_DIR / "metrics.csv", index=False)
    plot_metrics(metrics)
    return metrics


def print_metrics(metrics: pd.DataFrame) -> None:
    for subset in ["all", "gold_in_train"]:
        part = metrics[metrics["subset"] == subset]
        print(f"\n{subset} ({part['n_cases'].iloc[0]} casos):")
        table = part.assign(
            hit1=[f"{v:.3f} [{lo:.2f}, {hi:.2f}]" for v, lo, hi in zip(part["hit1"], part["hit1_lo"], part["hit1_hi"])],
            hit5=[f"{v:.3f} [{lo:.2f}, {hi:.2f}]" for v, lo, hi in zip(part["hit5"], part["hit5_lo"], part["hit5_hi"])],
            mrr=[f"{v:.3f} [{lo:.2f}, {hi:.2f}]" for v, lo, hi in zip(part["mrr"], part["mrr_lo"], part["mrr_hi"])])
        print(table[["method", "match", "n_ranked", "hit1", "hit5", "mrr"]].to_string(index=False))


def main() -> None:
    cases = load_cases()
    findings = case_findings(cases)
    sizes = pd.Series({c: len(f) for c, f in findings.items()})
    print(f"{len(cases)} casos; achados por caso: média {sizes.mean():.1f}, mediana {sizes.median():.0f}, "
          f"{(sizes == 0).sum()} casos sem achado")

    nodes = pd.read_csv(GRAPH_DIR / "nodes.csv")
    nodes = nodes[nodes["type"] == "diagnosis"]
    n_cases = nodes.set_index("label")["n_cases"]
    mesh_ui = dict(zip(nodes["label"], nodes["mesh_ui"]))

    parts = [popularity_rankings(cases, n_cases)]
    for system in ["cooccurrence"] + GRAPH_SYSTEMS:
        if (GRAPH_DIR / f"kg_{system}.csv").exists():
            parts.append(graph_rankings(system, findings, n_cases))
    rankings = pd.concat(parts, ignore_index=True)
    rankings["mesh_ui"] = rankings["diagnosis"].map(mesh_ui)
    rankings = add_hits(rankings, cases, mesh_trees())
    metrics = save(rankings, cases)
    print_metrics(metrics)


if __name__ == "__main__":
    main()
