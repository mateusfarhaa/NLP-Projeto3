"""App "explorador clínico": uma página HTML estática que explora o grafo de conhecimento.

Duas abas, no mesmo esquema do visualizador do P2 (Cytoscape.js via CDN, dados
embutidos como JSON, abre direto do arquivo, sem servidor):

- Por diagnóstico: escolhe uma doença e um dos grafos de treino (P1, P2,
  P3-LogReg, P3-BiomedBERT) e vê os exames (CONFIRMS/REVEALS/EXCLUDES), os
  tratamentos (TREATED_BY), os sintomas (SUPPORTS) e os sítios (LOCATED_IN)
  ligados a ela, com nº de casos, confiança média, uma frase de evidência e o
  selo PrimeKG; mais um grafo-estrela centrado na doença.
- Modo diagnóstico: um dos 200 casos de teste. Mostra os achados visíveis, o
  top-5 de cada método lado a lado e as arestas do grafo que levaram a cada
  sugestão; o botão "Revelar diagnóstico" mostra o gabarito MeSH e marca os
  acertos (exato / pela árvore).

Para a página ficar leve, só entram as doenças vistas em pelo menos
MIN_DISEASE_CASES casos de treino e as TOP_K arestas mais frequentes de cada
grupo (exames, tratamentos, sintomas, sítios) por doença.

Entradas: data/processed/graph/kg_<sistema>.csv e nodes.csv,
data/processed/diagnosis/{rankings,metrics}.csv, data/interim/diag_cases.csv,
diag_entities.csv e primekg_pairs.csv.
Uso: PYTHONPATH=src python -m kg_llm.build_app
Abre depois: assets/app/index.html direto no navegador.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from kg_llm.build_graph import GRAPH_DIR, GRAPH_SYSTEMS
from kg_llm.config import DATA_INTERIM, ROOT
from kg_llm.diagnosis import METHOD_NAMES, METHODS, OUT_DIR, case_findings, finding_links, load_cases

TEMPLATE = Path(__file__).with_name("app_template.html")
OUT = ROOT / "assets" / "app" / "index.html"
MIN_DISEASE_CASES = 3
TOP_K = 8
TOP_RANK = 5
PATHS_PER_DX = 4      # arestas achado -> doença desenhadas por sugestão
MAX_SENTENCE = 400

# P3 · LogReg = Regressão Logística do P2 treinada de novo com os rótulos do LLM
SYSTEM_NAMES = {"p1_rules": "P1 · regras", "p2_logreg": "P2 · LogReg", "logreg_llm": "P3 · LogReg",
                "biomedbert": "P3 · BiomedBERT", "cooccurrence": "Coocorrência"}
LLM_NAMES = {"llm_only": "LLM sozinho", "llm_graph": "LLM + grafo (reordena)", "llm_graph_hint": "LLM + grafo (dica)"}
# métodos com LLM que partem dos candidatos do melhor grafo: desenhamos as arestas desse grafo
LLM_WITH_GRAPH = ["llm_graph", "llm_graph_hint"]
# grupo -> (tipo da ponta "achado", relações, a doença é e1?)
GROUPS = {
    "exams": ("exam", ["CONFIRMS", "REVEALS", "EXCLUDES"], False),
    "treatments": ("treatment", ["TREATED_BY"], True),
    "symptoms": ("symptom", ["SUPPORTS"], False),
    "sites": ("anatomical_site", ["LOCATED_IN"], True),
}
# Mesmas cores do visualizador do P1/P2 (preenchimento, borda).
COLORS = {
    "symptom": ("#fee2e2", "#b91c1c"),
    "exam": ("#dbeafe", "#1d4ed8"),
    "diagnosis": ("#dcfce7", "#15803d"),
    "treatment": ("#fef9c3", "#a16207"),
    "anatomical_site": ("#f3e8ff", "#7e22ce"),
}


def disease_edges(system: str, diseases: set) -> pd.DataFrame:
    """Todas as arestas do grafo de um sistema vistas pelo lado da doença: (doença, grupo, vizinho, ...)."""
    kg = pd.read_csv(GRAPH_DIR / f"kg_{system}.csv")
    parts = []
    for group, (other_type, relations, disease_first) in GROUPS.items():
        if disease_first:
            part = kg[(kg["e1_type"] == "diagnosis") & (kg["e2_type"] == other_type)]
            part = part.rename(columns={"e1_label": "disease", "e2_label": "other"})
        else:
            part = kg[(kg["e1_type"] == other_type) & (kg["e2_type"] == "diagnosis")]
            part = part.rename(columns={"e1_label": "other", "e2_label": "disease"})
        part = part[part["relation"].isin(relations) & part["disease"].isin(diseases)]
        parts.append(part.assign(group=group))
    edges = pd.concat(parts)
    return edges.sort_values(["n_cases", "n_mentions", "mean_score"], ascending=False)


def short(sentence: str) -> str:
    sentence = str(sentence)
    return sentence if len(sentence) <= MAX_SENTENCE else sentence[:MAX_SENTENCE].rsplit(" ", 1)[0] + " …"


def explorer_payload() -> dict:
    """Dados da aba "Por diagnóstico"."""
    nodes = pd.read_csv(GRAPH_DIR / "nodes.csv")
    nodes = nodes[(nodes["type"] == "diagnosis") & (nodes["n_cases"] >= MIN_DISEASE_CASES)]
    primekg = pd.read_csv(DATA_INTERIM / "primekg_pairs.csv")
    pk_count = primekg.groupby(["diagnosis_label", "relation"]).size()

    full = {system: disease_edges(system, set(nodes["label"])) for system in GRAPH_SYSTEMS}
    # em quantos casos cada grafo tem a mesma aresta (para comparar os grafos linha a linha)
    n_cases_in = {system: dict(zip(zip(e["disease"], e["group"], e["other"], e["relation"]), e["n_cases"]))
                  for system, e in full.items()}

    sentences, sentence_idx = [], {}
    edges_by_system, counts = {}, {}
    for system, edges in full.items():
        # tamanho do grafo por doença (todas as arestas): por grupo e quantas o PrimeKG confirma
        size = edges.groupby(["disease", "group"]).size().unstack(fill_value=0).reindex(columns=list(GROUPS), fill_value=0)
        size["primekg"] = edges.assign(pk=edges["primekg"].eq(True)).groupby("disease")["pk"].sum()
        counts[system] = {d: [int(v) for v in row] for d, row in zip(size.index, size.fillna(0).to_numpy())}

        top = edges.groupby(["disease", "group"]).head(TOP_K)
        out = {}
        for row in top.itertuples():
            text = short(row.example_sentence)
            if text not in sentence_idx:
                sentence_idx[text] = len(sentences)
                sentences.append(text)
            pk = None if pd.isna(row.primekg) else int(bool(row.primekg))
            score = None if pd.isna(row.mean_score) else round(float(row.mean_score), 3)
            key = (row.disease, row.group, row.other, row.relation)
            out.setdefault(row.disease, []).append([
                list(GROUPS).index(row.group), row.other, row.relation, int(row.n_cases), int(row.n_mentions),
                score, pk, sentence_idx[text], row.example_case, [int(n_cases_in[s].get(key, 0)) for s in GRAPH_SYSTEMS]])
        edges_by_system[system] = out
        print(f"{system}: {len(edges)} arestas de doenças com >= {MIN_DISEASE_CASES} casos, {len(top)} no app")

    diseases = []
    for row in nodes.sort_values("n_cases", ascending=False).itertuples():
        diseases.append([row.label, int(row.n_cases), row.mesh_ui if isinstance(row.mesh_ui, str) else "",
                         int(pk_count.get((row.label, "TREATED_BY"), 0)), int(pk_count.get((row.label, "SUPPORTS"), 0))])
    return {"diseases": diseases, "sentences": sentences, "edges": edges_by_system, "counts": counts,
            "groups": list(GROUPS), "min_cases": MIN_DISEASE_CASES, "top_k": TOP_K}


# palavras genéricas dos nomes de doença que não devem ser mascaradas sozinhas
GENERIC = {"syndrome", "syndromes", "disease", "diseases", "disorder", "disorders", "neoplasm", "neoplasms",
           "infection", "infections", "acute", "chronic", "primary", "secondary", "malignant", "benign", "congenital",
           "abnormalities", "failure", "injury", "injuries", "lesion", "lesions", "tumor", "tumors", "cancer", "carcinoma"}


def mask_text(text: str, terms) -> str:
    """Marca as menções de diagnóstico como ⟦termo⟧ (a página mostra uma tarja até revelar).

    Além dos termos inteiros, mascara as palavras com o mesmo radical das palavras
    menos genéricas do nome ("Schnitzler Syndrome" esconde "Schnitzler's";
    "Urticaria" esconde "urticarial").
    """
    terms = {t for t in terms if isinstance(t, str) and len(t) >= 3}
    for term in list(terms):
        for word in re.findall(r"[A-Za-z]{6,}", term):
            if word.lower() not in GENERIC:
                terms.add(word[:max(5, len(word) - 2)])
    if not terms:
        return text
    terms = sorted(terms, key=len, reverse=True)
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\w*", flags=re.IGNORECASE)
    return pattern.sub(lambda m: f"⟦{m.group(0)}⟧", text)


def best_graph(metrics: pd.DataFrame) -> str:
    """O grafo que deu os candidatos do llm_graph (maior MRR pela árvore, como no diagnosis_llm)."""
    graphs = metrics[(metrics["subset"] == "all") & (metrics["match"] == "tree") &
                     metrics["method"].isin(["cooccurrence"] + GRAPH_SYSTEMS)]
    return graphs.sort_values("mrr", ascending=False)["method"].iloc[0]


def case_paths(top: pd.DataFrame, findings: dict, graph_of: dict) -> dict:
    """As arestas por trás de cada sugestão: {caso: {método: [[i, relação, posição, n_cases, peso], ...]}}.

    i = índice do achado na lista de achados do caso; posição = posição da doença no top-5.
    """
    found = pd.DataFrame([(c, i, t, l) for c, fs in findings.items() for i, (t, l) in enumerate(fs)],
                         columns=["case_id", "i", "f_type", "f_label"])
    out = {}
    for method, graph in graph_of.items():
        links = finding_links(pd.read_csv(GRAPH_DIR / f"kg_{graph}.csv"))
        mine = top[top["method"] == method][["case_id", "diagnosis", "rank"]].rename(columns={"diagnosis": "d_label"})
        paths = found.merge(links, on=["f_type", "f_label"]).merge(mine, on=["case_id", "d_label"])
        paths = paths.assign(strength=paths["weight"].abs()).sort_values("strength", ascending=False)
        paths = paths.groupby(["case_id", "d_label"]).head(PATHS_PER_DX)
        for row in paths.itertuples():
            out.setdefault(row.case_id, {}).setdefault(method, []).append(
                [int(row.i), row.relation, int(row.rank), int(row.n_cases), round(float(row.weight), 2)])
    return out


def diagnosis_payload() -> dict:
    """Dados da aba "Modo diagnóstico"."""
    cases = load_cases()
    findings = case_findings(cases)
    entities = pd.read_csv(DATA_INTERIM / "diag_entities.csv")
    results = (entities[(entities["type"] == "exam") & entities["result"].notna()]
               .groupby(["case_id", "label"])["result"].agg(lambda r: ", ".join(dict.fromkeys(r))[:80]))
    rankings = pd.read_csv(OUT_DIR / "rankings.csv")
    metrics = pd.read_csv(OUT_DIR / "metrics.csv")
    top = rankings[rankings["rank"] <= TOP_RANK]
    # a lista de métodos vem dos dados: os conhecidos na ordem do diagnosis.py, os novos no fim
    present = list(dict.fromkeys(top["method"]))
    methods = [m for m in METHODS if m in present] + [m for m in present if m not in METHODS]

    payload_cases = []
    for case in cases.itertuples():
        mine = entities[entities["case_id"] == case.case_id]
        # menções a mascarar: diagnósticos do NER, achados que são doença do gabarito e os nomes do gabarito
        terms = list(mine.loc[(mine["type"] == "diagnosis") | mine["mesh_ui"].isin(case.gold_uis), "text"])
        terms += case.gold_mesh.split(" | ")
        payload_cases.append({
            "id": case.case_id,
            "age": None if pd.isna(case.age) else int(case.age),
            "gender": case.gender if isinstance(case.gender, str) else "",
            "title": case.title,
            "gold": case.gold_mesh.split(" | "),
            "gold_in_train": int(case.gold_in_train),
            "findings": [[t, l, results.get((case.case_id, l), "") if t == "exam" else ""]
                         for t, l in findings[case.case_id]],
            "text": mask_text(str(case.case_text), terms),
        })

    graph_of = {m: m for m in ["cooccurrence"] + GRAPH_SYSTEMS if m in methods}
    for m in LLM_WITH_GRAPH:
        if m in methods:
            graph_of[m] = best_graph(metrics)
    ranks = {}
    for row in top.itertuples():
        score = None if pd.isna(row.score) else round(float(row.score), 3)
        # nos métodos com grafo a evidência já vem das arestas (paths); fica só a nota dos outros
        evidence = row.evidence if isinstance(row.evidence, str) and row.method not in graph_of else ""
        ranks.setdefault(row.case_id, {}).setdefault(row.method, []).append(
            [row.diagnosis, score, bool(row.hit_exact), bool(row.hit_tree), evidence])
    columns = ["method", "subset", "match", "n_cases", "n_ranked"] + [
        f"{m}{s}" for m in ("hit1", "hit5", "mrr") for s in ("", "_lo", "_hi")]
    print(f"{len(payload_cases)} casos de teste; métodos: {', '.join(methods)}; llm_graph usa o grafo {graph_of.get('llm_graph')}")
    return {
        "cases": payload_cases,
        "methods": methods,
        "method_names": {m: SYSTEM_NAMES.get(m) or LLM_NAMES.get(m) or METHOD_NAMES.get(m, m) for m in methods},
        "graph_of": graph_of,
        "rankings": ranks,
        "paths": case_paths(top, findings, graph_of),
        "metrics": metrics[columns].replace({np.nan: None}).values.tolist(),
        "metric_columns": columns,
    }


def main() -> None:
    def to_js(obj) -> str:
        # "</" escapado para um texto de caso nunca fechar a tag <script> por acidente
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    html = (
        TEMPLATE.read_text(encoding="utf-8")
        .replace("__EXPLORER__", to_js(explorer_payload()))
        .replace("__DIAGNOSIS__", to_js(diagnosis_payload()))
        .replace("__SYSTEMS__", to_js({s: SYSTEM_NAMES[s] for s in GRAPH_SYSTEMS}))
        .replace("__COLORS__", json.dumps(COLORS))
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"-> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
