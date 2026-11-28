"""Modo diagnóstico com o LLM (Gemini): sozinho e combinado com o grafo.

Três métodos, com os mesmos achados estruturados do diagnosis.py (só os
rótulos de sintomas, exames e sítios; sem o texto do caso, sem diagnósticos e
sem tratamentos) mais idade e sexo:
- llm_only: o LLM devolve as 5 doenças mais prováveis como nomes de descritores
  MeSH. Os nomes viram descritores pelo nome ou pelos entry terms do MeSH
  (read_mesh); nome que não casa com nenhum descritor conta como erro.
- llm_graph (LLM + grafo, no estilo GraphRAG): o LLM recebe também os 10
  candidatos do melhor grafo (maior MRR pela árvore em metrics.csv) com as
  arestas que explicam cada um, e escolhe e ordena 5 deles. Fica limitado ao
  que o grafo propôs (o LLM só reordena).
- llm_graph_hint: os mesmos 10 candidatos, mas como dicas: o LLM pode usar
  alguns ou propor qualquer outra doença MeSH (mesmo JSON e mesmo mapeamento
  para o MeSH do llm_only). Mede se o grafo complementa o LLM.
Os casos vão anônimos (1, 2, ...), sem o id do artigo, para o modelo não
"lembrar" do artigo publicado. São 5 casos por chamada (40 chamadas por
método); as respostas ficam em llm_cache/diag_<método>.jsonl, então rodar de
novo não gasta cota.

Os resultados entram em data/processed/diagnosis/rankings.csv e metrics.csv,
junto com os métodos do grafo (rode antes o kg_llm.diagnosis).

Uso: PYTHONPATH=src python -m kg_llm.diagnosis_llm [--methods llm_only llm_graph llm_graph_hint] [--graph p2_logreg]
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from kg_llm import llm
from kg_llm.build_graph import GRAPH_SYSTEMS
from kg_llm.diagnosis import OUT_DIR, add_hits, case_findings, load_cases, mesh_trees, print_metrics, save
from kg_llm.diagnosis_data import read_mesh

BATCH = 5
TYPE_NAMES = {"symptom": "symptoms", "exam": "exams", "anatomical_site": "anatomical sites"}

INTRO = """You are helping with a diagnosis exercise on published clinical case reports.
For each patient you get only structured findings that a dictionary-based tagger extracted from the
report: symptoms, exams that were performed (not their results) and anatomical sites that were mentioned,
plus age and sex. The diagnoses and treatments were removed. The tagger is noisy: some findings may be
wrong or irrelevant.
"""

ONLY_TASK = """For each patient, give the 5 most likely diagnoses, most likely first. Write each one as a
MeSH descriptor name for a disease (the MeSH heading form, e.g. "Diabetes Mellitus, Type 2"), one disease
per name.

Answer only with a JSON list: [{"id": 1, "diagnoses": ["...", "...", "...", "...", "..."]}, ...]
"""

GRAPH_TASK = """For each patient you also get 10 candidate diagnoses proposed by a knowledge graph built from
4,000 other case reports, in the graph's order, each with the graph edges that support it
(finding -RELATION-> candidate, and in how many training cases the edge was seen). The graph edges were
also extracted automatically, so they are noisy too.

For each patient, choose the 5 most likely diagnoses among the candidates and order them, most likely
first. Use only names from that patient's candidate list, written exactly as given.

Answer only with a JSON list: [{"id": 1, "diagnoses": ["...", "...", "...", "...", "..."]}, ...]
"""

HINT_TASK = """For each patient you also get, as hints, 10 candidate diagnoses proposed by a knowledge graph
built from 4,000 other case reports, in the graph's order, each with the graph edges that support it
(finding -RELATION-> candidate, and in how many training cases the edge was seen). The graph edges were
also extracted automatically, so they are noisy too, and the right diagnosis may or may not be among
the candidates. You may pick some candidates or propose any other disease.

""" + ONLY_TASK


def describe_patient(number: int, case, findings: list) -> str:
    age = "unknown" if pd.isna(case.age) else f"{int(case.age)} years"
    sex = case.gender.lower() if isinstance(case.gender, str) else "unknown"
    lines = [f"Patient {number}: age {age}, sex {sex}"]
    for f_type, name in TYPE_NAMES.items():
        labels = [label for t, label in findings if t == f_type]
        lines.append(f"  {name}: {'; '.join(labels) if labels else '(none)'}")
    return "\n".join(lines)


def describe_candidates(candidates: pd.DataFrame) -> str:
    lines = ["  candidates:"]
    for row in candidates.itertuples():
        evidence = str(row.evidence).replace(" casos)", " cases)")
        lines.append(f"    {row.rank}. {row.diagnosis} (evidence: {evidence})")
    return "\n".join(lines)


def parse_answer(answer) -> dict:
    """Resposta do modelo -> {id: [nomes]}; aceita lista ou dict com uma lista dentro."""
    if isinstance(answer, dict):
        answer = next((v for v in answer.values() if isinstance(v, list)), [])
    result = {}
    for item in answer or []:
        if isinstance(item, dict) and "id" in item and isinstance(item.get("diagnoses"), list):
            result[str(item["id"])] = [str(name).strip() for name in item["diagnoses"]][:5]
    return result


def mesh_lookup() -> dict:
    """nome em minúsculas -> (UI, nome oficial); o nome oficial ganha dos entry terms."""
    mesh = read_mesh()
    lookup = {}
    for row in mesh.itertuples():
        for term in row.entry_terms:
            lookup.setdefault(term.lower(), (row.descriptor_ui, row.name))
    lookup.update({name.lower(): (ui, name) for ui, name in zip(mesh["descriptor_ui"], mesh["name"])})
    return lookup


def ask_batches(cases: pd.DataFrame, build_text, task: str, cache_name: str) -> dict:
    """Manda os casos em lotes de 5; devolve {case_id: [nomes]}."""
    answers = {}
    start = time.time()
    for b in range(0, len(cases), BATCH):
        batch = cases.iloc[b:b + BATCH]
        text = "\n\n".join(build_text(i + 1, case) for i, case in enumerate(batch.itertuples()))
        answer = parse_answer(llm.ask_json(INTRO + "\n" + task + "\n" + text, cache_name))
        for i, case in enumerate(batch.itertuples()):
            answers[case.case_id] = answer.get(str(i + 1), [])
        print(f"  lote {b // BATCH + 1}/{(len(cases) + BATCH - 1) // BATCH} ({time.time() - start:.0f} s)")
    return answers


def run_llm_only(cases: pd.DataFrame, findings: dict, hints: pd.DataFrame | None = None) -> pd.DataFrame:
    """llm_only; com hints (o top-10 de um grafo) vira llm_graph_hint, em que os candidatos são só dicas."""
    method = "llm_only" if hints is None else "llm_graph_hint"
    by_case = {} if hints is None else {c: group for c, group in hints.groupby("case_id")}

    def build_text(n, case):
        text = describe_patient(n, case, findings[case.case_id])
        if hints is not None:
            text += "\n" + describe_candidates(by_case.get(case.case_id, hints.head(0)))
        return text

    answers = ask_batches(cases, build_text, ONLY_TASK if hints is None else HINT_TASK, f"diag_{method}")
    lookup = mesh_lookup()
    rows, unmapped, total = [], 0, 0
    for case_id, names in answers.items():
        for rank, name in enumerate(names, start=1):
            ui, heading = lookup.get(name.lower(), ("", name))
            total += 1
            unmapped += ui == ""
            evidence = "" if heading == name else f"o LLM escreveu '{name}'"
            if ui == "":
                evidence = "nome sem descritor MeSH"
            graph_evidence = by_case[case_id].set_index("diagnosis")["evidence"] if case_id in by_case else {}
            if heading in graph_evidence:
                evidence = f"candidato do grafo: {graph_evidence[heading]}"
            rows.append({"method": method, "case_id": case_id, "rank": rank, "diagnosis": heading,
                         "mesh_ui": ui, "score": None, "evidence": evidence})
    print(f"{method}: {total} nomes, {unmapped} sem descritor MeSH; {sum(not v for v in answers.values())} casos sem resposta")
    return pd.DataFrame(rows)


def run_llm_graph(cases: pd.DataFrame, findings: dict, graph_rankings: pd.DataFrame) -> pd.DataFrame:
    by_case = {c: group for c, group in graph_rankings.groupby("case_id")}
    empty = graph_rankings.head(0)

    def build_text(n, case):
        return describe_patient(n, case, findings[case.case_id]) + "\n" + describe_candidates(by_case.get(case.case_id, empty))

    answers = ask_batches(cases, build_text, GRAPH_TASK, "diag_llm_graph")
    rows, invalid = [], 0
    for case_id, names in answers.items():
        candidates = by_case.get(case_id, empty)
        known = {d.lower(): row for d, row in zip(candidates["diagnosis"], candidates.itertuples())}
        chosen = []
        for name in names:
            row = known.get(name.lower())
            if row is None or row.diagnosis in chosen:
                invalid += 1
                continue
            chosen.append(row.diagnosis)
            rows.append({"method": "llm_graph", "case_id": case_id, "rank": len(chosen), "diagnosis": row.diagnosis,
                         "mesh_ui": row.mesh_ui, "score": None, "evidence": row.evidence})
    print(f"llm_graph: {len(rows)} escolhas válidas, {invalid} nomes fora da lista de candidatos (ignorados)")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    methods = ["llm_only", "llm_graph", "llm_graph_hint"]
    parser.add_argument("--methods", nargs="+", default=methods, choices=methods)
    parser.add_argument("--graph", default=None, help="grafo dos candidatos (padrão: o de maior MRR pela árvore)")
    args = parser.parse_args()

    cases = load_cases()
    findings = case_findings(cases)
    rankings = pd.read_csv(OUT_DIR / "rankings.csv")
    metrics = pd.read_csv(OUT_DIR / "metrics.csv")
    rankings = rankings[~rankings["method"].isin(args.methods)]

    parts = [rankings]
    if "llm_only" in args.methods:
        parts.append(run_llm_only(cases, findings))
    if "llm_graph" in args.methods or "llm_graph_hint" in args.methods:
        graph = args.graph
        if graph is None:
            graphs = metrics[(metrics["subset"] == "all") & (metrics["match"] == "tree") &
                             metrics["method"].isin(["cooccurrence"] + GRAPH_SYSTEMS)]
            graph = graphs.sort_values("mrr", ascending=False)["method"].iloc[0]
        print(f"candidatos do grafo {graph}")
        candidates = rankings[(rankings["method"] == graph) & (rankings["rank"] <= 10)]
        if "llm_graph" in args.methods:
            parts.append(run_llm_graph(cases, findings, candidates))
        if "llm_graph_hint" in args.methods:
            parts.append(run_llm_only(cases, findings, hints=candidates))

    new = pd.concat(parts[1:], ignore_index=True)
    new = add_hits(new, cases, mesh_trees())
    metrics = save(pd.concat([rankings, new], ignore_index=True), cases)
    print(f"chamadas ao Gemini: {llm.stats['calls']} (cache: {llm.stats['cached']}, JSON inválido: {llm.stats['invalid_json']})")
    print_metrics(metrics)


if __name__ == "__main__":
    main()
