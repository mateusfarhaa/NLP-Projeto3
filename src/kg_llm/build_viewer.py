"""Visualizador comparador: o grafo de cada um dos 56 casos do P1 em cada sistema de relação.

Adaptação do comparador do P2 (P1 × P2) para os cinco sistemas do P3:
p1_rules (regras do P1), p2_logreg (LogReg do P2, rótulos fracos), llm_few (o
LLM professor, few-shot) e os dois estudantes treinados com os rótulos do LLM
(logreg_llm e biomedbert). Os nós são as entidades do caso (tipo + rótulo
canônico), iguais em todos os sistemas, porque todos rotulam os mesmos 636
pares candidatos; uma aresta é um par de entidades com relação diferente de
NONE. Quando o mesmo par aparece em várias frases, vale a menção de maior
probabilidade (para quem não dá probabilidade, a primeira com relação).

Clicando numa aresta aparecem as frases do par, o rótulo e a probabilidade de
cada sistema, o rótulo revisado no P2 (quando o par está entre os revisados),
se o par está no PrimeKG e em quantos casos de treino cada grafo tem a aresta.

Entradas: config.P2_TEST_PAIRS, data/processed/predictions/multicare_test.csv
(o join é feito só dentro desse arquivo: os pair_ids "p0…" também existem nos
pares de treino), config.P2_SILVER, data/interim/primekg_pairs.csv e
data/processed/graph/kg_<sistema>.csv.
Uso: PYTHONPATH=src python -m kg_llm.build_viewer [--predictions outro.csv]
Abre depois: assets/graph_viewer/index.html direto no navegador.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from kg_llm.build_app import COLORS
from kg_llm.build_graph import GRAPH_DIR, GRAPH_SYSTEMS
from kg_llm.config import DATA_INTERIM, DATA_PROCESSED, NONE_LABEL, P1_CASES, P2_SILVER, P2_TEST_PAIRS, ROOT

TEMPLATE = Path(__file__).with_name("viewer_template.html")
OUT_DIR = ROOT / "assets" / "graph_viewer"
PREDICTIONS = DATA_PROCESSED / "predictions" / "multicare_test.csv"
VIEW_SYSTEMS = ["p1_rules", "p2_logreg", "llm_few", "logreg_llm", "biomedbert"]
NAMES = {"p1_rules": "P1 · regras", "p2_logreg": "P2 · LogReg", "llm_few": "LLM few-shot (professor)",
         "logreg_llm": "P3 · LogReg", "biomedbert": "P3 · BiomedBERT"}
RINGS = {"symptom": 80, "anatomical_site": 70, "diagnosis": 60, "exam": 50, "treatment": 20}


def primekg_flag(row, known: set, diseases: set, others: set):
    """1 = par conhecido no PrimeKG, 0 = o PrimeKG julga mas não tem, None = não julgável.

    Julgável = as duas pontas aparecem no primekg_pairs.csv para aquela relação (como no build_graph).
    """
    if (row.e1_type, row.e2_type) == ("diagnosis", "treatment"):
        key = ("TREATED_BY", row.e1_label, row.e2_label)
    elif (row.e1_type, row.e2_type) == ("symptom", "diagnosis"):
        key = ("SUPPORTS", row.e2_label, row.e1_label)
    else:
        return None
    if key in known:
        return 1
    return 0 if (key[0], key[1]) in diseases and (key[0], key[2]) in others else None


def train_graph_lookup() -> dict:
    """(e1_type, e1_label, e2_type, e2_label) -> ["RELAÇÃO n_casos" em cada grafo de treino]."""
    lookup = {}
    for i, system in enumerate(GRAPH_SYSTEMS):
        kg = pd.read_csv(GRAPH_DIR / f"kg_{system}.csv")  # já vem ordenado por n_cases
        for row in kg.itertuples():
            cell = lookup.setdefault((row.e1_type, row.e1_label, row.e2_type, row.e2_label), [""] * len(GRAPH_SYSTEMS))
            if not cell[i]:
                cell[i] = f"{row.relation} {row.n_cases}"
    return lookup


def choose(mentions: pd.DataFrame, system: str):
    """Relação e probabilidade do sistema para o par: a menção com relação de maior score."""
    related = mentions[mentions[system].notna() & (mentions[system] != NONE_LABEL)]
    if related.empty:
        return None, None
    score_col = f"{system}_score"
    if score_col in related.columns and related[score_col].notna().any():
        best = related.loc[related[score_col].idxmax()]
        return best[system], round(float(best[score_col]), 3)
    return related.iloc[0][system], None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default=str(PREDICTIONS))
    args = parser.parse_args()

    pairs = pd.read_csv(P2_TEST_PAIRS)
    predictions = pd.read_csv(args.predictions)
    pairs = pairs.merge(predictions, on="pair_id", how="left", validate="one_to_one")
    missing = [s for s in VIEW_SYSTEMS if s not in pairs.columns]
    systems = [s for s in VIEW_SYSTEMS if s not in missing]
    if missing:
        print(f"aviso: sem a coluna {', '.join(missing)} em {args.predictions}; esses sistemas ficam de fora")
    silver = dict(zip(*pd.read_csv(P2_SILVER, usecols=["pair_id", "gold_label"]).dropna().values.T))
    primekg = pd.read_csv(DATA_INTERIM / "primekg_pairs.csv")
    known = set(zip(primekg["relation"], primekg["diagnosis_label"], primekg["other_label"]))
    diseases = set(zip(primekg["relation"], primekg["diagnosis_label"]))
    others = set(zip(primekg["relation"], primekg["other_label"]))
    in_train = train_graph_lookup()
    cases = pd.read_csv(P1_CASES).set_index("case_id")

    payload = {}
    by_case = dict(list(pairs.groupby("case_id")))
    for case_id in sorted(cases.index):  # os 56 casos do P1; alguns não têm par candidato
        case_pairs = by_case.get(case_id, pairs.head(0))
        nodes, edges, sentences = {}, [], {}
        for (e1t, e1l, e2t, e2l), mentions in case_pairs.groupby(["e1_type", "e1_label", "e2_type", "e2_label"], sort=False):
            s, t = f"{e1t}:{e1l}", f"{e2t}:{e2l}"
            nodes[s] = {"id": s, "label": e1l, "type": e1t}
            nodes[t] = {"id": t, "label": e2l, "type": e2t}
            chosen = [choose(mentions, system) for system in systems]
            ms = []
            for m in mentions.itertuples():
                sentences[str(m.sent_idx)] = m.sentence
                labels = [getattr(m, system) if isinstance(getattr(m, system), str) else "" for system in systems]
                scores = [None if pd.isna(getattr(m, f"{system}_score", None)) else round(float(getattr(m, f"{system}_score")), 3)
                          for system in systems]
                ms.append([int(m.sent_idx), int(m.e1_start), int(m.e1_end), int(m.e2_start), int(m.e2_end),
                           labels, scores, silver.get(m.pair_id, "")])
            edges.append({"s": s, "t": t, "r": [c[0] for c in chosen], "p": [c[1] for c in chosen],
                          "pk": primekg_flag(mentions.iloc[0], known, diseases, others),
                          "kg": in_train.get((e1t, e1l, e2t, e2l), [""] * len(GRAPH_SYSTEMS)), "m": ms})
        case = cases.loc[case_id]
        sex = {"Female": "feminino", "Male": "masculino"}.get(case["gender"], "sexo não informado")
        patient = f"{'?' if pd.isna(case['age']) else int(case['age'])} anos, {sex}"
        payload[case_id] = {"patient": patient, "text": case["case_text"],
                            "nodes": list(nodes.values()), "edges": edges, "sentences": sentences}

    def to_js(obj) -> str:
        # "</" escapado para um texto de caso nunca fechar a tag <script> por acidente
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    html = (
        TEMPLATE.read_text(encoding="utf-8")
        .replace("__DATA__", to_js(payload))
        .replace("__SYSTEMS__", to_js({s: NAMES[s] for s in systems}))
        .replace("__GRAPHS__", to_js(GRAPH_SYSTEMS))
        .replace("__COLORS__", json.dumps(COLORS))
        .replace("__RINGS__", json.dumps(RINGS))
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "index.html").write_text(html, encoding="utf-8")
    n_edges = sum(len(c["edges"]) for c in payload.values())
    print(f"{len(payload)} casos, {len(pairs)} pares, {n_edges} pares de entidades; sistemas: {', '.join(systems)}")
    print(f"-> {OUT_DIR / 'index.html'} ({(OUT_DIR / 'index.html').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
