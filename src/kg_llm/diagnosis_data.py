"""Prepara os dados do modo diagnóstico: casos de teste, gabarito MeSH e NER.

No modo diagnóstico escondemos os diagnósticos de um caso novo e tentamos
adivinhá-los a partir dos achados (sintomas, exames, resultados, sítios
anatômicos), usando o grafo montado com os 4.000 casos de treino do P2.
Como não temos anotação humana, o gabarito vem dos `major_mesh_terms` do
artigo (atribuídos pelos indexadores da NLM): ficam só os descritores que são
doença (árvore C ou F03) e que existem como diagnóstico no gazetteer do P1.

Passos:
1. baixa cases.parquet e metadata.parquet do MultiCaRe (Zenodo) e o arquivo
   ASCII de descritores do MeSH 2025 (mesmo ano do gazetteer do P1);
2. escreve mesh_tree.csv (descritor -> tree numbers);
3. sorteia 200 casos de artigos com um caso só, fora do treino do P2 e dos
   56 casos do P1 -> diag_cases.csv;
4. roda o NER do P1 pelo código do P2 (só match exato, como nos pares de
   treino do P2) -> diag_pairs.csv e diag_entities.csv.

Uso: PYTHONPATH=src python -m kg_llm.diagnosis_data
"""

from __future__ import annotations

import pandas as pd
import requests

from kg_llm.config import DATA_EXTERNAL, DATA_INTERIM, P1_CASES, P2_SAMPLE_CASES, P2_TRAIN_PAIRS, SEED

from kg_extraction.config import GAZETTEER_FILES
from kg_extraction.features.preprocessing import split_sentences
from kg_extraction.features.relations import assign_history, build_exam_result, reclassify_treatment_matches
from kg_extraction.features.triggers import find_triggers_in_sentence, load_triggers
from kg_extraction.features.value_unit_extraction import build_value_unit_pattern, find_value_units, load_units
from kg_ml.candidates import build_pairs, find_entities_exact, load_gazetteers

MULTICARE_DIR = DATA_EXTERNAL / "multicare"
MESH_DIR = DATA_EXTERNAL / "mesh"
MESH_FILE = MESH_DIR / "d2025.bin"
MESH_URL = "https://nlmpubs.nlm.nih.gov/projects/mesh/2025/asciimesh/d2025.bin"
ZENODO_CONCEPT_ID = "10079369"
N_CASES = 200


def download(url: str, destination, expected_size: int | None = None) -> None:
    """Baixa em pedaços; pula se o arquivo já existe (e tem o tamanho esperado)."""
    if destination.exists() and (expected_size is None or destination.stat().st_size == expected_size):
        print(f"{destination.name} já baixado")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    size = f" ({expected_size / 1e6:.0f} MB)" if expected_size else ""
    print(f"baixando {destination.name}{size}...")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(destination, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)


def download_multicare() -> None:
    record = requests.get(f"https://zenodo.org/api/records/{ZENODO_CONCEPT_ID}/versions/latest", timeout=60).json()
    print(f"MultiCaRe versão {record['metadata']['version']}")
    files = {f["key"]: f for f in record["files"]}
    for name in ("cases.parquet", "metadata.parquet"):
        download(files[name]["links"]["self"], MULTICARE_DIR / name, files[name]["size"])


def read_mesh(path=MESH_FILE) -> pd.DataFrame:
    """Lê o arquivo ASCII do MeSH: um registro por descritor (UI, nome, tree numbers, entry terms)."""
    records, rec = [], None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line == "*NEWRECORD":
                rec = {"descriptor_ui": "", "name": "", "tree_numbers": [], "entry_terms": []}
                records.append(rec)
            elif " = " in line and rec is not None:
                key, value = line.split(" = ", 1)
                if key == "MH":
                    rec["name"] = value
                elif key == "UI":
                    rec["descriptor_ui"] = value
                elif key == "MN":
                    rec["tree_numbers"].append(value)
                elif key in ("ENTRY", "PRINT ENTRY"):
                    rec["entry_terms"].append(value.split("|")[0])
    return pd.DataFrame(records)


def load_articles() -> pd.DataFrame:
    """Um caso por linha, já com os metadados do artigo (título, case_amount, major_mesh_terms)."""
    articles = pd.read_parquet(MULTICARE_DIR / "cases.parquet")
    cases = articles.explode("cases").dropna(subset=["cases"])
    cases = pd.concat([cases[["article_id"]].reset_index(drop=True), pd.json_normalize(cases["cases"].tolist())], axis=1)

    meta = pd.read_parquet(MULTICARE_DIR / "metadata.parquet")
    meta = pd.concat([meta[["article_id"]], pd.json_normalize(meta["article_metadata"].tolist())], axis=1)
    meta = meta[["article_id", "title", "case_amount", "major_mesh_terms"]]
    return meta.merge(cases, on="article_id", how="left")


def strip_qualifier(term: str) -> str:
    """'Stomach Diseases / diagnosis' -> 'Stomach Diseases'."""
    return term.split(" / ")[0].strip()


def gold_diseases(terms, ui_by_name: dict, is_disease: dict, diagnosis_label: dict) -> tuple[list, list]:
    """Descritores major que são doença (C/F03) e os que, além disso, estão no gazetteer de diagnóstico."""
    diseases, in_gazetteer = [], []
    for name in dict.fromkeys(strip_qualifier(t) for t in terms):
        ui = ui_by_name.get(name.lower())
        if ui is None or not is_disease[ui]:
            continue
        diseases.append(ui)
        if ui in diagnosis_label:
            in_gazetteer.append(ui)
    return diseases, in_gazetteer


def case_entities(case_id: str, text: str, gazetteers, triggers, unit_pattern) -> list[dict]:
    """Todas as entidades do NER (match exato), com as mesmas correções de tipo do P1."""
    rows = []
    for sent_idx, sentence in enumerate(split_sentences(text)):
        matches = find_entities_exact(sentence, gazetteers, sent_idx)
        if not matches:
            continue
        value_units = find_value_units(sentence, unit_pattern)
        admin_triggers = find_triggers_in_sentence(sentence, triggers, "administration")
        history_triggers = find_triggers_in_sentence(sentence, triggers, "medical_history")
        reclassified = reclassify_treatment_matches(matches, value_units, admin_triggers)
        history = assign_history(matches, history_triggers) - reclassified
        for i, m in enumerate(matches):
            etype = "exam" if i in reclassified else m.entity_type
            result = build_exam_result(m, value_units) if etype == "exam" else None
            rows.append({
                "case_id": case_id,
                "sent_idx": sent_idx,
                "type": etype,
                "label": m.canonical_label,
                "text": m.matched_text,
                "mesh_ui": m.mesh_ui,
                "start": m.start,
                "end": m.end,
                "history": i in history,  # "history of X": antecedente, não achado atual
                "result": f"{result['value']} {result['unit']}" if result else "",  # valor+unidade do exame
            })
    return rows


def main() -> None:
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    download_multicare()
    download(MESH_URL, MESH_FILE)

    # MeSH: descritor -> tree numbers
    mesh = read_mesh()
    mesh_tree = mesh[["descriptor_ui", "name"]].copy()
    mesh_tree["tree_numbers"] = mesh["tree_numbers"].str.join(" | ")
    mesh_tree.to_csv(DATA_INTERIM / "mesh_tree.csv", index=False)
    print(f"{len(mesh_tree)} descritores MeSH -> mesh_tree.csv")

    # nome -> UI (nome oficial primeiro; entry terms cobrem descritores renomeados)
    ui_by_name = {}
    for row in mesh.itertuples():
        for term in row.entry_terms:
            ui_by_name.setdefault(term.lower(), row.descriptor_ui)
    ui_by_name.update({name.lower(): ui for name, ui in zip(mesh["name"], mesh["descriptor_ui"])})
    is_disease = {row.descriptor_ui: any(t.startswith("C") or t.startswith("F03") for t in row.tree_numbers)
                  for row in mesh.itertuples()}
    gazetteer = pd.read_csv(GAZETTEER_FILES["diagnosis"])
    diagnosis_label = dict(zip(gazetteer["mesh_ui"], gazetteer["canonical"]))

    # filtros dos artigos candidatos
    cases = load_articles()
    print(f"{cases['article_id'].nunique()} artigos no MultiCaRe")
    cases = cases[cases["case_amount"] == 1]
    print(f"{len(cases)} com um caso só (case_amount == 1)")
    used = set(pd.read_csv(P2_SAMPLE_CASES)["article_id"]) | set(pd.read_csv(P1_CASES)["article_id"])
    cases = cases[~cases["article_id"].isin(used)]
    print(f"{len(cases)} fora do treino do P2 e dos 56 casos do P1")
    cases = cases[cases["case_text"].str.len() > 200]
    print(f"{len(cases)} com case_text > 200 caracteres")

    gold = cases["major_mesh_terms"].apply(lambda terms: gold_diseases(terms, ui_by_name, is_disease, diagnosis_label))
    cases = cases.assign(n_disease=gold.str[0].str.len(), gold_ui=gold.str[1])
    cases = cases[cases["n_disease"] > 0]
    print(f"{len(cases)} com algum major MeSH de doença (árvore C ou F03)")
    cases = cases[cases["gold_ui"].str.len() > 0]
    print(f"{len(cases)} com alguma dessas doenças no gazetteer de diagnóstico")

    sample = cases.sample(n=min(N_CASES, len(cases)), random_state=SEED).sort_values("case_id")
    sample["gold_mesh"] = sample["gold_ui"].apply(lambda uis: " | ".join(diagnosis_label[ui] for ui in uis))
    sample["gold_mesh_ui"] = sample["gold_ui"].str.join(" | ")
    sample["n_gold"] = sample["gold_ui"].str.len()
    sample["major_mesh_terms"] = sample["major_mesh_terms"].apply(lambda terms: " | ".join(terms))

    # NER do P1 nos casos de teste, com as mesmas opções dos pares de treino do P2 (fuzzy=False)
    print(f"NER em {len(sample)} casos...")
    pairs = build_pairs(sample, fuzzy=False)
    pairs["pair_id"] = [f"d{i}" for i in range(len(pairs))]
    pairs.to_csv(DATA_INTERIM / "diag_pairs.csv", index=False)

    gazetteers = load_gazetteers()
    triggers = load_triggers()
    unit_pattern = build_value_unit_pattern(load_units())
    rows = []
    for case in sample.itertuples():
        rows.extend(case_entities(case.case_id, str(case.case_text), gazetteers, triggers, unit_pattern))
    entities = pd.DataFrame(rows)
    entities.to_csv(DATA_INTERIM / "diag_entities.csv", index=False)

    # o gabarito aparece no texto (como diagnóstico) e no treino? (só para conferência)
    found = entities[entities["type"] == "diagnosis"].groupby("case_id")["mesh_ui"].agg(set)
    train = pd.read_csv(P2_TRAIN_PAIRS, usecols=["e1_type", "e1_label", "e2_type", "e2_label"])
    train_dx = set(train.loc[train["e1_type"] == "diagnosis", "e1_label"]) | set(train.loc[train["e2_type"] == "diagnosis", "e2_label"])
    sample["gold_in_text"] = [sum(ui in found.get(c, set()) for ui in uis) for c, uis in zip(sample["case_id"], sample["gold_ui"])]
    sample["gold_in_train"] = sample["gold_ui"].apply(lambda uis: sum(diagnosis_label[ui] in train_dx for ui in uis))

    columns = ["case_id", "article_id", "title", "age", "gender", "case_text", "gold_mesh", "gold_mesh_ui",
               "n_gold", "gold_in_text", "gold_in_train", "major_mesh_terms"]
    sample[columns].to_csv(DATA_INTERIM / "diag_cases.csv", index=False)

    print(f"\n{len(sample)} casos -> diag_cases.csv")
    print(f"doenças do gabarito por caso: média {sample['n_gold'].mean():.2f}, distribuição {sample['n_gold'].value_counts().sort_index().to_dict()}")
    print(f"gabarito citado no texto pelo NER: {sample['gold_in_text'].sum()}/{sample['n_gold'].sum()} doenças")
    print(f"gabarito presente como diagnóstico nos pares de treino: {sample['gold_in_train'].sum()}/{sample['n_gold'].sum()} doenças")
    print(f"{len(entities)} entidades -> diag_entities.csv; por caso e tipo:")
    print(entities.groupby(["case_id", "type"]).size().unstack(fill_value=0).reindex(sample["case_id"], fill_value=0).describe().round(1).loc[["mean", "50%", "max"]])
    print(f"{len(pairs)} pares -> diag_pairs.csv ({len(pairs) / len(sample):.1f} por caso)")
    print(pairs["pair_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
