"""Baixa o PrimeKG e mapeia parte dele para os rótulos MeSH do nosso NER.

O PrimeKG (Chandak et al., 2023; Harvard Dataverse, doi:10.7910/DVN/IXA7BM) é
um grafo biomédico montado a partir de ~20 bases curadas. Ele é a segunda
fonte externa para conferir arestas do nosso grafo:
- doença–droga "indication"                    -> TREATED_BY
- doença–fenótipo "disease_phenotype_positive" -> SUPPORTS

Os nós do PrimeKG têm nomes do MONDO (doenças), DrugBank (drogas) e HPO
(fenótipos), não do MeSH. O mapeamento é só por nome normalizado: minúsculas,
sem pontuação, sem o "(disease)" do fim, palavras sem o "s" final e em ordem
alfabética (assim "Diabetes Mellitus, Type 2" casa com "type 2 diabetes
mellitus"), comparando com o nome e os entry terms dos descritores MeSH de
cada gazetteer do P1 (diagnosis, treatment, symptom).

Baixamos nodes.csv + edges.csv, que são o mesmo grafo do kg.csv em ~400 MB em
vez de ~1 GB; o edges.csv é lido em pedaços.

Uso: PYTHONPATH=src python -m kg_llm.primekg
"""

from __future__ import annotations

import re

import pandas as pd
import requests

from kg_llm.config import DATA_EXTERNAL, DATA_INTERIM, P2_TRAIN_PAIRS
from kg_llm.diagnosis_data import download, read_mesh

from kg_extraction.config import EXCLUDED_MESH_UI, GAZETTEER_FILES

PRIMEKG_DIR = DATA_EXTERNAL / "primekg"
DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile"

# ids dos arquivos no Dataverse (versão 2.1 do dataset) e tamanhos esperados.
# O nodes.csv vira nodes.tab no Dataverse; "format=original" devolve o CSV.
PRIMEKG_FILES = {
    "nodes.csv": ("6180617?format=original", 7869553),
    "edges.csv": ("6180616", 386582390),
}

# relação do PrimeKG -> nossa relação, e o tipo de nó do "outro" lado
PRIMEKG_RELATIONS = {"indication": "TREATED_BY", "disease_phenotype_positive": "SUPPORTS"}
OTHER_SIDE = {"TREATED_BY": ("drug", "treatment"), "SUPPORTS": ("effect/phenotype", "symptom")}


def download_primekg() -> None:
    for name, (file_id, size) in PRIMEKG_FILES.items():
        url = f"{DATAVERSE}/{file_id}"
        try:
            download(url, PRIMEKG_DIR / name, size)
        except requests.HTTPError:
            # o Dataverse às vezes recusa o cliente do requests (403); com curl funciona
            print(f"não deu para baixar {name}; baixe à mão com:\n  curl -L -o {PRIMEKG_DIR / name} '{url}'")
            raise


def norm(name: str) -> str:
    name = re.sub(r"\s*\([^)]*\)$", "", str(name).lower())  # "anemia (disease)" -> "anemia"
    words = re.sub(r"[^a-z0-9]+", " ", name).split()
    words = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]
    return " ".join(sorted(words))


def mesh_names(entity_type: str, entry_terms: dict) -> dict:
    """Nome normalizado -> rótulo MeSH (canonical) do gazetteer de um tipo de entidade."""
    gazetteer = pd.read_csv(GAZETTEER_FILES[entity_type])
    gazetteer = gazetteer[~gazetteer["mesh_ui"].isin(EXCLUDED_MESH_UI)]
    names = {}
    for ui, canonical, synonym in gazetteer.drop_duplicates().itertuples(index=False):
        names.setdefault(norm(canonical), canonical)
        names.setdefault(norm(synonym), canonical)
    for ui, canonical in gazetteer[["mesh_ui", "canonical"]].drop_duplicates().itertuples(index=False):
        for term in entry_terms.get(ui, []):
            names.setdefault(norm(term), canonical)
    return names


def read_edges(node_type: dict) -> pd.DataFrame:
    """Arestas de indicação e de fenótipo, com a doença sempre do lado x."""
    chunks = []
    reader = pd.read_csv(PRIMEKG_DIR / "edges.csv", usecols=["relation", "x_index", "y_index"], chunksize=1_000_000)
    for chunk in reader:
        chunks.append(chunk[chunk["relation"].isin(PRIMEKG_RELATIONS)])
    edges = pd.concat(chunks, ignore_index=True)
    swap = edges["x_index"].map(node_type) != "disease"
    edges["disease"] = edges["x_index"].where(~swap, edges["y_index"])
    edges["other"] = edges["y_index"].where(~swap, edges["x_index"])
    edges["relation"] = edges["relation"].map(PRIMEKG_RELATIONS)
    return edges[["relation", "disease", "other"]].drop_duplicates()


def main() -> None:
    download_primekg()
    mesh = read_mesh()
    entry_terms = dict(zip(mesh["descriptor_ui"], mesh["entry_terms"]))
    names = {t: mesh_names(t, entry_terms) for t in ("diagnosis", "treatment", "symptom")}

    nodes = pd.read_csv(PRIMEKG_DIR / "nodes.csv", usecols=["node_index", "node_type", "node_name"])
    node_type = dict(zip(nodes["node_index"], nodes["node_type"]))
    node_name = dict(zip(nodes["node_index"], nodes["node_name"]))
    node_key = dict(zip(nodes["node_index"], nodes["node_name"].map(norm)))

    edges = read_edges(node_type)
    print("arestas do PrimeKG (doença, outro):", edges["relation"].value_counts().to_dict())

    edges["primekg_disease"] = edges["disease"].map(node_name)
    edges["primekg_other"] = edges["other"].map(node_name)
    edges["diagnosis_label"] = edges["disease"].map(node_key).map(names["diagnosis"])
    edges["other_label"] = None
    for relation, (_, our_type) in OTHER_SIDE.items():
        is_rel = edges["relation"] == relation
        edges.loc[is_rel, "other_label"] = edges.loc[is_rel, "other"].map(node_key).map(names[our_type])

    pairs = edges.dropna(subset=["diagnosis_label", "other_label"])
    pairs = pairs.drop_duplicates(subset=["relation", "diagnosis_label", "other_label"])
    columns = ["relation", "diagnosis_label", "other_label", "primekg_disease", "primekg_other"]
    pairs[columns].to_csv(DATA_INTERIM / "primekg_pairs.csv", index=False)
    print(f"{len(pairs)} pares mapeados para MeSH -> primekg_pairs.csv:", pairs["relation"].value_counts().to_dict())

    # cobertura: rótulos dos pares de treino do P2 que casam com algum nó do PrimeKG do tipo certo
    train = pd.read_csv(P2_TRAIN_PAIRS, usecols=["pair_type", "e1_type", "e1_label", "e2_type", "e2_label"])
    print("\ncobertura dos rótulos dos pares de treino do P2:")
    for our_type, primekg_type in (("diagnosis", "disease"), ("treatment", "drug"), ("symptom", "effect/phenotype")):
        labels = set(train.loc[train["e1_type"] == our_type, "e1_label"]) | set(train.loc[train["e2_type"] == our_type, "e2_label"])
        keys = {node_key[i] for i, t in node_type.items() if t == primekg_type}
        mapped = {label for key, label in names[our_type].items() if key in keys}
        in_edges = set(pairs["diagnosis_label"]) if our_type == "diagnosis" else set(pairs["other_label"])
        print(f"  {our_type}: {len(labels & mapped)}/{len(labels)} casam com um nó '{primekg_type}', "
              f"{len(labels & in_edges)} aparecem em alguma aresta mapeada")

    # prévia da concordância: pares de rótulos do treino que o PrimeKG também tem
    known = set(zip(pairs["relation"], pairs["diagnosis_label"], pairs["other_label"]))
    for pair_type, relation, dx, other in (("diagnosis-treatment", "TREATED_BY", "e1_label", "e2_label"),
                                           ("symptom-diagnosis", "SUPPORTS", "e2_label", "e1_label")):
        sub = train[train["pair_type"] == pair_type]
        unique = set(zip(sub[dx], sub[other]))
        hits = {p for p in unique if (relation, *p) in known}
        print(f"  {pair_type}: {len(hits)}/{len(unique)} pares de rótulos distintos do treino estão no PrimeKG ({relation})")


if __name__ == "__main__":
    main()
