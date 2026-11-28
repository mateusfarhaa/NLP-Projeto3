"""Leitura do MACCROBAT2020: download, arquivos BRAT e mapeamento para o P2.

MACCROBAT2020 (figshare, artigo 9764942, CC BY 4.0): 200 relatos de caso do
PubMed Central anotados à mão no formato BRAT. Cada documento tem um .txt e um
.ann com entidades (T), eventos (E, cujo gatilho é uma entidade T), relações
(R, como "MODIFY Arg1:T3 Arg2:E1") e atributos (A, como "POLARITY E2 NEG").

Tipos (MACCROBAT -> P2): Disease_disorder -> diagnosis, Sign_symptom -> symptom,
Diagnostic_procedure -> exam, Therapeutic_procedure e Medication -> treatment,
Biological_structure -> anatomical_site. O resto é ignorado.

Relações (valem nas duas ordens dos argumentos):
- MODIFY local–diagnóstico -> LOCATED_IN
- MODIFY local–exame -> PERFORMED_ON
- MODIFY local–tratamento -> TARGETS
- CAUSE diagnóstico–sintoma -> SUPPORTS
Se uma das entidades tem um IDENTICAL (ex.: "computed tomography" e "CT"), a
relação vale também para a outra menção.

Quem monta os pares é o kg_llm.maccrobat.

Uso (só baixa e resume o corpus): PYTHONPATH=src python -m kg_llm.maccrobat_brat
"""

from __future__ import annotations

import zipfile
from collections import Counter

import requests

from kg_llm.config import DATA_EXTERNAL

from kg_extraction.features.preprocessing import split_sentences

ZIP_URL = "https://ndownloader.figshare.com/files/21489405"  # MACCROBAT2020.zip
ZIP_SIZE = 1070089
RAW_DIR = DATA_EXTERNAL / "maccrobat"

TYPE_MAP = {
    "Disease_disorder": "diagnosis",
    "Sign_symptom": "symptom",
    "Diagnostic_procedure": "exam",
    "Therapeutic_procedure": "treatment",
    "Medication": "treatment",
    "Biological_structure": "anatomical_site",
}
# (relação do MACCROBAT, tipos do P2 em qualquer ordem) -> relação do P2
GOLD_MAP = {
    ("MODIFY", frozenset({"anatomical_site", "diagnosis"})): "LOCATED_IN",
    ("MODIFY", frozenset({"anatomical_site", "exam"})): "PERFORMED_ON",
    ("MODIFY", frozenset({"anatomical_site", "treatment"})): "TARGETS",
    ("CAUSE", frozenset({"diagnosis", "symptom"})): "SUPPORTS",
}


def download() -> None:
    zip_path = RAW_DIR / "MACCROBAT2020.zip"
    if not (zip_path.exists() and zip_path.stat().st_size == ZIP_SIZE):
        print("baixando MACCROBAT2020.zip do figshare (1 MB)...")
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        response = requests.get(ZIP_URL, timeout=60)
        response.raise_for_status()
        zip_path.write_bytes(response.content)
    if not list(RAW_DIR.glob("*.ann")):
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(RAW_DIR)


def read_ann(path):
    """Entidades {T: (tipo, início, fim)}, relações [(nome, T, T)] e os T negados de um .ann."""
    entities, triggers, relations, negated = {}, {}, [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if line.startswith("T"):
            etype, spans = fields[1].split(" ", 1)
            offsets = [int(x) for x in spans.replace(";", " ").split()]
            entities[fields[0]] = (etype, min(offsets), max(offsets))  # span descontínuo vira o trecho todo
        elif line.startswith("E"):
            triggers[fields[0]] = fields[1].split()[0].split(":")[1]  # "E4  Sign_symptom:T7" -> T7
        elif line.startswith("R"):
            name, arg1, arg2 = fields[1].split()
            relations.append((name, arg1.split(":")[1], arg2.split(":")[1]))
        elif line.startswith("A"):
            attribute = fields[1].split()
            if attribute[0] == "POLARITY" and attribute[-1] == "NEG":
                negated.add(attribute[1])
    # Relações e atributos apontam para eventos (E); trocamos pelo gatilho (T).
    relations = [(name, triggers.get(a, a), triggers.get(b, b)) for name, a, b in relations]
    negated = {triggers.get(x, x) for x in negated}
    return entities, relations, negated


def p2_type(entities, tid):
    return TYPE_MAP.get(entities.get(tid, ("",))[0])


def gold_relations(entities, relations) -> dict:
    """{frozenset(T1, T2): relação do P2} com as relações anotadas que têm equivalente no P2."""
    gold = {}
    for name, a, b in relations:
        key = (name, frozenset({p2_type(entities, a), p2_type(entities, b)}))
        if key in GOLD_MAP:
            gold[frozenset({a, b})] = GOLD_MAP[key]
    return gold


def with_aliases(gold: dict, entities, relations) -> dict:
    """Nome e abreviação ("computed tomography (CT) of the chest") são ligados por IDENTICAL,
    mas a relação é anotada numa menção só. Ela passa a valer também para a outra menção."""
    aliases = {}
    for name, a, b in relations:
        if name == "IDENTICAL" and p2_type(entities, a) == p2_type(entities, b):
            aliases.setdefault(a, set()).add(b)
            aliases.setdefault(b, set()).add(a)
    extended = dict(gold)
    for key, label in gold.items():
        a, b = key
        for other in aliases.get(a, set()):
            extended.setdefault(frozenset({other, b}), label)
        for other in aliases.get(b, set()):
            extended.setdefault(frozenset({a, other}), label)
    return extended


def locate_sentences(text: str):
    """Sentenças do P1 e onde cada uma começa no texto normalizado.

    O split_sentences do P1 junta espaços repetidos antes de dividir, então
    guardamos, para cada caractere do texto original, a posição no texto
    normalizado (para converter os offsets do BRAT).
    """
    chars, position = [], []
    for ch in text:
        if ch.isspace():
            if chars and chars[-1] == " ":
                position.append(len(chars) - 1)
                continue
            ch = " "
        chars.append(ch)
        position.append(len(chars) - 1)
    normalized = "".join(chars)
    sentences, starts, cursor = split_sentences(text), [], 0
    for sentence in sentences:
        cursor = normalized.index(sentence, cursor)
        starts.append(cursor)
        cursor += len(sentence)
    return sentences, starts, position


def place(start: int, end: int, sentences, starts, position):
    """(sent_idx, início, fim) da entidade dentro da sentença, ou None se cruza duas sentenças."""
    s, e = position[start], position[end - 1] + 1
    for sent_idx, (sent_start, sentence) in enumerate(zip(starts, sentences)):
        if sent_start <= s and e <= sent_start + len(sentence):
            return sent_idx, s - sent_start, e - sent_start
    return None


def documents():
    """(doc_id, texto, entidades, relações, negados) de cada documento, em ordem de id."""
    for ann_path in sorted(RAW_DIR.glob("*.ann")):
        text = ann_path.with_suffix(".txt").read_text(encoding="utf-8")
        yield (ann_path.stem, text, *read_ann(ann_path))


def main() -> None:
    download()
    n_docs, entity_types, gold_labels = 0, Counter(), Counter()
    for _, _, entities, relations, _ in documents():
        n_docs += 1
        entity_types.update(TYPE_MAP.get(etype, "(ignorado)") for etype, _, _ in entities.values())
        gold_labels.update(gold_relations(entities, relations).values())
    print(f"{n_docs} documentos em {RAW_DIR}")
    print("entidades por tipo do P2:", dict(entity_types.most_common()))
    print("relações anotadas com equivalente no P2:", dict(gold_labels.most_common()))


if __name__ == "__main__":
    main()
