"""Conjunto de teste de relações com gabarito humano (MACCROBAT2020).

Ninguém da equipe tem formação clínica para anotar relações, então usamos o
MACCROBAT2020 como gabarito (download, leitura do BRAT e mapeamento de tipos e
relações ficam em kg_llm.maccrobat_brat).

Os pares usam as entidades do próprio gabarito (não o NER do P1), para a nota
medir só a etapa de relação. O resto segue o P2 (kg_ml.candidates): mesma
divisão em sentenças, mesmo limite de tokens entre as entidades, mesmas
colunas, e o p1_label é o que a regra do P1 diria para o par. gold_label é a
relação anotada (ou NONE), e e1_negated/e2_negated vêm do POLARITY NEG.

Só entram os tipos de par com relação equivalente no MACCROBAT. exam-diagnosis,
exam-symptom e diagnosis-treatment ficam de fora (todo par seria NONE), e
symptom-diagnosis é gabarito parcial (CAUSE é raro).

Como as chamadas ao LLM são limitadas, sorteamos documentos inteiros até ~2.000
pares, o que mantém a proporção natural de NONE. Os documentos sorteados são os
valores de case_id.

Saídas: data/interim/maccrobat_pairs.csv e data/processed/maccrobat_stats.csv
Uso: PYTHONPATH=src python -m kg_llm.maccrobat
"""

from __future__ import annotations

import pandas as pd

from kg_llm.config import DATA_INTERIM, DATA_PROCESSED, NONE_LABEL, PAIR_RELATIONS, SEED
from kg_llm.maccrobat_brat import TYPE_MAP, documents, download, gold_relations, locate_sentences, place, with_aliases

from kg_extraction.features.gazetteer_ner import EntityMatch
from kg_extraction.features.preprocessing import normalize
from kg_extraction.features.relations import assign_history, reclassify_treatment_matches
from kg_extraction.features.triggers import find_triggers_in_sentence, load_triggers
from kg_extraction.features.value_unit_extraction import build_value_unit_pattern, find_value_units, load_units
from kg_ml.candidates import CONTEXT_TOKENS, load_gazetteers, words
from kg_ml.config import MAX_TOKENS_BETWEEN

MAX_PAIRS = 2000
KEPT_TYPES = [("diagnosis", "anatomical_site"), ("treatment", "anatomical_site"),
              ("exam", "anatomical_site"), ("symptom", "diagnosis")]
PARTIAL_GOLD = {"symptom-diagnosis": "partial gold (CAUSE é raro no MACCROBAT)"}


def sentence_entities(text: str, entities, gazetteers):
    """Sentenças do documento e, por sentença, as entidades dos tipos do P2 como EntityMatch do P1."""
    sentences, starts, position = locate_sentences(text)
    by_sentence = {}
    for tid, (mtype, start, end) in entities.items():
        placed = place(start, end, sentences, starts, position) if mtype in TYPE_MAP else None
        if placed is None:
            continue
        sent_idx, s, e = placed
        etype, mention = TYPE_MAP[mtype], sentences[sent_idx][s:e]
        found = gazetteers[etype].synonym_to_entries.get(normalize(mention))
        label = found[0].canonical if found else normalize(mention)  # rótulo MeSH se o texto bate exato
        by_sentence.setdefault(sent_idx, []).append((tid, EntityMatch(etype, "", label, mention, s, e, sent_idx, "gold", 0)))
    return sentences, by_sentence


def p1_skipped(sentence: str, matches, triggers, unit_pattern) -> set[int]:
    """Entidades que a regra do P1 não ligaria por co-ocorrência (como em kg_ml.candidates):
    tratamento seguido de valor+unidade vira exame, e entidade depois de "history of" vira histórico."""
    value_units = find_value_units(sentence, unit_pattern)
    admin_triggers = find_triggers_in_sentence(sentence, triggers, "administration")
    history_triggers = find_triggers_in_sentence(sentence, triggers, "medical_history")
    reclassified = reclassify_treatment_matches(matches, value_units, admin_triggers)
    return reclassified | assign_history(matches, history_triggers)


def document_pairs(doc_id, text, entities, relations, negated, gazetteers, triggers, unit_pattern):
    annotated = gold_relations(entities, relations)
    gold = with_aliases(annotated, entities, relations)
    sentences, by_sentence = sentence_entities(text, entities, gazetteers)

    rows, found_gold = [], set()
    for sent_idx, ents in sorted(by_sentence.items()):
        sentence = sentences[sent_idx]
        skipped = p1_skipped(sentence, [m for _, m in ents], triggers, unit_pattern)
        for i, (tid1, e1) in enumerate(ents):
            for j, (tid2, e2) in enumerate(ents):
                if (e1.entity_type, e2.entity_type) not in KEPT_TYPES:
                    continue
                if e1.start < e2.end and e2.start < e1.end:
                    continue  # uma entidade dentro da outra: não há texto entre elas
                first, second = (e1, e2) if e1.start < e2.start else (e2, e1)
                between = sentence[first.end:second.start]
                n_between = len(words(between))
                if n_between > MAX_TOKENS_BETWEEN:
                    continue

                relation = PAIR_RELATIONS[(e1.entity_type, e2.entity_type)][0]
                gold_label = gold.get(frozenset({tid1, tid2}), NONE_LABEL)
                if gold_label != NONE_LABEL:
                    found_gold.add(frozenset({tid1, tid2}))
                rows.append({
                    "case_id": doc_id,
                    "sent_idx": sent_idx,
                    "sentence": sentence,
                    "pair_type": f"{e1.entity_type}-{e2.entity_type}",
                    "e1_type": e1.entity_type,
                    "e1_label": e1.canonical_label,
                    "e1_text": e1.matched_text,
                    "e1_start": e1.start,
                    "e1_end": e1.end,
                    "e2_type": e2.entity_type,
                    "e2_label": e2.canonical_label,
                    "e2_text": e2.matched_text,
                    "e2_start": e2.start,
                    "e2_end": e2.end,
                    "e1_first": e1.start < e2.start,
                    "between": between,
                    "n_between": n_between,
                    "left": " ".join(words(sentence[:first.start])[-CONTEXT_TOKENS:]),
                    "right": " ".join(words(sentence[second.end:])[:CONTEXT_TOKENS]),
                    # P1: SUPPORTS / LOCATED_IN / TARGETS / PERFORMED_ON são co-ocorrência na sentença
                    "p1_label": NONE_LABEL if i in skipped or j in skipped else relation,
                    "gold_label": gold_label,
                    "e1_negated": tid1 in negated,
                    "e2_negated": tid2 in negated,
                })
    # relações anotadas que não viraram par (sentenças diferentes ou longe demais)
    missed = [label for key, label in annotated.items() if key not in found_gold]
    return rows, missed


def build_pairs():
    gazetteers = load_gazetteers()
    triggers = load_triggers()
    unit_pattern = build_value_unit_pattern(load_units())
    rows, missed = [], []
    for doc_id, text, entities, relations, negated in documents():
        doc_rows, doc_missed = document_pairs(doc_id, text, entities, relations, negated, gazetteers, triggers, unit_pattern)
        rows.extend(doc_rows)
        missed.extend((doc_id, label) for label in doc_missed)
    pairs = pd.DataFrame(rows)
    # O mesmo trecho às vezes tem duas anotações (ex.: Medication e Therapeutic_procedure),
    # o que duplicaria o par. Fica um só, o positivo se houver.
    same_pair = ["case_id", "sent_idx", "pair_type", "e1_start", "e1_end", "e2_start", "e2_end"]
    positive_first = (pairs["gold_label"] == NONE_LABEL).sort_values(kind="stable").index
    pairs = pairs.loc[positive_first].drop_duplicates(same_pair).sort_index()
    return pairs, pd.DataFrame(missed, columns=["case_id", "gold_label"])


def sample_documents(pairs: pd.DataFrame) -> list[str]:
    """Sorteia documentos inteiros até MAX_PAIRS pares (no máximo)."""
    per_doc = pairs.groupby("case_id").size().sample(frac=1, random_state=SEED)
    return sorted(per_doc.index[per_doc.cumsum() <= MAX_PAIRS])


def stats_table(pairs: pd.DataFrame, missed: pd.DataFrame) -> pd.DataFrame:
    by_type = pairs.groupby("pair_type")
    stats = pd.crosstab(pairs["pair_type"], pairs["gold_label"])
    stats.insert(0, "pairs", by_type.size())
    stats.insert(0, "docs", by_type["case_id"].nunique())
    stats["pct_positive"] = (100 * (1 - stats[NONE_LABEL] / stats["pairs"])).round(1)
    stats["e1_negated"] = by_type["e1_negated"].sum()
    stats["e2_negated"] = by_type["e2_negated"].sum()
    stats["p1_positive"] = by_type["p1_label"].apply(lambda s: (s != NONE_LABEL).sum())
    label_to_type = {PAIR_RELATIONS[t][0]: f"{t[0]}-{t[1]}" for t in KEPT_TYPES}
    stats["gold_not_in_pairs"] = missed["gold_label"].map(label_to_type).value_counts()
    stats["gold_not_in_pairs"] = stats["gold_not_in_pairs"].fillna(0).astype(int)
    stats.loc["total"] = stats.sum(numeric_only=True)
    stats.loc["total", "docs"] = pairs["case_id"].nunique()
    stats.loc["total", "pct_positive"] = round(100 * (pairs["gold_label"] != NONE_LABEL).mean(), 1)
    stats["note"] = [PARTIAL_GOLD.get(t, "") for t in stats.index]
    return stats.reset_index().rename_axis(None, axis=1)


def main() -> None:
    download()
    pairs, missed = build_pairs()
    print(f"{pairs['case_id'].nunique()} documentos, {len(pairs)} pares no MACCROBAT inteiro")

    if len(pairs) > MAX_PAIRS:
        chosen = sample_documents(pairs)
        pairs = pairs[pairs["case_id"].isin(chosen)]
        missed = missed[missed["case_id"].isin(chosen)]
        print(f"sorteados {len(chosen)} documentos (seed {SEED}): {len(pairs)} pares")
    pairs = pairs.reset_index(drop=True)
    pairs.insert(0, "pair_id", [f"m{i}" for i in range(len(pairs))])

    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(DATA_INTERIM / "maccrobat_pairs.csv", index=False)
    stats = stats_table(pairs, missed)
    stats.to_csv(DATA_PROCESSED / "maccrobat_stats.csv", index=False)
    print(stats.drop(columns="note").to_string(index=False))
    print("documentos sorteados (case_id):", " ".join(sorted(pairs["case_id"].unique())))


if __name__ == "__main__":
    main()
