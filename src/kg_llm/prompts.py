"""Prompts de rotulagem de relações para o LLM professor (zero-shot e few-shot).

Um prompt rotula um lote de pares. Cada item traz o id do par, o tipo do par,
a sentença com as entidades marcadas como na planilha de anotação do P2
([E1 ...] e [E2 ...]) e os rótulos permitidos para aquele tipo (+ NONE). O
modelo devolve uma lista JSON de {"id", "label"}.

As definições seguem o guia de anotação do P2
(../NLP-Projeto2/data/annotation/GUIA-ANOTACAO.md), para que os rótulos do LLM
signifiquem o mesmo que os do P2: vale o que a frase afirma sobre o paciente,
não o que é verdade em medicina. Os exemplos do guia vêm dos pares de teste,
por isso não entram aqui.

O few-shot acrescenta exemplos curtos tirados só dos pares de TREINO do P2
(pairs_train.csv), escolhidos à mão por serem óbvios (pair_id no comentário).
Nada vem de pairs_test.csv nem da planilha de anotação.
"""

from __future__ import annotations

import json

from kg_ml.annotation_sample import mark_sentence  # mesma marcação da planilha do P2

from kg_llm.config import NONE_LABEL, PAIR_RELATIONS

INSTRUCTIONS = """You label relations between two entities in sentences from clinical case reports.
In each sentence the two entities are marked as [E1 ...] and [E2 ...]. Entity types were assigned
by an automatic dictionary-based tagger and may be wrong.

The question is always: does the sentence state this relation between E1 and E2 for this patient?
Judge only what the text says, not what is medically true or plausible.

Labels (direction E1 -> E2):
- TREATED_BY (diagnosis -> treatment): the treatment was given (or indicated) for that diagnosis.
- SUPPORTS (symptom -> diagnosis): the symptom is a manifestation of, or evidence for, the diagnosis.
- LOCATED_IN (diagnosis -> anatomical_site): the diagnosis is located in that body site.
- TARGETS (treatment -> anatomical_site): the treatment is applied to that body site.
- PERFORMED_ON (exam -> anatomical_site): the exam was performed on that body site.
- CONFIRMS (exam -> diagnosis/symptom): the exam confirms the finding or is compatible with it
  ("confirmed", "consistent with", "diagnosed by").
- REVEALS (exam -> diagnosis/symptom): the exam showed the finding ("showed", "revealed").
- EXCLUDES (exam -> diagnosis/symptom): the exam ruled the finding out ("no evidence of", "did not show").
- NONE: none of the above.

Rules for doubtful cases:
- Tagger error: if an entity does not have its stated type (e.g. a drug tagged as an exam), answer NONE.
  The relation cannot be right if the entity is wrong.
- An exam that was only planned or hypothetical ("was recommended", "to exclude"): NONE.
- If the same word appears more than once, only the marked mention counts.
- Lists of exams or diagnoses ("negative for A, B and C"): items of the same list are not related
  to each other (NONE).
- Transfer to the intensive care unit because of the disease counts as TREATED_BY.
- Each item lists its allowed labels; answer with exactly one of them."""

OUTPUT = """Answer with a JSON list with one object per item, in the same order:
[{"id": "<item id>", "label": "<one of the allowed labels>"}]"""

# Exemplos do few-shot: (pair_id no pairs_train.csv do P2, pair_type, E1, E2, sentença marcada, rótulo)
EXAMPLES = [
    ("p27223", "diagnosis-treatment", "meningitis", "cefotaxime",
     "Urgent treatment for bacterial [E1 meningitis] was initiated with intravenous [E2 cefotaxime] and dexamethasone.",
     "TREATED_BY"),
    ("p31659", "diagnosis-treatment", "anemia", "cisplatin",
     "Due to [E1 anemia] and thrombocytopenia, [E2 cisplatin] infusion was discontinued in the second cycle.",
     "NONE"),
    ("p9966", "symptom-diagnosis", "Dyspnea", "pneumonia",
     "[E1 Dyspnea] due to [E2 pneumonia] was treated successfully.",
     "SUPPORTS"),
    ("p692", "symptom-diagnosis", "fever", "malaria",
     "Tests for [E2 malaria], dengue [E1 fever], and chikungunya were negative.",
     "NONE"),
    ("p15694", "diagnosis-anatomical_site", "adenocarcinoma", "pancreas",
     "Preoperatively, it was diagnosed as an [E1 adenocarcinoma] of the [E2 pancreas].",
     "LOCATED_IN"),
    ("p10901", "diagnosis-anatomical_site", "lymphoma", "brain",
     "An MRI of the [E2 brain] showed no signs of [E1 lymphoma].",
     "NONE"),
    ("p20762", "treatment-anatomical_site", "drainage", "groin",
     "An incision and [E1 drainage] of the right [E2 groin] were performed in the operating room.",
     "TARGETS"),
    ("p14069", "treatment-anatomical_site", "creatinine", "serum",  # erro do NER: creatinina não é tratamento
     "Laboratory findings including [E2 serum] [E1 creatinine] phosphokinase were within normal limits.",
     "NONE"),
    ("p35755", "exam-anatomical_site", "tomography", "neck",
     "Computed [E1 tomography] of the [E2 neck] showed multiple prominent bilateral deep cervical lymph nodes.",
     "PERFORMED_ON"),
    ("p12979", "exam-anatomical_site", "biopsy", "skin",
     "After the right breast [E2 skin] [E1 biopsy], pathology results showed IBC [Figure 2].",
     "PERFORMED_ON"),
    ("p7732", "exam-anatomical_site", "electrocardiography", "kidney",
     "Urinalysis, [E1 electrocardiography], and liver and [E2 kidney] function analyses were unremarkable.",
     "NONE"),
    ("p24856", "exam-diagnosis", "Gastroscopy", "gastritis",
     "[E1 Gastroscopy] revealed chronic [E2 gastritis].",
     "REVEALS"),
    ("p16792", "exam-diagnosis", "Biopsy", "keratosis",
     "[E1 Biopsy] of the hyperpigmented area was benign, consistent with seborrheic [E2 keratosis].",
     "CONFIRMS"),
    ("p27275", "exam-diagnosis", "tomography", "sarcoidosis",
     "Positron emission [E1 tomography] excluded cardiac [E2 sarcoidosis].",
     "EXCLUDES"),
    ("p32026", "exam-diagnosis", "biopsy", "melanoma",  # exame só para descartar: hipotético
     "An excisional [E1 biopsy] was performed to rule out incipient [E2 melanoma].",
     "NONE"),
    ("p33854", "exam-symptom", "Neurologic examination", "hemiparesis",
     "[E1 Neurologic examination] showed neck rigidity and right sided [E2 hemiparesis].",
     "REVEALS"),
    ("p5809", "exam-symptom", "Tomography", "inflammation",
     "Computed [E1 Tomography] (CT) scan of the temporal bone was unremarkable, with no evidence of [E2 inflammation].",
     "EXCLUDES"),
    ("p21856", "exam-symptom", "Aripiprazole", "akathisia",  # erro do NER: remédio marcado como exame
     "[E1 Aripiprazole] 1.5-3 mg was started as augmentation but immediately discontinued due to [E2 akathisia].",
     "NONE"),
]


def allowed_labels(pair_type: str) -> list[str]:
    e1_type, e2_type = pair_type.split("-")
    return PAIR_RELATIONS[(e1_type, e2_type)] + [NONE_LABEL]


def item_json(item_id, pair_type, e1, e2, sentence) -> dict:
    e1_type, e2_type = pair_type.split("-")
    return {
        "id": item_id,
        "pair_type": pair_type,
        "E1": f"{e1} ({e1_type})",
        "E2": f"{e2} ({e2_type})",
        "sentence": sentence,
        "allowed": allowed_labels(pair_type),
    }


def examples_text() -> str:
    lines = []
    for i, (pair_id, pair_type, e1, e2, sentence, label) in enumerate(EXAMPLES, start=1):
        item = item_json(f"ex{i}", pair_type, e1, e2, sentence)
        lines.append(json.dumps(item, ensure_ascii=False) + "\n-> " + json.dumps({"id": f"ex{i}", "label": label}))
    return "\n".join(lines)


def build_prompt(batch, mode: str) -> str:
    """batch = DataFrame no formato "pares" do P2; mode = "zero" ou "few"."""
    parts = [INSTRUCTIONS]
    if mode == "few":
        parts.append("Examples (each item followed by its answer):\n" + examples_text())
    items = [
        json.dumps(item_json(r.pair_id, r.pair_type, r.e1_text, r.e2_text, mark_sentence(r)), ensure_ascii=False)
        for r in batch.itertuples()
    ]
    parts.append(f"Items to label ({len(items)}):\n" + "\n".join(items))
    parts.append(OUTPUT)
    return "\n\n".join(parts)
