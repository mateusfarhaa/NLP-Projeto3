"""Caminhos e constantes do Projeto 3.

O P3 reaproveita os artefatos do Projeto 2 (pares candidatos, gazetteers,
modelo de Regressão Logística) e usa o código do P1 e do P2 como biblioteca,
sem alterar nada neles. Por padrão eles ficam em ../NLP-Projeto1 e
../NLP-Projeto2; dá pra trocar com as variáveis de ambiente P1_DIR e P2_DIR.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

P1_DIR = Path(os.environ.get("P1_DIR", ROOT.parent / "NLP-Projeto1")).resolve()
P2_DIR = Path(os.environ.get("P2_DIR", ROOT.parent / "NLP-Projeto2")).resolve()
for path in (P1_DIR / "src", P2_DIR / "src"):
    if str(path) not in sys.path:
        sys.path.append(str(path))

DATA_RAW = ROOT / "data" / "raw"
DATA_EXTERNAL = ROOT / "data" / "external"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
IMAGES = ROOT / "assets" / "images"

# Artefatos do Projeto 2 que usamos como entrada.
P2_TRAIN_PAIRS = P2_DIR / "data" / "interim" / "pairs_train.csv"            # 39.596 pares dos 4.000 casos
P2_TRAIN_LABELED = P2_DIR / "data" / "interim" / "pairs_train_labeled.csv"  # + rótulos fracos do P2
P2_TEST_PAIRS = P2_DIR / "data" / "interim" / "pairs_test.csv"              # 636 pares dos 56 casos do P1
P2_SILVER = P2_DIR / "data" / "annotation" / "test_pairs_to_annotate.csv"   # 209 pares revisados no P2
P2_SAMPLE_CASES = P2_DIR / "data" / "raw" / "sample_cases.csv"              # os 4.000 casos de treino
P2_MODEL = P2_DIR / "data" / "processed" / "relation_model.joblib"
P1_CASES = P1_DIR / "data" / "raw" / "multicare" / "cases.csv"              # os 56 casos do P1
P1_METADATA = P1_DIR / "data" / "raw" / "multicare" / "metadata.csv"

# Relações possíveis por tipo de par (as mesmas do P2).
NONE_LABEL = "NONE"
PAIR_RELATIONS = {
    ("diagnosis", "treatment"): ["TREATED_BY"],
    ("symptom", "diagnosis"): ["SUPPORTS"],
    ("diagnosis", "anatomical_site"): ["LOCATED_IN"],
    ("treatment", "anatomical_site"): ["TARGETS"],
    ("exam", "anatomical_site"): ["PERFORMED_ON"],
    ("exam", "diagnosis"): ["CONFIRMS", "EXCLUDES", "REVEALS"],
    ("exam", "symptom"): ["CONFIRMS", "EXCLUDES", "REVEALS"],
}
RELATIONS = ["TREATED_BY", "SUPPORTS", "LOCATED_IN", "TARGETS", "PERFORMED_ON", "CONFIRMS", "EXCLUDES", "REVEALS"]
LABELS = RELATIONS + [NONE_LABEL]

# Os seis sistemas comparados (nome da coluna nos arquivos de predição).
SYSTEMS = ["p1_rules", "p2_logreg", "llm_zero", "llm_few", "logreg_llm", "biomedbert"]

# LLM professor (cota gratuita do Google AI Studio). A chave fica em .env.
LLM_MODEL = "gemini-3.5-flash-lite"
LLM_BATCH_SIZE = 40
LLM_TRAIN_SIZE = 5000
SEED = 42

BIOMEDBERT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
