#!/usr/bin/env bash
# Roda o pipeline inteiro do Projeto 3, na ordem dos passos.
# Uso (da raiz do repositório): bash pipelines/workflows/run_all.sh
# O código do P1 e do P2 precisa estar em ../NLP-Projeto1 e ../NLP-Projeto2 (ou em $P1_DIR e $P2_DIR).
# Com o cache do LLM (data/interim/llm_cache/) nenhuma chamada ao Gemini é feita e a chave não é necessária.
# Sem o cache, a chave vem de GEMINI_API_KEY ou do arquivo .env (nunca commitado).
set -e
export PYTHONPATH=src
PYTHON="${PYTHON:-.venv/bin/python}"   # outro interpretador: PYTHON=python3 bash pipelines/workflows/run_all.sh
P2_DIR="${P2_DIR:-../NLP-Projeto2}"

# PrimeKG: o Dataverse recusa o cliente requests do Python (403), então baixamos com curl
PRIMEKG=data/external/primekg
DATAVERSE=https://dataverse.harvard.edu/api/access/datafile
mkdir -p "$PRIMEKG"
[ -s "$PRIMEKG/nodes.csv" ] || curl -L -o "$PRIMEKG/nodes.csv" "$DATAVERSE/6180617?format=original"
[ -s "$PRIMEKG/edges.csv" ] || curl -L -o "$PRIMEKG/edges.csv" "$DATAVERSE/6180616"

"$PYTHON" -m kg_llm.diagnosis_data      # 1: MultiCaRe + MeSH, 200 casos do modo diagnóstico, NER do P1
"$PYTHON" -m kg_llm.primekg             # 2: PrimeKG mapeado para nomes MeSH
"$PYTHON" -m kg_llm.maccrobat           # 3: pares do MACCROBAT com gabarito humano
"$PYTHON" -m kg_llm.sample_train        # 4: 5.000 pares de treino para o professor

# 5: LLM professor (Gemini), lotes de 40 pares
"$PYTHON" -m kg_llm.label_pairs --pairs data/interim/train_subset.csv --mode few --name train
"$PYTHON" -m kg_llm.label_pairs --pairs "$P2_DIR/data/interim/pairs_test.csv" --mode zero --name multicare_test
"$PYTHON" -m kg_llm.label_pairs --pairs "$P2_DIR/data/interim/pairs_test.csv" --mode few --name multicare_test
"$PYTHON" -m kg_llm.label_pairs --pairs data/interim/maccrobat_pairs.csv --mode zero --name maccrobat
"$PYTHON" -m kg_llm.label_pairs --pairs data/interim/maccrobat_pairs.csv --mode few --name maccrobat

"$PYTHON" -m kg_llm.train_logreg        # 6: estudante 1 (LogReg do P2) + controle p2_logreg_5k
"$PYTHON" -m kg_llm.train_bert          # 7: estudante 2 (BiomedBERT), ~16 min na GPU do Mac
"$PYTHON" -m kg_llm.predict             # 8: predições dos seis sistemas em todos os conjuntos
"$PYTHON" -m kg_llm.evaluate            # 9: métricas de relação + figuras
"$PYTHON" -m kg_llm.build_graph         # 10: grafo agregado por sistema + PrimeKG
"$PYTHON" -m kg_llm.diagnosis           # 11: modo diagnóstico pelos grafos
"$PYTHON" -m kg_llm.diagnosis_llm       # 12: modo diagnóstico com o LLM (sozinho, reordena, dica)
"$PYTHON" -m kg_llm.build_app           # 13: explorador clínico (assets/app/index.html)
"$PYTHON" -m kg_llm.build_viewer        # 14: comparador P1 × P2 × P3 (assets/graph_viewer/index.html)
"$PYTHON" -m kg_llm.figures_docs        # modelo lógico do README
