# Código do Projeto 3

Pacote `kg_llm`. Ele usa o código do [Projeto 1](https://github.com/jrsbr/NLP-Projeto1) (`kg_extraction`: sentenças, NER, gatilhos) e do [Projeto 2](https://github.com/lucas-lembo/NLP-Projeto2) (`kg_ml`: pares candidatos, atributos, modelo) como biblioteca, sem alterar nada neles. Também lê artefatos do P2 (pares de treino e teste, modelo salvo, planilha silver).

Por padrão os dois ficam clonados **ao lado** deste repositório, em `../NLP-Projeto1` e `../NLP-Projeto2`. Para outro local, use as variáveis `P1_DIR` e `P2_DIR`. O `import kg_llm.config` já põe `P1/src` e `P2/src` no `sys.path`.

## Instalação

```bash
git clone https://github.com/jrsbr/NLP-Projeto1.git
git clone https://github.com/lucas-lembo/NLP-Projeto2.git
git clone https://github.com/mateusfarhaa/NLP-Projeto3-V2.git
cd NLP-Projeto3-V2
uv venv --python 3.12 .venv              # ou: python3.12 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt   # ou: .venv/bin/pip install -r requirements.txt
```

O `scikit-learn` fica preso em 1.6.1, a versão com que o modelo do P2 foi salvo. `torch` e `transformers` só são necessários para o BiomedBERT (`train_bert.py` e `predict.py`).

## Chave do Gemini

As respostas do LLM já estão no cache (`data/interim/llm_cache/`), então **rodar o pipeline de novo não chama a API e não precisa de chave**. Ela só é necessária para prompts ou dados novos. Crie uma chave gratuita no [Google AI Studio](https://aistudio.google.com/) e grave no arquivo `.env` da raiz:

```bash
echo "GEMINI_API_KEY=<sua chave>" > .env
```

O `.env` está no `.gitignore` e **nunca deve ser commitado**. O `llm.py` lê a chave em tempo de execução e a manda só no cabeçalho `x-goog-api-key`, nunca na URL nem em prints. O limite de taxa padrão é 12 chamadas por minuto (variável `LLM_RPM`).

## PrimeKG: download manual

O Harvard Dataverse devolve 403 para o cliente `requests` do Python. Se o `primekg.py` falhar no download, baixe os dois arquivos com `curl` (~395 MB) e rode de novo. O `run_all.sh` já faz isso quando os arquivos não existem.

```bash
mkdir -p data/external/primekg
curl -L -o data/external/primekg/nodes.csv 'https://dataverse.harvard.edu/api/access/datafile/6180617?format=original'
curl -L -o data/external/primekg/edges.csv 'https://dataverse.harvard.edu/api/access/datafile/6180616'
```

## Como rodar

```bash
bash pipelines/workflows/run_all.sh        # tudo, na ordem
PYTHONPATH=src .venv/bin/python -m kg_llm.<módulo>   # ou um módulo por vez
```

Do zero, com o cache do LLM, leva cerca de 30 minutos: downloads (~5 min, mais o BiomedBERT base do Hugging Face), BiomedBERT (~16 min na GPU de um Mac M2 Pro; bem mais em CPU), predições (~4 min) e o resto em segundos ou poucos minutos. Sem o cache, somam-se cerca de 1 h 15 min de chamadas ao Gemini (~387 requisições, dentro da cota gratuita). A execução completa medida foi de ~1,7 h.

## Módulos (na ordem do pipeline)

| Passo | Módulo | O que faz | Saída principal |
|---|---|---|---|
| 1 | `diagnosis_data.py` | baixa MultiCaRe (cases + metadata) e MeSH 2025; sorteia os 200 casos do modo diagnóstico e roda o NER do P1 neles | `data/interim/diag_{cases,pairs,entities}.csv`, `mesh_tree.csv` |
| 2 | `primekg.py` | baixa o PrimeKG e mapeia indicações e fenótipos para nomes MeSH | `data/interim/primekg_pairs.csv` |
| 3 | `maccrobat.py` | baixa o MACCROBAT2020 e monta os pares com gabarito humano (leitura do BRAT em `maccrobat_brat.py`) | `data/interim/maccrobat_pairs.csv`, `data/processed/maccrobat_stats.csv` |
| 4 | `sample_train.py` | sorteia 5.000 pares de treino do P2, estratificados por tipo de par | `data/interim/train_subset.csv` |
| 5 | `label_pairs.py` | LLM professor (Gemini) rotula um conjunto de pares, zero-shot ou few-shot (prompts em `prompts.py`, chamada e cache em `llm.py`); roda 5 vezes | `data/interim/llm_labels/<nome>_<modo>.csv` |
| 6 | `train_logreg.py` | estudante 1: LogReg do P2 com os rótulos do LLM; controle `p2_logreg_5k`; concordância com o professor | `data/processed/logreg_llm.joblib`, `models/p2_logreg_5k.joblib` |
| 7 | `train_bert.py` | estudante 2: fine-tuning do BiomedBERT com os rótulos do LLM e *entity markers* | `models/biomedbert_student/` |
| 8 | `predict.py` | predições dos seis sistemas (+ controle) em MACCROBAT, teste do MultiCaRe, treino inteiro e casos de diagnóstico | `data/processed/predictions/<conjunto>.csv` |
| 9 | `evaluate.py` | P/R/F1 com IC por bootstrap, por tipo de par, kappa, negação, matrizes de confusão; combinação `p2_and_llm` | `data/processed/relation_*.csv`, `assets/images/relation_*.png` |
| 10 | `build_graph.py` | grafo agregado dos casos de treino, um por sistema, e concordância com o PrimeKG | `data/processed/graph/kg_<sistema>.csv`, `nodes.csv`, `graph_summary.csv` |
| 11 | `diagnosis.py` | modo diagnóstico pelos grafos (regra idf · n_cases / √n) e linhas de base | `data/processed/diagnosis/{rankings,metrics}.csv`, `diagnosis_hits.png` |
| 12 | `diagnosis_llm.py` | modo diagnóstico com o Gemini: sozinho, reordenando o grafo e com o grafo como dica | acrescenta aos mesmos `rankings.csv` e `metrics.csv` |
| 13 | `build_app.py` | explorador clínico (template `app_template.html`) | `assets/app/index.html` |
| 14 | `build_viewer.py` | comparador P1 × P2 × P3 dos 56 casos (template `viewer_template.html`) | `assets/graph_viewer/index.html` |
| — | `figures_docs.py` | desenho do modelo lógico do README | `assets/images/modelo-logico-grafos.png` |

`config.py` guarda caminhos, rótulos, os nomes dos sistemas e o modelo do LLM; não precisa ser editado.

As 5 rodadas do `label_pairs.py`:

| `--name` | `--pairs` | `--mode` | Pares | Para quê |
|---|---|---|---:|---|
| `train` | `data/interim/train_subset.csv` | `few` | 5.000 | rótulos de treino dos estudantes |
| `multicare_test` | `../NLP-Projeto2/data/interim/pairs_test.csv` | `zero`, `few` | 636 | sistemas `llm_zero`/`llm_few` no silver e no comparador |
| `maccrobat` | `data/interim/maccrobat_pairs.csv` | `zero`, `few` | 1.993 | sistemas `llm_zero`/`llm_few` no gabarito humano |

## Dados que ficam fora do git

- `data/external/` (MultiCaRe, MeSH, PrimeKG, MACCROBAT; ~600 MB): recriado pelos passos 1–3.
- `models/` (BiomedBERT ajustado, ~420 MB, e o controle `p2_logreg_5k`): recriado pelos passos 6–7. O notebook de demonstração não precisa deles, porque usa as predições já salvas.
- `.env` (chave do Gemini).
