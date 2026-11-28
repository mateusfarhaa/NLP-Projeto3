# Projeto `LLM como Professor: Extração de Relações Clínicas e Modo Diagnóstico`
# Project `LLM as Teacher: Clinical Relation Extraction and Diagnosis Mode`

| Nome | RA |
|---|---|
| Mateus Farha | 252678 |
| Lucas Lembo | 254467 |
| Gustavo Rodrigues | 238183 |
| Gabriela Coppo | 167163 |
| João Azeredo | 288818 |

## Slides

[Apresentação (PDF)](assets/slides/apresentacao.pdf) (15 min, com demonstração ao vivo)

## Demonstração Executável

[Notebook de demonstração](pipelines/notebooks/demo.ipynb) ([abrir no Colab](https://colab.research.google.com/github/mateusfarhaa/NLP-Projeto3-V2/blob/main/pipelines/notebooks/demo.ipynb))

O notebook roda em cerca de um minuto, **sem chave do Gemini e sem os pesos do BiomedBERT**. Ele clona este repositório e os dos Projetos 1 e 2 (cujo código é importado) e usa os resultados já calculados. Ele mostra:

- as métricas dos seis sistemas de relação e a cadeia "uma mudança por vez";
- por que o LLM perde no gabarito humano (distância entre as entidades e negação);
- o prompt exato enviado ao LLM professor e a resposta dele, lida do cache;
- o estudante LogReg classificando pares de teste e frases digitadas;
- o grafo agregado, a conferência com o PrimeKG e o ranking do modo diagnóstico para um caso de teste.

### Aplicação: explorador clínico

[Explorador clínico](assets/app/index.html) ([abrir no navegador](https://htmlpreview.github.io/?https://github.com/mateusfarhaa/NLP-Projeto3-V2/blob/main/assets/app/index.html)): página HTML única (Cytoscape.js, dados embutidos) que usa o grafo de conhecimento de duas formas:

- **Por diagnóstico:** escolhe-se uma doença e um dos grafos (P1, P2, P3-LogReg, P3-BiomedBERT) e aparecem os exames, tratamentos, sintomas e sítios ligados a ela, com nº de casos, confiança, frase de evidência e selo do PrimeKG.
- **Modo diagnóstico:** escolhe-se um dos 200 casos de teste. Os diagnósticos ficam escondidos, cada método propõe 5 doenças a partir dos achados, e o botão "Revelar diagnóstico" mostra o gabarito e marca os acertos.

### Comparador P1 × P2 × P3

[Comparador de grafos](assets/graph_viewer/index.html) ([abrir no navegador](https://htmlpreview.github.io/?https://github.com/mateusfarhaa/NLP-Projeto3-V2/blob/main/assets/graph_viewer/index.html)): a evolução do visualizador do P2. Mostra o grafo de cada um dos 56 casos do P1 em cinco sistemas (regras do P1, LogReg do P2, LLM professor e os dois estudantes), lado a lado ou no modo diferença.

Os links do Colab e do htmlpreview só funcionam com o repositório público. Localmente, basta abrir os arquivos `index.html` no navegador.

## Metodologia

O [Projeto 1](https://github.com/jrsbr/NLP-Projeto1) extraía o grafo com regras: NER por dicionário (MeSH) e relações por coocorrência na frase. O [Projeto 2](https://github.com/lucas-lembo/NLP-Projeto2) manteve o NER e trocou as regras de relação por uma Regressão Logística de N-gramas, treinada com **rótulos fracos**: 7 funções de regra que votam no rótulo de cada par. Ao fim do P2 tínhamos medido estes pontos fracos:

| Ponto fraco do P2 | Número |
|---|---|
| Precisão das relações | 0,42 (F1 0,51 contra 0,47 do P1) |
| Pares sem relação que viraram aresta | 62 de 134 |
| `PERFORMED_ON` (exame → local) | recall 0,21: os rótulos fracos só marcavam exame e local colados (*"abdominal CT"*) |
| Polaridade do exame | `CONFIRMS` e `EXCLUDES` confundidos com `REVEALS` |
| Gabarito de teste (210 pares) | rótulo final igual à pré-anotação de um LLM em 210 de 210 pares |

O problema não era só o modelo: os rótulos de treino vinham de regras e herdavam os pontos cegos delas. A ideia do P3 é trocar o rotulador. Um **LLM professor** (Gemini) lê a frase e rotula os pares; dois **estudantes** aprendem com esses rótulos e levam o resultado para os 39.596 pares do treino, de graça e em minutos. O LLM também é testado como extrator direto e no modo diagnóstico, sozinho e combinado com o grafo.

```mermaid
flowchart LR
    A[MultiCaRe<br/>4.000 casos] --> B[Sentenças + NER do P1<br/>pares candidatos do P2]
    B --> C[5.000 pares<br/>sorteados]
    C --> D[LLM professor<br/>Gemini few-shot]
    D --> E[Estudante 1<br/>LogReg do P2]
    D --> F[Estudante 2<br/>BiomedBERT]
    E --> G[Predições nos<br/>39.596 pares]
    F --> G
    G --> H[Grafo agregado<br/>um por sistema]
    P[PrimeKG] --> H
    H --> I[Modo diagnóstico<br/>200 casos novos]
    M[MeSH + major_mesh_terms<br/>da NLM] --> I
    MC[MACCROBAT<br/>gabarito humano] --> V[Avaliação das relações<br/>6 sistemas]
    D --> V
    E --> V
    F --> V
    H --> APP[Explorador clínico<br/>+ comparador]
    I --> APP
```

O código do P1 e do P2 é importado como biblioteca, sem alteração. O pipeline do P3 está em [`src/kg_llm/`](src/kg_llm/), com [instruções de execução](src/README.md) e um [script que roda tudo em ordem](pipelines/workflows/run_all.sh).

### 1. Pares candidatos (reaproveitados do P2)

Não refizemos o NER nem os pares. Usamos os do P2: todo par de entidades na mesma sentença cujos tipos podem se relacionar, com no máximo 30 tokens entre elas. São **39.596 pares de treino** (4.000 casos do MultiCaRe) e **636 pares de teste** (os 56 casos do P1). As relações possíveis também são as mesmas:

| Par (origem → destino) | Relações possíveis |
|---|---|
| `diagnosis` → `treatment` | `TREATED_BY` |
| `symptom` → `diagnosis` | `SUPPORTS` |
| `diagnosis` → `anatomical_site` | `LOCATED_IN` |
| `treatment` → `anatomical_site` | `TARGETS` |
| `exam` → `anatomical_site` | `PERFORMED_ON` |
| `exam` → `diagnosis` / `symptom` | `CONFIRMS`, `EXCLUDES`, `REVEALS` |

Todo par também pode receber `NONE`. Toda predição, de qualquer sistema, é restrita aos rótulos permitidos para o tipo do par.

### 2. LLM professor

O professor é o **Gemini 3.5 Flash-Lite** (`gemini-3.5-flash-lite`, cota gratuita do Google AI Studio), com temperatura 0 e resposta em JSON. Sorteamos **5.000 pares de treino**, estratificados por tipo de par (mínimo de 400 por tipo), e mandamos ao modelo **40 pares por chamada** ([`sample_train.py`](src/kg_llm/sample_train.py), [`label_pairs.py`](src/kg_llm/label_pairs.py)).

O prompt ([`prompts.py`](src/kg_llm/prompts.py)) traz as definições do [guia de anotação do P2](https://github.com/lucas-lembo/NLP-Projeto2/blob/main/data/annotation/GUIA-ANOTACAO.md), para os rótulos significarem a mesma coisa nos dois projetos. O critério central é:

> *The question is always: does the sentence state this relation between E1 and E2 for this patient? Judge only what the text says, not what is medically true or plausible.*

Cada par vira um item com a sentença marcada como na planilha de anotação do P2 e os rótulos permitidos:

~~~json
{"id": "p27223", "pair_type": "diagnosis-treatment", "E1": "meningitis (diagnosis)", "E2": "cefotaxime (treatment)",
 "sentence": "Urgent treatment for bacterial [E1 meningitis] was initiated with intravenous [E2 cefotaxime] and dexamethasone.",
 "allowed": ["TREATED_BY", "NONE"]}
-> {"id": "p27223", "label": "TREATED_BY"}
~~~

Há duas versões do prompt. O **zero-shot** tem só as definições e as regras para casos duvidosos (erro do NER → `NONE`; exame só planejado → `NONE`; itens de uma mesma lista não se relacionam). O **few-shot** acrescenta 18 exemplos como o acima, escolhidos à mão entre os pares de **treino** do P2, nunca do teste. O professor de treino é o few-shot.

Os rótulos dos 5.000 pares ficaram assim: `NONE` 2.273, `PERFORMED_ON` 1.116, `LOCATED_IN` 507, `REVEALS` 344, `TARGETS` 258, `TREATED_BY` 233, `SUPPORTS` 123, `EXCLUDES` 90 e `CONFIRMS` 56. Só 7 respostas vieram inválidas ou faltando e viraram `NONE`. Nos 2.855 pares em que o P2 também tinha rótulo fraco, os dois concordam em 56,6% (kappa 0,37). A maior diferença está no ponto cego do P2: onde ele dizia `NONE`, o LLM disse `PERFORMED_ON` 459 vezes.

Toda resposta fica em cache ([`llm.py`](src/kg_llm/llm.py)): `data/interim/llm_cache/<nome>.jsonl`, com a chave `sha1(modelo + prompt)`. Rodar de novo não chama a API.

### 3. Dois estudantes

Os dois estudantes usam os mesmos 5.000 pares e os mesmos rótulos do professor:

- **Estudante 1, `logreg_llm`** ([`train_logreg.py`](src/kg_llm/train_logreg.py)): exatamente o melhor modelo do P2 (TF-IDF de uni+bigramas do trecho entre as entidades, contexto, tipo do par, ordem e distância; Regressão Logística com `class_weight="balanced"`). Só o rótulo de treino muda.
- **Estudante 2, `biomedbert`** ([`train_bert.py`](src/kg_llm/train_bert.py)): o [BiomedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext), um BERT pré-treinado em textos do PubMed, ajustado (fine-tuning) para a tarefa. Ele lê a frase inteira, com as entidades marcadas por tokens especiais (*entity markers*), e recebe o tipo do par como primeiro segmento:

~~~python
tokenizer.add_special_tokens({"additional_special_tokens": ["[E1]", "[/E1]", "[E2]", "[/E2]"]})
text = text[:start] + f"[{tag}] " + text[start:end] + f" [/{tag}]" + text[end:]   # marca E1 e E2
tokenizer(types, texts, truncation="only_second", max_length=128)               # 1º segmento: "diagnosis - treatment"
~~~

O BiomedBERT treinou 3 épocas (AdamW, lr 2e-5, lote 16) em 90% dos pares, na GPU de um Mac M2 Pro (15,6 min). Os 10% restantes (500 pares) medem quanto cada estudante imita o professor:

| Estudante | Acurácia contra o professor | Kappa |
|---|---:|---:|
| `logreg_llm` | 0,688 | 0,619 |
| `biomedbert` | 0,784 | 0,706 |

### 4. Seis sistemas, uma mudança por vez

Comparamos seis sistemas nos mesmos pares e com a mesma métrica do P2 (acerto = rótulo exato; `NONE` nunca conta como acerto). A ordem foi pensada para que **cada passo mude uma coisa só**, e assim dê para atribuir cada diferença a uma causa:

| Sistema | O que é | O que muda em relação ao anterior |
|---|---|---|
| `p1_rules` | regras do P1 (coocorrência + gatilhos) | linha de base |
| `p2_logreg` | LogReg do P2, rótulos fracos, 22,7 mil pares | o classificador |
| `p2_logreg_5k` (controle) | o mesmo modelo, rótulos fracos, nos 5.000 pares sorteados (2.855 sem abstenção) | **tamanho do treino** |
| `llm_zero` | Gemini só com as definições | o LLM como extrator direto |
| `llm_few` | Gemini com 18 exemplos | **exemplos no prompt** |
| `logreg_llm` | LogReg do P2 treinada com os rótulos do `llm_few` | **o rótulo** (contra o controle) |
| `biomedbert` | BiomedBERT treinado com os mesmos rótulos | **o modelo** |

Depois de ver os resultados, acrescentamos uma combinação de dois sistemas que já existiam ([`evaluate.py`](src/kg_llm/evaluate.py)). Ela só cria relação quando o P2 e o LLM concordam que há relação, com o rótulo do LLM:

~~~python
both = (df["p2_logreg"] != NONE_LABEL) & (df["llm_few"] != NONE_LABEL)
df["p2_and_llm"] = np.where(both, df["llm_few"], NONE_LABEL)
~~~

Como essa regra foi escolhida olhando o gabarito (*post-hoc*), o ganho dela é otimista.

### 5. Avaliação sem anotação humana nova

Ninguém da equipe tem formação clínica, e o gabarito do P2 foi pré-anotado por um LLM. Por isso não anotamos nada à mão e usamos quatro fontes de avaliação:

| Gabarito | Quem fez | O que mede |
|---|---|---|
| [MACCROBAT2020](#fonte-de-dados-adicionais) (64 relatos, 1.993 pares, 488 relações) | anotadores humanos | `LOCATED_IN`, `PERFORMED_ON`, `TARGETS` e, em parte, `SUPPORTS`; negação |
| Silver do P2 (210 pares dos 56 casos do P1) | LLM + revisão da equipe | todas as relações, mas favorece quem "pensa" como um LLM |
| [PrimeKG](#fonte-de-dados-adicionais) | ~20 bases médicas curadas | quantas arestas `TREATED_BY` e `SUPPORTS` do grafo são relações conhecidas |
| `major_mesh_terms` do MultiCaRe | indexadores da NLM | modo diagnóstico: a doença real está entre as 5 sugeridas? |

No MACCROBAT os pares usam as **entidades do próprio gabarito**, então a nota mede só a etapa de relação, sem erros do NER ([`maccrobat.py`](src/kg_llm/maccrobat.py)). As colunas são as mesmas dos pares do P2, inclusive o que a regra do P1 diria. O F1 vem com intervalo de confiança de 95% por *bootstrap* de documentos (1.000 sorteios).

Ficam sem gabarito humano direto `TREATED_BY`, `CONFIRMS`, `REVEALS` e `EXCLUDES`. Elas só aparecem no silver e, indiretamente, no PrimeKG e no modo diagnóstico.

### 6. Grafo agregado

Cada extrator com predição nos 39.596 pares gera um grafo ([`build_graph.py`](src/kg_llm/build_graph.py)). Os pares com relação são agregados por `(tipo, rótulo) –relação→ (tipo, rótulo)` sobre os 3.482 casos de treino que têm pares. Cada aresta guarda em quantos casos aparece, a confiança média, uma frase de exemplo e se o PrimeKG a conhece ([Modelo Lógico](#modelo-lógico)). Também montamos um grafo de **coocorrência** (todo par candidato vira aresta), que serve de taxa base. Os LLMs ficam de fora porque só rotularam 5.000 pares.

O PrimeKG dá uma medida de precisão sem anotação: se as arestas `TREATED_BY` que um extrator escolhe estão no PrimeKG mais vezes do que pares quaisquer da mesma frase, ele está escolhendo relações mais "verdadeiras". Só contamos as arestas que o PrimeKG consegue julgar (as duas pontas existem nele).

### 7. Modo diagnóstico

É a aplicação e também uma avaliação extrínseca: **um grafo melhor ajuda a adivinhar o diagnóstico de um caso novo?** Sorteamos 200 casos de artigos com um caso só, fora dos 4.000 de treino e dos 56 do P1 ([`diagnosis_data.py`](src/kg_llm/diagnosis_data.py)). O gabarito são os `major_mesh_terms` do artigo que são doença (árvore C ou F03 do MeSH) e existem no dicionário do P1, em média 2,02 por caso.

Os **achados** visíveis são os rótulos de sintomas, exames e sítios anatômicos do caso. Ficam escondidos os diagnósticos, os tratamentos (quem toma levotiroxina tem hipotireoidismo) e os achados que são a própria doença do gabarito. Cada doença ligada a algum achado no grafo vira candidata, com uma única regra de pontuação, fixada antes de ver os resultados ([`diagnosis.py`](src/kg_llm/diagnosis.py)):

$$
\mathrm{score}(d) = \frac{1}{\sqrt{n(d)}} \sum_{f \in \text{achados}} \mathrm{idf}(f) \cdot w(f, d)
$$

~~~python
links["weight"] = links["relation"].map(SIGN) * links["idf"] * links["n_cases"]   # EXCLUDES conta contra
score = mine.groupby("d_label")["weight"].sum() / np.sqrt(n_cases.reindex(mine["d_label"].unique()))
~~~

`w(f, d)` é em quantos casos de treino o extrator ligou o achado à doença. O `idf` tira o peso de achados ligados a quase tudo (*"Pain"*, *"Blood"*). A raiz de `n(d)` fica no meio do caminho entre favorecer as doenças comuns (sem divisão) e as vistas uma vez só (dividindo por `n(d)` inteiro).

O LLM entra de três formas, com os mesmos achados mais idade e sexo, sem o texto e sem o id do artigo, para ele não "lembrar" do caso publicado ([`diagnosis_llm.py`](src/kg_llm/diagnosis_llm.py)):

~~~text
Patient 1: age 19 years, sex female
  symptoms: Abdominal Pain; Abscess; Pelvic Pain; Sexually Transmitted Diseases; Uterine Hemorrhage
  exams: Vital Signs
  anatomical sites: Abdomen; Abdominal Cavity; Appendix; Blood; Cecum; Cells; Fallopian Tubes; ...
~~~

| Método | O que o LLM recebe | O que devolve |
|---|---|---|
| `llm_only` | só os achados | 5 descritores MeSH |
| `llm_graph` (no estilo GraphRAG) | achados + top-10 do grafo, com as arestas que explicam cada candidato | 5 dos 10 candidatos, reordenados |
| `llm_graph_hint` | o mesmo, mas os candidatos são só dicas | 5 descritores MeSH quaisquer |

O acerto é **exato** (mesmo descritor MeSH) ou **pela árvore do MeSH** (ancestral ou descendente, sem contar as raízes de categoria como *Neoplasms*). Reportamos hit@1, hit@5 e MRR@5, com IC de 95% por bootstrap nos casos.

### Confronto com Trabalho Anterior

| Aspecto | Projeto 1 | Projeto 2 | Projeto 3 |
|---|---|---|---|
| Quem decide a relação | coocorrência + 31 gatilhos | LogReg de N-gramas | LLM professor; estudantes LogReg e BiomedBERT |
| Rótulos de treino | — | 7 funções de regra (22.758 pares) | Gemini few-shot (5.000 pares) |
| Avaliação | qualitativa | 210 pares silver | MACCROBAT (humano) + silver + PrimeKG + modo diagnóstico, com IC |
| Grafo | 56 casos | 56 casos | 56 casos (comparador) + grafo agregado de 3.482 casos de treino |
| Aplicação | — | comparador P1 × P2 | explorador clínico com modo diagnóstico + comparador de 5 sistemas |

Os números principais, nos mesmos dados para os três projetos:

| Medida | P1 regras | P2 LogReg | LLM few-shot | P3 LogReg | P3 BiomedBERT | P2 e LLM (post-hoc) |
|---|---:|---:|---:|---:|---:|---:|
| F1 no MACCROBAT (humano) | 0,397 | **0,558** | 0,501 | 0,409 | 0,425 | *0,623* |
| F1 no silver do P2 (viesado para LLM) | 0,471 | 0,513 | **0,821** | 0,561 | 0,569 | 0,748 |
| Pares com entidade negada que viram relação (gabarito: 7,6%) | 91% | 49% | 38% | 77% | 39% | 20% |
| `TREATED_BY` confirmadas no PrimeKG (coocorrência: 22,7%) | 30,3% | 26,2% | — | 23,9% | 25,6% | — |
| Modo diagnóstico, hit@5 pela árvore (coocorrência: 28,0%) | 26,5% | 24,5% | — | 26,0% | 29,5% | — |

No modo diagnóstico, o LLM sozinho chega a **58,5%**. A resposta à pergunta do enunciado ("o aprendizado a partir dos textos supera ou complementa as regras?") tem quatro partes:

- **Não supera no gabarito humano.** O melhor sistema único no MACCROBAT continua sendo o P2 (0,558 [0,52–0,60]). O LLM few-shot fica em 0,501 [0,45–0,55], e os estudantes, perto do P1. Entre os tipos de par com gabarito completo, o LLM só é o melhor sistema único em tratamento–local (0,59 contra 0,56).
- **O LLM só vence no silver**, e esse gabarito é enviesado: o rótulo final é igual à sugestão de outro LLM em 210 de 210 pares. Mesmo assim, o silver mostra algo real: o professor corrige o ponto cego do P2 em `PERFORMED_ON` (F1 0,80 contra 0,35).
- **Complementa.** P2 e LLM erram em lugares diferentes (kappa 0,33 entre eles nos 636 pares de teste). Exigir que os dois concordem dá **0,623 [0,59–0,66]** no MACCROBAT, acima de qualquer sistema único, e reduz para 20% as relações criadas em pares negados (P2: 49%; LLM: 38%). Essa regra é post-hoc e precisa ser confirmada em outro conjunto.
- **Na aplicação, o LLM sozinho vence, e o grafo não o ajudou.** Os cinco grafos empatam entre si (24–30% de hit@5), e dar o grafo ao LLM piorou o resultado dele (32–35% contra 58,5%).

O enunciado valoriza análises ousadas mesmo quando o resultado esperado não vem. Apostamos em duas hipóteses arriscadas: (1) **rótulos de LLM fazem um estudante melhor que rótulos de regra**; (2) **o grafo extraído ajuda um LLM a diagnosticar**. As duas falharam no gabarito humano e no modo diagnóstico. O que fica é saber por quê. A cadeia de sistemas mostra que a perda vem do rótulo, não do tamanho do treino nem do modelo. Os gabaritos externos mostram onde o LLM erra (distância, convenção de anotação) e onde acerta (negação). O modo diagnóstico mostra a ancoragem do LLM na lista do grafo. Os detalhes estão em [Resultados](#resultados).

## Trabalhos Estudados

- **MultiCaRe** (Nievas Offidani et al., 2025): o dataset dos três projetos. Aqui usamos também os metadados do artigo (`major_mesh_terms`) como gabarito do modo diagnóstico.
- **LLM como anotador** (Wang et al., 2021; Gilardi et al., 2023): Wang et al. mostram que rótulos gerados pelo GPT-3 reduzem o custo de anotação e servem para treinar modelos menores. Gilardi et al. mostram que o ChatGPT supera anotadores de *crowdsourcing* em várias tarefas de classificação de texto. É a base da ideia do professor. Nosso resultado é um contraponto: num domínio técnico e com gabarito humano, os rótulos do LLM foram piores que os de regra.
- **LLMs em extração biomédica** (Agrawal et al., 2022; Jimenez Gutierrez et al., 2022): o primeiro mostra LLMs extraindo informação clínica com poucos exemplos. O segundo mostra que, em NER e extração de relações biomédicas, o *in-context learning* do GPT-3 fica atrás de modelos pequenos ajustados. Nossos números no MACCROBAT vão na mesma direção.
- **Destilação de conhecimento** (Hinton et al., 2015): treinar um modelo menor para imitar um maior. Usamos a versão mais simples, só com o rótulo do professor (sem as probabilidades), porque a API devolve só o rótulo.
- **Snorkel** (Ratner et al., 2017): base dos rótulos fracos do P2. No P3, o LLM entra no lugar das funções de rotulagem, e a comparação `p2_logreg_5k` × `logreg_llm` mede essa troca.
- **PubMedBERT/BiomedBERT** (Gu et al., 2021): BERT pré-treinado do zero em textos do PubMed, com vocabulário próprio. É o estudante 2. O BERT original (Devlin et al., 2019) é a arquitetura.
- **Entity markers** (Baldini Soares et al., 2019): marcar as duas entidades com tokens especiais na entrada é uma das formas mais simples e eficazes de usar um BERT para classificar relações. Usamos `[E1] ... [/E1]` e `[E2] ... [/E2]`.
- **MACCROBAT** (Caufield et al., 2019): sistema de tipos para extração de informação de narrativas clínicas, com 200 relatos de caso anotados. É o nosso gabarito humano.
- **PrimeKG** (Chandak et al., 2023): grafo de conhecimento biomédico construído a partir de ~20 bases curadas. Usamos as indicações (doença–droga) e os fenótipos (doença–sintoma) para conferir arestas.
- **GraphRAG** (Edge et al., 2024): dar a um LLM um grafo de conhecimento extraído de textos como contexto. O método `llm_graph` segue essa ideia, numa forma simples: o LLM recebe os candidatos do grafo e as arestas que os explicam.

## Fonte de Dados Adicionais

| Fonte | Link | O que é | Papel no projeto |
|---|---|---|---|
| **MACCROBAT2020** | [figshare 9764942](https://figshare.com/articles/dataset/MACCROBAT2018/9764942) (CC BY 4.0) | 200 relatos de caso do PubMed Central com entidades, relações e negação anotadas à mão (formato BRAT) | gabarito humano das relações |
| **MeSH 2025** | [NLM](https://www.nlm.nih.gov/mesh/) (`d2025.bin`) | vocabulário médico da National Library of Medicine, com a árvore de descritores | casar diagnósticos pela árvore; mapear os nomes devolvidos pelo LLM e os nomes do PrimeKG |
| **Metadados do MultiCaRe** | [Zenodo](https://zenodo.org/records/10079369) (`metadata.parquet`) | `major_mesh_terms` de cada artigo, atribuídos pelos indexadores da NLM | gabarito do modo diagnóstico |
| **PrimeKG** | [Harvard Dataverse](https://doi.org/10.7910/DVN/IXA7BM) (`nodes.csv`, `edges.csv`) | grafo biomédico de doenças, drogas, fenótipos e genes | conferir `TREATED_BY` e `SUPPORTS`; selo "PrimeKG" na aplicação |

**MACCROBAT.** Mapeamos os tipos para os do P2 (`Disease_disorder` → diagnosis, `Sign_symptom` → symptom, `Diagnostic_procedure` → exam, `Therapeutic_procedure` e `Medication` → treatment, `Biological_structure` → anatomical_site) e as relações: `MODIFY` local–diagnóstico → `LOCATED_IN`, local–exame → `PERFORMED_ON`, local–tratamento → `TARGETS`, e `CAUSE` diagnóstico–sintoma → `SUPPORTS` ([`maccrobat_brat.py`](src/kg_llm/maccrobat_brat.py)). `CAUSE` é rara, então `SUPPORTS` tem gabarito parcial. Os tipos de par sem relação equivalente (diagnóstico–tratamento e os de exame–achado) ficaram de fora. Para caber na cota do LLM, sorteamos documentos inteiros até ~2.000 pares: 64 documentos, 1.993 pares, 488 relações (24,5% dos pares), 118 pares com entidade negada.

| Tipo de par | Documentos | Pares | Relações | % positivos |
|---|---:|---:|---:|---:|
| diagnosis–anatomical_site (`LOCATED_IN`) | 54 | 453 | 117 | 25,8 |
| exam–anatomical_site (`PERFORMED_ON`) | 63 | 940 | 260 | 27,7 |
| treatment–anatomical_site (`TARGETS`) | 44 | 349 | 99 | 28,4 |
| symptom–diagnosis (`SUPPORTS`, parcial) | 54 | 251 | 12 | 4,8 |

**MeSH e metadados do MultiCaRe.** O gabarito do modo diagnóstico são os descritores *major* do artigo que são doença (árvore C ou F03) e estão no dicionário de diagnósticos do P1. Só 125 dos 200 casos têm alguma dessas doenças entre os diagnósticos do treino. Nos outros 75, um grafo só pode acertar pela árvore (uma doença parente).

**PrimeKG.** As arestas `indication` (doença–droga) viram `TREATED_BY` e as `disease_phenotype_positive` (doença–fenótipo), `SUPPORTS` ([`primekg.py`](src/kg_llm/primekg.py)). Os nós do PrimeKG usam nomes do MONDO, DrugBank e HPO. Eles são casados com os descritores MeSH só por nome normalizado (minúsculas, sem pontuação, palavras em ordem alfabética), o que dá 3.833 pares `TREATED_BY` e 5.869 `SUPPORTS` com nomes MeSH. O Dataverse devolve 403 para o cliente `requests` do Python, então o download é feito à mão com `curl` ([instruções](src/README.md#primekg-download-manual)).

## Modelo Lógico

![Modelo Lógico de Grafos](assets/images/modelo-logico-grafos.png)

No P1 e no P2, o grafo era **por caso**: 10 tipos de nó (paciente, histórico, resultado de exame...) e 15 relações. O P3 acrescenta um grafo **agregado** sobre os casos de treino, que é o que a aplicação consulta. Nele ficam só os 5 tipos de entidade e as 8 relações entre elas. O caso vira propriedade da aresta.

- **Nós** ([`nodes.csv`](data/processed/graph/nodes.csv), 3.687 entidades): `type`, `label` (rótulo MeSH canônico do NER do P1), `mesh_ui` e `n_cases` (em quantos casos de treino a entidade aparece). Os nós são os mesmos em todos os grafos.
- **Arestas** ([`kg_<sistema>.csv`](data/processed/graph/), um arquivo por extrator): `n_cases`, `n_mentions`, `mean_score` (probabilidade média do rótulo escolhido), `example_sentence` e `example_case` (a frase de maior confiança) e `primekg` (a aresta existe no PrimeKG? só para `TREATED_BY` e `SUPPORTS`).
- **Modo diagnóstico** ([`rankings.csv`](data/processed/diagnosis/rankings.csv)): um caso novo tem achados (sintomas, exames, sítios) e recebe sugestões de doença, cada uma com método, posição, pontuação, acerto e as arestas que a explicam.

Os grafos por caso dos 56 casos do P1 seguem o modelo do P2 e são mostrados no comparador.

## Análises que podem ser realizadas

- **Perfil de uma doença:** quais exames a confirmam, revelam ou excluem, com quais tratamentos aparece, quais sintomas a sustentam e onde se localiza, ordenados pelo nº de casos. É a aba "Por diagnóstico".
- **Diagnóstico diferencial explicável:** dado um conjunto de achados, ranquear doenças e mostrar as arestas que levaram a cada sugestão. É a aba "Modo diagnóstico".
- **Conferência com conhecimento curado:** arestas `TREATED_BY` vistas em vários casos e ausentes do PrimeKG são candidatas a revisão. Podem ser erro de extração, falha no casamento de nomes ou uso real que a base não registra.
- **Onde os extratores discordam:** como os cinco grafos têm os mesmos nós, dá para comparar aresta por aresta. As discordâncias entre P2 e LLM são o melhor lugar para revisar, já que a combinação dos dois foi o melhor sistema.
- **Contra-evidência:** arestas `EXCLUDES` (exame que descartou a doença) entram no ranking com sinal negativo. Daria para estender isso a outros tipos de negação.
- **Confiança versus cobertura:** filtrar por `n_cases` ou `mean_score` troca um grafo mais completo por um mais confiável. No PrimeKG, as arestas `TREATED_BY` vistas em pelo menos 2 casos são confirmadas cerca de duas vezes mais.
- **Pacientes virtuais:** o perfil de uma doença (achados típicos, exames, tratamentos) pode servir de roteiro para gerar casos de treinamento. Isso não foi implementado.

## Ferramentas

- **Python + pandas**: todo o pipeline, além do código do P1 (`kg_extraction`: sentenças, NER, gatilhos) e do P2 (`kg_ml`: pares, atributos, modelo), importados sem alteração.
- **Gemini API** (Google AI Studio, cota gratuita): chamada REST direta com `requests` (`generateContent`, modo JSON), sem SDK, com limite de taxa, novas tentativas para 429/503 e cache em disco.
- **PyTorch + Hugging Face Transformers**: ajuste do BiomedBERT, na GPU do Mac (MPS).
- **scikit-learn**: o modelo do P2, kappa de Cohen e matrizes de confusão.
- **matplotlib**: figuras do relatório e o desenho do modelo lógico.
- **Cytoscape.js**: explorador clínico e comparador, em páginas HTML estáticas com os dados embutidos.
- **Jupyter / Colab**: demonstração executável.
- **curl**: download do PrimeKG, recusado pelo `requests`.
- **Claude Code** (Anthropic): escrita do código e das análises, sob revisão da equipe (ver [Como Modelos de Linguagem foram Usados](#como-modelos-de-linguagem-foram-usados)).
- **Estrutura do repositório**: [Cookiecutter Data Science](https://drivendata.github.io/cookiecutter-data-science/) simplificado, como no P1 e no P2.

### Reprodução: tempo e custo

O limite combinado para o projeto é de 8 h de execução. O pipeline inteiro levou **cerca de 1,7 h**:

| Etapa | Tempo | Chamadas ao Gemini |
|---|---:|---:|
| Downloads (MultiCaRe 188 MB, MeSH 31 MB, PrimeKG ~395 MB, MACCROBAT 1 MB) | ~5 min | — |
| Professor nos 5.000 pares de treino (few-shot) | 20,5 min | 128 |
| LLM nos 636 pares de teste do MultiCaRe (zero + few) | 1,3 + 3,2 min | 16 + 17 |
| LLM nos 1.993 pares do MACCROBAT (zero + few; rede instável) | 8 + 23 min | 50 + 53 |
| Estudante LogReg + controle | 4 s | — |
| Estudante BiomedBERT (3 épocas, M2 Pro) | 15,6 min | — |
| Predições dos seis sistemas em 4 conjuntos | 3,7 min | — |
| Grafos + modo diagnóstico pelos grafos | ~15 s | — |
| Modo diagnóstico com LLM (3 métodos × 40 chamadas) | ~17 min | 120 |

Ao todo foram **~387 requisições ao Gemini** (contando um piloto e algumas novas tentativas), todas na cota gratuita, **sem custo** e sem nenhum erro 429. As respostas estão no cache (`data/interim/llm_cache/`), então rodar o pipeline de novo faz 0 chamadas e **não precisa de chave**. Para rodar com prompts novos, crie uma chave gratuita no Google AI Studio e ponha no arquivo `.env` da raiz, que está no `.gitignore` e **nunca deve ser commitado**:

~~~bash
echo "GEMINI_API_KEY=<sua chave>" > .env
~~~

Os pesos do BiomedBERT (`models/`, ~420 MB) também ficam fora do git. O `run_all.sh` os recria em ~16 min, e o notebook usa as predições já salvas.

## Resultados

### Relações: gabarito humano × silver

![F1 das relações com IC 95%](assets/images/relation_f1_ci.png)

| Sistema | MACCROBAT P | R | **F1 [IC 95%]** | Relações previstas | Silver F1 [IC 95%] |
|---|---:|---:|---:|---:|---:|
| P1 regras | 0,25 | 0,99 | 0,397 [0,36–0,44] | 1.940 | 0,471 [0,36–0,58] |
| **P2 LogReg** | 0,42 | 0,82 | **0,558 [0,52–0,60]** | 950 | 0,513 [0,39–0,61] |
| P2 LogReg 5k (controle) | 0,41 | 0,82 | 0,549 [0,51–0,59] | 976 | 0,456 [0,33–0,57] |
| LLM zero-shot | 0,32 | 0,91 | 0,470 [0,43–0,52] | 1.397 | 0,779 [0,69–0,85] |
| LLM few-shot | 0,35 | 0,88 | 0,501 [0,45–0,55] | 1.227 | **0,821 [0,74–0,88]** |
| LogReg + rótulos do LLM | 0,26 | 0,98 | 0,409 [0,37–0,45] | 1.861 | 0,561 [0,47–0,65] |
| BiomedBERT + rótulos do LLM | 0,27 | 0,97 | 0,425 [0,38–0,47] | 1.745 | 0,569 [0,44–0,68] |
| *P2 e LLM (post-hoc)* | 0,54 | 0,74 | *0,623 [0,59–0,66]* | 667 | 0,748 [0,64–0,83] |

O MACCROBAT tem 488 relações de gabarito. Sem o tipo symptom–diagnosis (gabarito parcial), a ordem não muda: P2 0,618, LLM few-shot 0,520, BiomedBERT 0,442 e P2 e LLM 0,650 ([`relation_metrics.csv`](data/processed/relation_metrics.csv)).

A tabela mostra três coisas:

- **No gabarito humano, todo sistema exagera nas relações**, mas uns mais que outros. O P1 marca relação em 97% dos pares (é coocorrência). Os estudantes marcam em 87–93%, mais que o próprio professor (62%). O P2 é o mais contido, e por isso o mais preciso.
- **Os dois gabaritos discordam sobre quem é melhor.** O LLM é o 2º pior no MACCROBAT e o melhor no silver. Como o silver foi feito a partir da sugestão de um LLM, ele mede em boa parte a concordância entre dois LLMs.
- **A combinação é a única que melhora a precisão sem perder muito recall:** 0,54 de precisão, contra 0,42 do P2, com recall de 0,74.

![F1 por tipo de par](assets/images/relation_f1_by_type.png)

Por tipo de par no MACCROBAT (F1):

| Tipo de par | P1 | P2 | LLM few | LogReg LLM | BiomedBERT | P2 e LLM |
|---|---:|---:|---:|---:|---:|---:|
| diagnosis–anatomical_site | 0,41 | 0,55 | 0,53 | 0,42 | 0,42 | 0,59 |
| exam–anatomical_site | 0,43 | **0,68** | 0,49 | 0,43 | 0,44 | 0,69 |
| treatment–anatomical_site | 0,44 | 0,56 | **0,59** | 0,46 | 0,50 | 0,63 |
| symptom–diagnosis (parcial) | 0,10 | 0,12 | 0,22 | 0,11 | 0,17 | 0,26 |

No silver, o maior ganho do LLM é justamente no ponto cego do P2: exame–local (`PERFORMED_ON`) sobe de 0,35 para 0,80. Os dois estudantes também sobem (0,65), ou seja, aprenderam essa relação com o professor. Já o BiomedBERT nunca prevê `CONFIRMS`, que só tem 56 exemplos nos 5.000 rótulos, e cai para 0,29 em exame–diagnóstico.

### A cadeia: de onde vem cada diferença

| Passo (muda só) | De → para | MACCROBAT | Silver |
|---|---|---:|---:|
| tamanho do treino (22,7 mil → 2,9 mil pares) | `p2_logreg` → `p2_logreg_5k` | −0,01 | −0,06 |
| **rótulo** (regras → LLM; mesmos 5.000 pares, mesmo modelo) | `p2_logreg_5k` → `logreg_llm` | **−0,14** | +0,10 |
| modelo (LogReg → BiomedBERT; mesmos rótulos) | `logreg_llm` → `biomedbert` | +0,02 | +0,01 |
| exemplos no prompt (zero → few-shot) | `llm_zero` → `llm_few` | +0,03 | +0,04 |
| professor → estudante | `llm_few` → `biomedbert` | −0,08 | −0,25 |

- **O que decide é o rótulo.** Com 8 vezes menos pares de treino, o P2 quase não muda no gabarito humano (−0,01). Já trocar o rótulo derruba 0,14.
- **O modelo maior não compensou.** O BiomedBERT ganha 0,02 da LogReg, dentro dos ICs. Ele imita melhor o professor (kappa 0,71 contra 0,62) e lida muito melhor com negação (abaixo), mas isso não aparece no F1 porque os dois exageram nas relações.
- **Os estudantes ficam abaixo do professor** nos dois gabaritos. Com 5.000 pares, eles não chegam no professor.

### Por que o LLM perde no MACCROBAT

A explicação principal é a **distância entre as entidades**. No MACCROBAT, a chance de um par ter relação cai muito com o número de tokens entre elas. Os rótulos fracos do P2 codificam isso (a função `lf_far` vota `NONE` acima de 15 tokens); o LLM quase não liga para a distância, e os estudantes ligam menos ainda:

| Tokens entre as entidades | Pares | Gabarito | P2 | LLM few | LogReg LLM | BiomedBERT |
|---|---:|---:|---:|---:|---:|---:|
| 0–2 | 514 | 62% | 95% | 74% | 94% | 87% |
| 3–5 | 396 | 26% | 65% | 62% | 89% | 87% |
| 6–10 | 452 | 10% | 37% | 59% | 95% | 88% |
| 11+ | 631 | 4% | 5% | 52% | 94% | 88% |

*(% dos pares marcados como relação; calculado no notebook a partir de [`maccrobat_pairs.csv`](data/interim/maccrobat_pairs.csv) e [`predictions/maccrobat.csv`](data/processed/predictions/maccrobat.csv).)*

Há também uma diferença de **convenção**. O MACCROBAT anota cada relação numa menção só, enquanto o guia do P2, usado no prompt, pergunta se a frase afirma a relação. Parte dos "falsos positivos" do LLM são pares que a frase relaciona, mas que o anotador não marcou. Em exame–local isso pesa muito: nas 260 relações `PERFORMED_ON` do gabarito, exame e local estão a 2 tokens de distância na mediana (75% com até 3), e há 338 pares em que o LLM diz `PERFORMED_ON` e o P2 e o gabarito dizem `NONE`, como *"Physical examination revealed rebound tenderness and guarding over the abdomen"*, em que o anotador ligou *abdomen* ao sinal, e não ao exame. O ponto cego do P2 coincide com a convenção do MACCROBAT. Além disso, o estilo do MACCROBAT é diferente do MultiCaRe de treino: há adjetivos anotados como sítio anatômico e "procedimentos" que são medidas.

Os estudantes exageram mais que o professor por dois motivos prováveis. Na LogReg, o `class_weight="balanced"` herdado do P2 dá pouco peso ao `NONE`, que nos rótulos do LLM é a classe mais comum (45%). No BiomedBERT, a mudança de estilo do MACCROBAT empurra o modelo para fora do que ele viu no treino: nos 500 pares separados do MultiCaRe ele concorda com o professor em 78%, mas no MACCROBAT marca relação em 88% dos pares em qualquer distância.

### Negação

No MACCROBAT, 118 pares têm uma entidade negada (*"no evidence of metastasis in the liver"*). Só 7,6% deles têm relação no gabarito:

| Sistema | Pares negados marcados como relação | Demais pares |
|---|---:|---:|
| Gabarito | 7,6% | 25,5% |
| P1 regras | 90,7% | 97,8% |
| P2 LogReg | 49,2% | 47,6% |
| LLM few-shot | 38,1% | 63,0% |
| LogReg + rótulos do LLM | 77,1% | 94,4% |
| BiomedBERT + rótulos do LLM | 39,0% | 90,6% |
| P2 e LLM (post-hoc) | 20,3% | 34,3% |

O P2 é **insensível à negação**: marca relação na mesma proporção com ou sem negação. O LLM e o BiomedBERT reagem a ela, e o BiomedBERT, que lê a frase inteira, aprendeu isso com o professor (cai de 91% para 39%). A LogReg com os mesmos rótulos reage pouco, porque só vê N-gramas do trecho entre as entidades e as 3 palavras de cada lado. É por isso que a combinação funciona: a distância vem do P2, e a leitura da frase vem do LLM.

### Grafo agregado e PrimeKG

![Concordância com o PrimeKG](assets/images/graph_primekg.png)

| Grafo | Arestas | Em ≥ 2 casos | `TREATED_BY` julgáveis | no PrimeKG [IC 95%] | só ≥ 2 casos | `SUPPORTS` no PrimeKG |
|---|---:|---:|---:|---:|---:|---:|
| Coocorrência (base) | 19.221 | 4.385 | 444 | 22,7% [19,1–26,9] | 42,5% (80) | 27,3% |
| P1 regras | 15.072 | 3.507 | 238 | 30,3% [24,8–36,4] | 60,6% (33) | 27,3% |
| P2 LogReg | 10.655 | 2.223 | 320 | 26,2% [21,7–31,3] | 53,8% (52) | 25,6% |
| P3 LogReg | 16.046 | 3.503 | 418 | 23,9% [20,1–28,2] | 44,7% (76) | 29,6% |
| P3 BiomedBERT | 11.217 | 2.589 | 383 | 25,6% [21,5–30,2] | 47,9% (71) | 29,1% |

*(entre parênteses, quantas arestas em ≥ 2 casos o PrimeKG julga; [`graph_summary.csv`](data/processed/graph/graph_summary.csv))*

O sinal é fraco. Todos os extratores ficam um pouco acima da coocorrência em `TREATED_BY`, mas os ICs se sobrepõem. O P1 fica no topo (30,3%), com menos arestas julgáveis (238) e um IC que cruza o dos outros. Em `SUPPORTS`, ninguém se afasta da taxa base (o P1 é a própria coocorrência). O que mais pesa é a frequência: arestas vistas em pelo menos 2 casos são confirmadas cerca de duas vezes mais, em qualquer grafo.

### Modo diagnóstico

![Modo diagnóstico](assets/images/diagnosis_hits.png)

| Método (200 casos) | hit@1 árvore | **hit@5 árvore [IC 95%]** | MRR@5 árvore | hit@5 exato |
|---|---:|---:|---:|---:|
| Popularidade (as mais frequentes) | 0,0% | 9,0% [5,5–13,5] | 0,033 | 2,5% |
| Coocorrência | 8,5% | 28,0% [22,0–34,5] | 0,150 | 11,0% |
| P1 regras | 8,0% | 26,5% [20,5–33,0] | 0,140 | 10,5% |
| P2 LogReg | 6,0% | 24,5% [18,5–31,0] | 0,122 | 10,0% |
| P3 LogReg | 6,5% | 26,0% [20,0–32,5] | 0,134 | 10,0% |
| P3 BiomedBERT | 7,5% | 29,5% [23,5–36,0] | 0,143 | 13,0% |
| **LLM sozinho** | **26,5%** | **58,5% [52,0–65,0]** | **0,382** | **33,5%** |
| LLM reordena o grafo | 13,5% | 32,0% [25,5–38,5] | 0,201 | 14,0% |
| LLM + dicas do grafo | 21,5% | 35,0% [28,5–42,0] | 0,269 | 14,5% |

([`diagnosis/metrics.csv`](data/processed/diagnosis/metrics.csv); nos 125 casos com a doença do gabarito no treino, a ordem é a mesma: LLM sozinho 59,2%, BiomedBERT 36,8%, coocorrência 34,4%.)

- **Um extrator melhor não deu um grafo mais útil.** Os cinco grafos empatam, e a coocorrência pura está no grupo. O ranking usa só três tipos de par (sintoma–doença, exame–doença e doença–local), e em dois deles o P1 é a própria coocorrência. O que pesa é quais doenças aparecem com quais achados; cortar arestas, que é o que os extratores fazem, não trouxe ganho.
- **O LLM sozinho vence com folga**, com o dobro do hit@5 e três vezes o hit@1 dos grafos. Ele recebe os mesmos achados (mais idade e sexo), então a vantagem vem do conhecimento médico do modelo, não de mais informação.
- **Dar o grafo ao LLM piorou.** No modo "dica", ele podia propor qualquer doença, mas tirou 95,6% das respostas da lista do grafo (ancoragem). Perdeu 62 acertos e ganhou 15. Em vários dos casos ganhos, a lista do LLM sozinho repetia sintomas do próprio caso como diagnóstico (*Edema*, *Diarrhea*, *Abdominal Pain*). O grafo também ajuda no topo do ranking: o hit@1 com dicas (21,5%) é mais que o dobro do melhor grafo (8,5%).

### Limitações

- **Gabaritos imperfeitos.** O MACCROBAT tem estilo e convenção diferentes do MultiCaRe e só cobre relações com local (e `SUPPORTS` em parte). O silver é enviesado para LLM. O PrimeKG só julga arestas cujas duas pontas casam por nome. Os termos MeSH do modo diagnóstico às vezes são genéricos (*Cysts*, *Neoplasms*).
- **Um LLM e um prompt por método.** Não testamos outros modelos, temperaturas ou formatos de prompt. O few-shot usa 18 exemplos escolhidos à mão.
- **Decisões tomadas depois de ver resultados:** a combinação `p2_and_llm`, o método `llm_graph_hint` (acrescentado durante a análise) e o "melhor grafo" dado ao LLM (a coocorrência, escolhida pelo MRR no próprio teste). Os números delas são otimistas.
- **Só relações dentro da frase e NER do P1**, como no P2. Nos casos de diagnóstico, só 125 dos 200 têm alguma doença do gabarito no treino.
- **Destilação só com o rótulo.** A API não devolve probabilidades, então os estudantes não veem a incerteza do professor.

### Aplicação

O [explorador clínico](assets/app/index.html) é gerado por [`build_app.py`](src/kg_llm/build_app.py) a partir dos mesmos CSVs do relatório. É uma página estática de 4,3 MB, sem servidor, que guarda o estado na URL (`#dx=...`, `#caso=...`) para compartilhar uma tela.

**Aba "Por diagnóstico".** Escolhe-se uma das 435 doenças vistas em pelo menos 3 casos de treino e um dos quatro grafos. Os cartões mostram os exames (`CONFIRMS`/`REVEALS`/`EXCLUDES`), os tratamentos (`TREATED_BY`), os sintomas (`SUPPORTS`) e os sítios (`LOCATED_IN`), cada um com nº de casos, confiança média, a frase de evidência e o selo PrimeKG. Ao lado, um grafo-estrela navegável e uma tabela com a mesma doença nos quatro grafos.

![Explorador clínico: por diagnóstico](assets/images/app_por_diagnostico.png)

**Aba "Modo diagnóstico".** No topo, a tabela de métricas de todos os métodos. Escolhe-se um dos 200 casos: aparecem os achados visíveis, o texto com os diagnósticos mascarados e o top-5 de cada método lado a lado. O botão "Revelar diagnóstico" mostra o gabarito e marca os acertos (✓ exato, ≈ pela árvore). Embaixo, o desenho dos caminhos achado → sugestão no grafo escolhido. No exemplo, a apendicite aparece em 3º no BiomedBERT, puxada pela aresta *Appendicitis –LOCATED_IN→ Appendix* (6 casos de treino).

![Explorador clínico: modo diagnóstico](assets/images/app_modo_diagnostico.png)

**Comparador P1 × P2 × P3** ([`build_viewer.py`](src/kg_llm/build_viewer.py)). Mostra os 56 casos do P1 em cinco sistemas, lado a lado ou no modo diferença entre dois deles, com limiar de probabilidade. Clicar numa aresta mostra a frase, o rótulo e a probabilidade de cada sistema, o rótulo revisado no P2 e o selo PrimeKG.

![Comparador lado a lado](assets/images/viewer_lado_a_lado.png)

![Comparador no modo diferença](assets/images/viewer_diferenca.png)

## Como Modelos de Linguagem foram Usados

| Onde | Modelo | Como |
|---|---|---|
| Professor (rótulos de treino) | Gemini 3.5 Flash-Lite | few-shot, 5.000 pares em lotes de 40, temperatura 0, JSON, cota gratuita, cache em disco |
| Extrator direto (sistemas `llm_zero` e `llm_few`) | Gemini 3.5 Flash-Lite | zero-shot e few-shot nos 636 pares de teste do MultiCaRe e nos 1.993 do MACCROBAT |
| Estudante 2 | BiomedBERT (BERT base, ~110 M parâmetros) | fine-tuning com os rótulos do professor e *entity markers* |
| Modo diagnóstico | Gemini 3.5 Flash-Lite | sozinho, reordenando os candidatos do grafo, e com o grafo como dica |
| Desenvolvimento | Claude Code (Anthropic) | ver abaixo |

- **Claude Code no desenvolvimento.** Um LLM (Claude, pela ferramenta Claude Code) escreveu a maior parte do código e das análises a partir do plano da equipe e redigiu rascunhos deste README. A equipe revisou o código, as decisões e os textos.
- **Gabarito silver do P2.** Os 210 pares foram pré-anotados por um LLM (Claude) e revisados pela equipe no P2. O rótulo final ficou igual à sugestão em todos os 210, por isso tratamos esse conjunto como silver, enviesado para sistemas que imitam um LLM.
- **Onde não há LLM:** a segmentação em sentenças e o NER continuam sendo os do P1 (dicionário MeSH). Nenhum gabarito usado na avaliação principal (MACCROBAT, MeSH da NLM, PrimeKG) foi gerado por LLM.

## Referências Bibliográficas

- Nievas Offidani, M., Roffet, F., González Galtier, M. C., Massiris, M., & Delrieux, C. (2025). An Open-Source Clinical Case Dataset for Medical Image Classification and Multimodal AI Applications. *Data*, 10(8), 123. https://doi.org/10.3390/DATA10080123
- Caufield, J. H., Zhou, Y., Bai, Y., Liem, D. A., Garlid, A. O., Chang, K.-W., Sun, Y., Ping, P., & Wang, W. (2019). A Comprehensive Typing System for Information Extraction from Clinical Narratives. *medRxiv*. Dataset MACCROBAT: https://figshare.com/articles/dataset/MACCROBAT2018/9764942
- Chandak, P., Huang, K., & Zitnik, M. (2023). Building a knowledge graph to enable precision medicine. *Scientific Data*, 10, 67. https://doi.org/10.1038/s41597-023-01960-3
- Gu, Y., Tinn, R., Cheng, H., Lucas, M., Usuyama, N., Liu, X., Naumann, T., Gao, J., & Poon, H. (2021). Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing. *ACM Transactions on Computing for Healthcare*, 3(1). https://doi.org/10.1145/3458754
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *Proceedings of NAACL-HLT 2019*, 4171–4186. https://aclanthology.org/N19-1423/
- Baldini Soares, L., FitzGerald, N., Ling, J., & Kwiatkowski, T. (2019). Matching the Blanks: Distributional Similarity for Relation Learning. *Proceedings of ACL 2019*, 2895–2905. https://aclanthology.org/P19-1279/
- Wang, S., Liu, Y., Xu, Y., Zhu, C., & Zeng, M. (2021). Want To Reduce Labeling Cost? GPT-3 Can Help. *Findings of EMNLP 2021*. https://aclanthology.org/2021.findings-emnlp.354/
- Gilardi, F., Alizadeh, M., & Kubli, M. (2023). ChatGPT outperforms crowd workers for text-annotation tasks. *Proceedings of the National Academy of Sciences*, 120(30), e2305016120. https://doi.org/10.1073/pnas.2305016120
- Agrawal, M., Hegselmann, S., Lang, H., Kim, Y., & Sontag, D. (2022). Large Language Models are Few-Shot Clinical Information Extractors. *Proceedings of EMNLP 2022*.
- Jimenez Gutierrez, B., McNeal, N., Washington, C., Chen, Y., Li, L., Sun, H., & Su, Y. (2022). Thinking about GPT-3 In-Context Learning for Biomedical IE? Think Again. *Findings of EMNLP 2022*.
- Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. *arXiv:1503.02531*.
- Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017). Snorkel: Rapid Training Data Creation with Weak Supervision. *Proceedings of the VLDB Endowment*, 11(3), 269–282. https://doi.org/10.14778/3157794.3157797
- Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A., Mody, A., Truitt, S., & Larson, J. (2024). From Local to Global: A Graph RAG Approach to Query-Focused Summarization. *arXiv:2404.16130*.
- Cohen, J. (1960). A Coefficient of Agreement for Nominal Scales. *Educational and Psychological Measurement*, 20(1), 37–46.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Wolf, T. et al. (2020). Transformers: State-of-the-Art Natural Language Processing. *Proceedings of EMNLP 2020: System Demonstrations*, 38–45. https://aclanthology.org/2020.emnlp-demos.6/
- Franz, M., Lopes, C. T., Huck, G., Dong, Y., Sumer, O., & Bader, G. D. (2016). Cytoscape.js: a graph theory library for visualisation and analysis. *Bioinformatics*, 32(2), 309–311.
- U.S. National Library of Medicine. Medical Subject Headings (MeSH). https://www.nlm.nih.gov/mesh/
- Google. Gemini API. https://ai.google.dev/gemini-api/docs
- Projetos anteriores da equipe: P1 https://github.com/jrsbr/NLP-Projeto1 ; P2 https://github.com/lucas-lembo/NLP-Projeto2
- Cookiecutter Data Science. https://drivendata.github.io/cookiecutter-data-science/
