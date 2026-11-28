# Roteiro da apresentação (10 min)

Slides: [`apresentacao.pdf`](apresentacao.pdf) (fonte: [`apresentacao.html`](apresentacao.html)). Tempo-alvo total: **9 min 45 s**, com 15 s de folga.

| Quem | Slides | Tempo |
|---|---|---:|
| Mateus Farha | 1, 2 e 11 | 2:20 |
| Lucas Lembo | 3 e 4 | 2:00 |
| Gustavo Rodrigues | 5 e 6 | 1:55 |
| Gabriela Coppo | 7 e 8 | 1:40 |
| João Azeredo | 9 e 10 | 1:50 |

## 1. Título (0:30) · Mateus

Somos o grupo do P3, continuação dos nossos P1 e P2. A ideia: trocar as regras que rotulavam os pares do P2 por um LLM professor, treinar modelos menores com os rótulos dele e testar o grafo numa aplicação de diagnóstico. O repositório está no slide.

## 2. Ponto de partida (0:55) · Mateus

O P2 terminou com precisão de 0,42 e com pontos cegos que vinham das regras de rotulagem, não do modelo: recall de 0,21 em `PERFORMED_ON`, quando o achado fica entre o exame e o local, e a negação perdendo para o gatilho *showed*. Além disso, o gabarito do P2 era igual à sugestão de um LLM em 210 de 210 pares, então não serve para avaliar um LLM. Por isso o P3 troca o rotulador e mede contra gabarito humano, sem anotar nada à mão, porque ninguém da equipe tem formação clínica. Usamos só modelos gratuitos, e o pipeline inteiro levou cerca de 1,7 h.

## 3. Método (1:05) · Lucas

Dos 39.596 pares do P2, sorteamos 5.000; o Gemini rotula esses pares, e dois estudantes aprendem com ele, a mesma LogReg do P2 e um BiomedBERT, e levam os rótulos aos 39.596 pares que formam o grafo. Um par real mostra o caminho: a ressonância e a cavidade nasal ficam a 16 palavras uma da outra, então a regra `lf_far` do P2 vota NONE. O LLM recebe o par marcado no prompt e responde `PERFORMED_ON`. O BiomedBERT, com os marcadores `[E1]` e `[E2]`, dá 0,98 para `PERFORMED_ON` num par que ficou fora do treino dele.

## 4. O professor (0:55) · Lucas

O professor é o Gemini 3.5 Flash-Lite, na cota gratuita, com temperatura 0 e 40 pares por chamada. O prompt é o guia de anotação do P2, com a mesma pergunta: a frase afirma esta relação? O few-shot acrescenta 18 exemplos tirados só do treino. Foram 128 chamadas, 20 minutos e custo zero, e tudo fica em cache. O professor concorda com as regras do P2 em só 57% dos pares. A maior diferença é justamente o ponto cego: 459 pares em que o P2 dizia NONE e o LLM diz `PERFORMED_ON`.

## 5. Avaliação e fontes adicionais (0:50) · Gustavo

Sem anotação nova, avaliamos com quatro gabaritos externos. O MACCROBAT é o único humano para relações, e nele usamos as entidades do próprio gabarito, então a nota mede só a etapa de relação. O silver do P2 cobre todas as relações, mas favorece LLMs. O PrimeKG confere as arestas do grafo, e os termos MeSH que a NLM atribuiu a cada artigo são o gabarito do modo diagnóstico. Essas são as fontes adicionais que o enunciado pede: quatro fontes com três papéis.

## 6. Seis sistemas (1:05) · Gustavo

No MACCROBAT, o melhor sistema único continua sendo o P2, com F1 de 0,558. O LLM few-shot fica em 0,501, e os estudantes ficam perto das regras do P1. No silver a ordem se inverte, e o LLM chega a 0,821, mas esse gabarito mede em boa parte a concordância entre dois LLMs. A cadeia isola cada mudança: com 8 vezes menos pares o P2 quase não muda, e trocar o rótulo de regras por LLM derruba 0,14. A perda vem do rótulo, não do tamanho do treino nem do modelo.

## 7. Por que, e como complementar (1:00) · Gabriela

A explicação principal é a distância. No gabarito humano, quase nenhum par com mais de 10 palavras no meio tem relação. O P2 aprendeu isso com a regra `lf_far`; o LLM marca relação em metade desses pares, e os estudantes em quase todos. Na negação acontece o contrário: o P2 ignora a negação, e o LLM a lê. Combinando os dois, só com relação quando ambos concordam, o F1 chega a 0,623, acima de qualquer sistema único. A resposta é "complementa, não supera", com uma ressalva: essa regra foi escolhida depois de ver o gabarito.

## 8. Grafo agregado e PrimeKG (0:40) · Gabriela

Cada extrator gera um grafo sobre os 3.482 casos de treino, com os mesmos nós. No PrimeKG, as arestas `TREATED_BY` de todos os grafos ficam só um pouco acima da coocorrência pura, de 22,7%, e os intervalos de confiança se sobrepõem. O que mais pesa é a frequência: arestas vistas em pelo menos dois casos são confirmadas cerca de duas vezes mais.

## 9. Aplicação (0:45) · João

O explorador clínico é uma página estática com duas abas. Em "Por diagnóstico", escolhe-se uma doença e um grafo e aparecem exames, tratamentos, sintomas e sítios, com a frase de evidência e o selo PrimeKG. No "Modo diagnóstico", os diagnósticos de um caso novo ficam escondidos, cada método sugere cinco doenças e o botão "Revelar diagnóstico" mostra o gabarito. O comparador do P2 agora mostra os cinco sistemas, e o link está no slide.

## 10. Modo diagnóstico (1:05) · João

A pergunta era se um grafo melhor ajuda a diagnosticar. Os cinco grafos empatam entre 24 e 30% de hit@5, e a coocorrência pura está no grupo. O LLM sozinho, com os mesmos achados, chega a 58,5%. Apostamos que dar o grafo ao LLM, no estilo GraphRAG, ajudaria, e a aposta falhou: com o grafo como dica, 95,6% das respostas saíram da lista do grafo, com 62 acertos perdidos e só 15 ganhos. No caso do slide, sozinho ele acerta túnel do carpo e acromegalia; com as dicas, segue a lista e sugere artrose.

## 11. Fechamento (0:55) · Mateus

As respostas: no gabarito humano, aprender do texto com o LLM não supera as regras do P2, mas as complementa, e a combinação é o melhor sistema. O LLM só vence no silver, que é enviesado. Na aplicação, ele vence sozinho, e o grafo não o ajudou. As limitações principais são os gabaritos imperfeitos, um único LLM e prompt, e decisões tomadas depois de ver os resultados. Os próximos passos começam por confirmá-las nos 136 relatos do MACCROBAT que não usamos. Obrigado.
