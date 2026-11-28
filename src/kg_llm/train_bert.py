"""Estudante 2: BiomedBERT ajustado nos rótulos do LLM professor.

Mesmos 5.000 pares e mesmos rótulos do logreg_llm; muda só o modelo (efeito do
modelo). Entrada de cada par: o tipo do par como primeiro segmento e, como
segundo, a sentença com as entidades marcadas por tokens especiais novos
([E1] ... [/E1], [E2] ... [/E2]). Cabeça de classificação com os 9 rótulos
(config.LABELS); na predição fica o rótulo mais provável entre os permitidos
para o tipo do par (como predict_allowed do P2).

Sentenças longas são cortadas a CONTEXT_CHARS caracteres antes e depois das
entidades, para os marcadores caberem em MAX_LEN tokens.

Treino: 90% dos pares (a mesma divisão de train_logreg.teacher_split), 3 épocas,
AdamW lr 2e-5, lote 16, aquecimento linear de 10%, GPU da Apple (MPS) se houver.
Os 10% restantes medem a concordância com o professor a cada época.

Saídas: models/biomedbert_student/ (pesos + tokenizer), linha de
data/processed/relation_teacher_agreement.csv
Uso: PYTHONPATH=src python -m kg_llm.train_bert
"""

from __future__ import annotations

import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from kg_llm.config import BIOMEDBERT, LABELS, NONE_LABEL, PAIR_RELATIONS, ROOT, SEED
from kg_llm.train_logreg import agreement_row, load_subset, save_agreement, teacher_split

MODEL_DIR = ROOT / "models" / "biomedbert_student"
MARKERS = ["[E1]", "[/E1]", "[E2]", "[/E2]"]
MAX_LEN = 128
CONTEXT_CHARS = 120
EPOCHS = 3
LR = 2e-5
BATCH = 16
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def marked_text(row) -> str:
    """Sentença com [E1] e1 [/E1] e [E2] e2 [/E2], cortada perto das entidades."""
    spans = sorted([(int(row.e1_start), int(row.e1_end), "E1"), (int(row.e2_start), int(row.e2_end), "E2")])
    cut_start = max(0, spans[0][0] - CONTEXT_CHARS)
    cut_end = spans[1][1] + CONTEXT_CHARS
    text = row.sentence
    for start, end, tag in reversed(spans):  # de trás pra frente para os offsets não mudarem
        text = text[:start] + f"[{tag}] " + text[start:end] + f" [/{tag}]" + text[end:]
    # o corte do fim anda 2 marcadores pra frente (cada um com o espaço)
    shift = sum(len(f"[{tag}] ") + len(f" [/{tag}]") for _, _, tag in spans)
    return text[cut_start:cut_end + shift]


def pair_inputs(pairs) -> tuple[list[str], list[str]]:
    types = [t.replace("_", " ").replace("-", " - ") for t in pairs["pair_type"]]
    return types, [marked_text(r) for r in pairs.itertuples()]


def encode(tokenizer, types, texts):
    return tokenizer(types, texts, truncation="only_second", max_length=MAX_LEN, padding=True, return_tensors="pt")


def allowed_mask(pairs) -> np.ndarray:
    """Matriz (pares x rótulos) com True nos rótulos permitidos para o tipo do par."""
    mask = np.zeros((len(pairs), len(LABELS)), dtype=bool)
    for i, (a, b) in enumerate(zip(pairs["e1_type"], pairs["e2_type"])):
        for label in PAIR_RELATIONS[(a, b)] + [NONE_LABEL]:
            mask[i, LABELS.index(label)] = True
    return mask


def predict(model, tokenizer, pairs, batch_size: int = 64) -> tuple[list[str], list[float]]:
    """Rótulo permitido mais provável e a probabilidade dele (softmax sobre os 9 rótulos)."""
    types, texts = pair_inputs(pairs)
    order = np.argsort([len(t) for t in texts])  # lotes de tamanhos parecidos = menos padding
    proba = np.zeros((len(texts), len(LABELS)))
    model.eval()
    with torch.no_grad():
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            batch = encode(tokenizer, [types[i] for i in idx], [texts[i] for i in idx]).to(DEVICE)
            proba[idx] = torch.softmax(model(**batch).logits, dim=-1).float().cpu().numpy()
    masked = np.where(allowed_mask(pairs), proba, -1.0)
    best = masked.argmax(axis=1)
    return [LABELS[i] for i in best], list(proba[np.arange(len(best)), best])


def load_student():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    return model, tokenizer


def main() -> None:
    torch.manual_seed(SEED)
    subset = load_subset()
    train, holdout = teacher_split(subset)
    print(f"treino {len(train)} pares, separados {len(holdout)}; dispositivo {DEVICE}")

    tokenizer = AutoTokenizer.from_pretrained(BIOMEDBERT)
    tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})
    model = AutoModelForSequenceClassification.from_pretrained(
        BIOMEDBERT, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
    model.resize_token_embeddings(len(tokenizer))
    model.to(DEVICE)

    types, texts = pair_inputs(train)
    lost = sum("[/E1]" not in t or "[/E2]" not in t
               for t in tokenizer.batch_decode(encode(tokenizer, types, texts)["input_ids"]))
    print(f"pares com algum marcador cortado em {MAX_LEN} tokens: {lost}")
    y = torch.tensor([LABELS.index(l) for l in train["llm_label"]])

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    steps = EPOCHS * ((len(train) + BATCH - 1) // BATCH)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    generator = torch.Generator().manual_seed(SEED)
    start = time.time()
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        perm = torch.randperm(len(train), generator=generator).tolist()
        for step, b in enumerate(range(0, len(perm), BATCH)):
            idx = perm[b:b + BATCH]
            batch = encode(tokenizer, [types[i] for i in idx], [texts[i] for i in idx]).to(DEVICE)
            loss = model(**batch, labels=y[idx].to(DEVICE)).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total += loss.item()
            if step % 50 == 0:
                print(f"  época {epoch + 1} passo {step}: loss {loss.item():.3f} ({time.time() - start:.0f} s)")
        pred, _ = predict(model, tokenizer, holdout)
        row = agreement_row("biomedbert", len(train), holdout["llm_label"], pred)
        print(f"época {epoch + 1}: loss média {total / (step + 1):.3f}, concordância {row} ({time.time() - start:.0f} s)")

    save_agreement(row)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    print(f"modelo salvo em {MODEL_DIR} (treino: {time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
