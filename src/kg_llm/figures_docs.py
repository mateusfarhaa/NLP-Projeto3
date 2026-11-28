"""Desenho do modelo lógico do README (grafo de propriedades agregado do P3).

Só desenho, sem dados: os 5 tipos de nó com as propriedades, as 8 relações
entre eles, as propriedades das arestas (kg_<sistema>.csv) e, à parte, o que
o modo diagnóstico acrescenta (rankings.csv). Os valores de exemplo vêm de
data/processed/graph/nodes.csv e kg_logreg_llm.csv. As cores são as do
explorador clínico.

Saída: assets/images/modelo-logico-grafos.png
Uso: PYTHONPATH=src python -m kg_llm.figures_docs
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from kg_llm.config import IMAGES

# tipo -> (centro x, centro y, cor da borda, cor do fundo, exemplo)
NODES = {
    "Symptom": (1.9, 6.7, "#d63c3c", "#fdecec", 'label: "Dyspnea"\nmesh_ui: D004417\nn_cases: 51'),
    "Diagnosis": (5.4, 4.3, "#1e9e5a", "#e6f6ec", 'label: "Pulmonary Embolism"\nmesh_ui: D011655\nn_cases: 48'),
    "Treatment": (8.9, 6.7, "#c99a06", "#fdf6dc", 'label: "Warfarin"\nmesh_ui: D014859\nn_cases: 16'),
    "Exam": (1.9, 1.5, "#257de0", "#e7f0fc", 'label: "Tomography"\nmesh_ui: D014054\nn_cases: 774'),
    "AnatomicalSite": (8.9, 1.5, "#7b4ce2", "#f0eafc", 'label: "Lung"\nmesh_ui: D008168\nn_cases: 294'),
}
BOX_W, BOX_H = 2.9, 1.45

# (origem, destino, rótulo, curvatura, posição do rótulo ao longo da aresta)
EDGES = [
    ("Symptom", "Diagnosis", "SUPPORTS", 0.0, 0.5),
    ("Diagnosis", "Treatment", "TREATED_BY", 0.0, 0.5),
    ("Diagnosis", "AnatomicalSite", "LOCATED_IN", 0.0, 0.5),
    ("Treatment", "AnatomicalSite", "TARGETS", 0.0, 0.5),
    ("Exam", "AnatomicalSite", "PERFORMED_ON", 0.0, 0.5),
    ("Exam", "Diagnosis", "CONFIRMS | REVEALS | EXCLUDES", 0.0, 0.5),
    ("Exam", "Symptom", "CONFIRMS | REVEALS | EXCLUDES", 0.0, 0.5),
]

EDGE_PROPS = [
    ("n_cases", "em quantos casos de treino a aresta aparece"),
    ("n_mentions", "quantos pares (menções) a sustentam"),
    ("mean_score", "probabilidade média do rótulo escolhido"),
    ("example_sentence", "frase do par de maior confiança"),
    ("example_case", "caso de onde veio a frase"),
    ("primekg", "existe no PrimeKG? (TREATED_BY e SUPPORTS)"),
]


def draw_box(ax, x, y, w, h, edge, face, dashed=False, radius=0.12):
    box = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0.02,rounding_size={radius}",
                         linewidth=1.8, edgecolor=edge, facecolor=face, linestyle="--" if dashed else "-", zorder=3)
    ax.add_patch(box)


def border_point(name, toward):
    """Ponto na borda da caixa do nó, na direção de outro ponto."""
    x, y = NODES[name][:2]
    tx, ty = toward
    dx, dy = tx - x, ty - y
    scale = min(abs((BOX_W / 2 + 0.05) / dx) if dx else 1e9, abs((BOX_H / 2 + 0.05) / dy) if dy else 1e9)
    return x + dx * scale, y + dy * scale


def draw_edge(ax, source, target, label, frac):
    start = border_point(source, NODES[target][:2])
    end = border_point(target, NODES[source][:2])
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18, linewidth=1.6,
                                 color="#444444", zorder=2))
    lx = start[0] + frac * (end[0] - start[0])
    ly = start[1] + frac * (end[1] - start[1])
    ax.text(lx, ly, label, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#333333", zorder=4,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#bbbbbb", "linewidth": 0.8})


def draw_graph(ax):
    for name, (x, y, edge, face, example) in NODES.items():
        draw_box(ax, x, y, BOX_W, BOX_H, edge, face)
        ax.text(x, y + 0.42, name, ha="center", va="center", fontsize=12, fontweight="bold", color=edge, zorder=4)
        ax.text(x, y - 0.18, example, ha="center", va="center", fontsize=8.5, family="monospace",
                color="#333333", zorder=4, linespacing=1.35)
    for source, target, label, _, frac in EDGES:
        draw_edge(ax, source, target, label, frac)
    ax.text(5.4, 8.05, "Grafo agregado: data/processed/graph/nodes.csv + kg_<sistema>.csv",
            ha="center", fontsize=11, color="#222222")


def draw_side(ax):
    # propriedades das arestas
    x0, y_top = 11.0, 7.85
    draw_box(ax, 13.55, 6.05, 5.2, 3.75, "#888888", "#fafafa", radius=0.1)
    ax.text(x0, y_top, "Propriedades de toda aresta", fontsize=11, fontweight="bold", va="top", zorder=4)
    for i, (prop, desc) in enumerate(EDGE_PROPS):
        y = y_top - 0.5 - 0.42 * i
        ax.text(x0, y, prop, fontsize=9, family="monospace", fontweight="bold", va="top", zorder=4)
        ax.text(x0 + 1.85, y, desc, fontsize=8.5, va="top", zorder=4, wrap=True)
    ax.text(x0, y_top - 3.1, "Um arquivo por extrator: kg_p1_rules, kg_p2_logreg,\nkg_logreg_llm, kg_biomedbert "
            "(+ kg_cooccurrence: CO_OCCURS)", fontsize=8.3, va="top", color="#555555", zorder=4)

    # exemplo de aresta
    ax.text(x0, 3.75, "Exemplo (kg_logreg_llm.csv):", fontsize=9, fontweight="bold", va="top", zorder=4)
    ax.text(x0, 3.4, "Pulmonary Embolism –TREATED_BY→ Warfarin\n"
            "n_cases 3 · mean_score 0,97 · primekg ✓\n"
            "\"...a pulmonary embolism that was treated\n with warfarin (Figure 2).\"",
            fontsize=8.5, va="top", family="monospace", color="#333333", zorder=4, linespacing=1.35)

    # modo diagnóstico
    ax.text(x0, 1.85, "Modo diagnóstico (rankings.csv, fora do grafo agregado)", fontsize=9, fontweight="bold",
            va="top", zorder=4)
    draw_box(ax, 11.65, 0.65, 1.3, 1.1, "#888888", "#f2f2f2", dashed=True, radius=0.08)
    ax.text(11.65, 0.65, "Caso\nnovo", ha="center", va="center", fontsize=9, zorder=4)
    targets = [(0.95, "Symptom | Exam | Site", "#666666", "#ffffff", "TEM_ACHADO"),
               (0.3, "Diagnosis", "#1e9e5a", "#e6f6ec", "SUGERE {rank, score, acerto}")]
    for y, name, edge, face, label in targets:
        draw_box(ax, 15.3, y, 2.0, 0.42, edge, face, radius=0.08)
        ax.text(15.3, y, name, ha="center", va="center", fontsize=8.5, zorder=4, color=edge)
        ax.add_patch(FancyArrowPatch((12.33, y), (14.27, y), arrowstyle="-|>", mutation_scale=12,
                                     linewidth=1.2, color="#666666", linestyle="--", zorder=2))
        ax.text(13.3, y + 0.14, label, ha="center", va="bottom", fontsize=7.5, color="#444444", zorder=4)


def main() -> None:
    fig, ax = plt.subplots(figsize=(16.5, 8.4))
    ax.set_xlim(0, 16.5)
    ax.set_ylim(-0.05, 8.4)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.01)
    ax.axis("off")
    draw_graph(ax)
    draw_side(ax)
    fig.suptitle("Modelo lógico do Projeto 3: grafo de propriedades agregado sobre os casos de treino",
                 fontsize=13, fontweight="bold", y=0.99)
    IMAGES.mkdir(parents=True, exist_ok=True)
    out = IMAGES / "modelo-logico-grafos.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"figura salva em {out}")


if __name__ == "__main__":
    main()
