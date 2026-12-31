"""Regenerate the manuscript tables and paired-interval figure from public aggregates."""
from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/market_study"
PAPER = ROOT / "paper"
MAIN = {
    "majority": "Training majority", "numeric_transformer": "Transformer",
    "numeric_wide": "Wider Transformer", "lstm": "LSTM", "xgboost": "XGBoost",
    "chart_cnn": "Chart CNN", "chart_vit": "Chart ViT", "concat": "One-view concat.",
    "concat_two_view": "Two-view concat.", "cross_attention": "Cross-attention",
    "ensemble": "Prob. ensemble", "ieee_adaptation": "Friday et al.\\ adapt.", "vmi": "VMI",
}
CONTROLS = {
    "vmi": "Full VMI", "vmi_no_alignment": "No mask", "vmi_no_regime": "No context in gate",
    "vmi_no_error_gate": "Omit $e$ in gate", "vmi_no_disagreement_gate": "Omit $d$ in gate",
    "vmi_no_reliability": "Omit both in gate", "vmi_no_grounding_loss": "No grounding loss",
    "vmi_no_consistency": "No consistency loss", "vmi_no_visual_objectives": "Neither loss",
    "vmi_no_grounding_mechanism": "No grounding path", "vmi_equal_gate": "Fixed factor",
    "vmi_reliability_scale_0025": "$\\tau=0.025$", "vmi_reliability_scale_0100": "$\\tau=0.10$",
    "vmi_single_view": "One view", "vmi_shuffled": "Rotated charts",
}


def write_rows(filename, rows):
    (PAPER / "sections" / (filename + ".tex")).write_text(
        "".join(" & ".join(row) + r"\\" + "\n" for row in rows), encoding="utf-8")


def score(value):
    return f"{value:.4f}".removeprefix("0")


def make_tables():
    metrics = pd.read_csv(DATA / "model_metrics.csv")
    scores = metrics.pivot(index=["model", "split", "style"], columns="seed", values="macro_f1")
    assert scores.columns.tolist() == [17, 42, 2025] and scores.shape == (98, 3)
    assert set(scores.index.get_level_values("model")) == MAIN.keys() | CONTROLS.keys()
    flip = pd.read_csv(DATA / "style.csv").query("split == 'test'").groupby("model").flip_rate.mean()
    rows = []
    for model, name in MAIN.items():
        etf = scores.loc[model, "test", "standard"]
        stock = scores.loc[model, "transfer", "standard"]
        rows.append([name, *map(score, etf), score(etf.mean()), score(stock.mean())])
    write_rows("scores", rows)
    rows = []
    for model, name in CONTROLS.items():
        values = [scores.loc[model, split, style].mean() for split, style in
                  [("test", "standard"), ("test", "alternate"), ("transfer", "standard")]]
        rows.append([name, *map(score, values), f"{100 * flip[model]:.2f}"])
    write_rows("ablation_scores", rows)


def make_figure():
    data = json.loads((DATA / "comparisons.json").read_text(encoding="utf-8"))
    lines = [r"\begin{tikzpicture}[vmi]",
             r"\node[anchor=west,font=\sffamily\bfseries\footnotesize] at (0,38) {Comparator};",
             r"\node[font=\sffamily\bfseries\footnotesize] at (51,38) {VMI minus comparator};",
             r"\node[font=\sffamily\bfseries\footnotesize] at (85,38) {Holm $p$};",
             r"\foreach \x/\label in {30/-.005,43/0,56/.005,69/.010}{",
             r"  \draw[vmiInk!18] (\x,7)--(\x,35);",
             r"  \node at (\x,4) {$\label$};}",
             r"\draw[vmiInk,dashed] (43,7)--(43,35);"]
    for i, row in enumerate(data):
        name = {"lstm": "LSTM", "concat": "Concat."}[row["comparator"]]
        y = {("LSTM", 5): 32, ("LSTM", 20): 26, ("Concat.", 5): 17, ("Concat.", 20): 11}[name, row["block_days"]]
        color = "vmiSea" if row["block_days"] == 5 else "vmiRust"
        lo, hi, delta = [43 + 2600*x for x in [*row["ci95"], row["delta"]]]
        assert 27 < lo < delta < hi < 79
        lines += [rf"\node[anchor=west] at (0,{y}) {{{name}, {row['block_days']} d}};",
                  rf"\draw[{color},line width=.8pt,|-|] ({lo:.4f},{y})--({hi:.4f},{y});",
                  rf"\fill[{color}] ({delta:.4f},{y}) circle (1mm);",
                  rf"\node at (85,{y}) {{{row['holm_p']:.3f}}};"]
    lines.append(r"\end{tikzpicture}")
    (PAPER / "figures/paired.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    make_tables()
    make_figure()
