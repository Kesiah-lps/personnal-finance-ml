"""Génère les figures principales dans reports/figures/.

Usage : python -m src.make_figures
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.finance_utils import load_data, add_features, add_recommendations, is_eligible, DTI_MAX, SCORE_MIN

OUT = Path("reports/figures")
BLUE, GREEN, GREY = "#2a78d6", "#1baf7a", "#c3c2b7"
REC_COLORS = {"Déficit : restructurer la dette": "#d03b3b", "Constituer l'épargne de précaution": "#fab219",
              "Réduire les dépenses": BLUE, "Investir le surplus": "#0ca30c"}

plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold"})


def fig_dti(df):
    b = df[df.has_loan == 1]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(b.debt_to_income_ratio.clip(upper=10), bins=60, color=BLUE, edgecolor="white", linewidth=0.4)
    ax.axvline(DTI_MAX, color="#d03b3b", lw=2, label=f"plafond {DTI_MAX}")
    ax.set_title("DTI des emprunteurs (tronqué à 10)")
    ax.set_xlabel("mensualité / revenu mensuel")
    ax.legend(frameon=False)
    return fig


def fig_eligibility(df):
    b = df[df.has_loan == 1]
    ok = is_eligible(b.credit_score, b.debt_to_income_ratio, b.net_cashflow)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(b.debt_to_income_ratio[~ok].clip(upper=5), b.credit_score[~ok], s=4, alpha=0.2, color=GREY,
               label="non conforme")
    ax.scatter(b.debt_to_income_ratio[ok], b.credit_score[ok], s=6, alpha=0.8, color=GREEN,
               label=f"conforme ({ok.mean():.1%})")
    ax.axvline(DTI_MAX, color="#d03b3b", lw=1.5)
    ax.axhline(SCORE_MIN, color="#d03b3b", lw=1.5)
    ax.set_xlabel("DTI (tronqué à 5)")
    ax.set_ylabel("score de crédit")
    ax.set_title("Prêts existants et grille d'éligibilité")
    leg = ax.legend(frameon=False, markerscale=3)
    for h in leg.legend_handles:
        h.set_alpha(1)
    return fig


def fig_recommendations(df):
    counts = df.recommendation.value_counts()
    order = list(REC_COLORS)[::-1]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(order, counts.reindex(order).values, color=[REC_COLORS[k] for k in order], height=0.6)
    for i, v in enumerate(counts.reindex(order).values):
        ax.text(v + 150, i, f"{v / len(df):.0%}", va="center", color="#52514e")
    ax.set_title("Recommandation d'épargne prioritaire")
    return fig


def fig_savings_rate(df):
    med = df.groupby("has_loan").net_savings_rate.median()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(["Sans prêt", "Avec prêt"], med.values, color=[BLUE, "#eb6834"], width=0.5)
    ax.axhline(0.20, color="#0ca30c", ls="--", lw=1.5, label="objectif 20 %")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Taux d'épargne net médian")
    ax.legend(frameon=False)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = add_recommendations(add_features(load_data()))
    for name, f in [("dti_distribution", fig_dti), ("eligibility", fig_eligibility),
                    ("savings_recommendations", fig_recommendations), ("savings_rate", fig_savings_rate)]:
        fig = f(df)
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
        plt.close(fig)
        print("saved", OUT / f"{name}.png")


if __name__ == "__main__":
    main()
