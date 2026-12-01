"""Dashboard interactif.

Lancer avec : streamlit run app.py
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.finance_utils import (load_data, add_features, add_recommendations, is_eligible,
                               monthly_payment, max_loan, DTI_MAX, SCORE_MIN)

st.set_page_config(page_title="Personal finance dashboard", layout="wide")


@st.cache_data
def get_data():
    return add_recommendations(add_features(load_data()))


df = get_data()

st.title("Personal finance dashboard")

# filtres
c1, c2, c3 = st.columns(3)
regions = c1.multiselect("Région", sorted(df.region.unique()), default=sorted(df.region.unique()))
statuts = c2.multiselect("Statut d'emploi", sorted(df.employment_status.unique()),
                         default=sorted(df.employment_status.unique()))
age_min, age_max = c3.slider("Âge", 18, 69, (18, 69))
d = df[df.region.isin(regions) & df.employment_status.isin(statuts) & df.age.between(age_min, age_max)]

if d.empty:
    st.warning("Aucune donnée avec ces filtres.")
    st.stop()

b = d[d.has_loan == 1]
ok = is_eligible(b.credit_score, b.debt_to_income_ratio, b.net_cashflow)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Personnes", f"{len(d):,}".replace(",", " "))
k2.metric("Part d'emprunteurs", f"{d.has_loan.mean():.0%}")
k3.metric("DTI médian (emprunteurs)", f"{b.debt_to_income_ratio.median():.2f}" if len(b) else "-")
k4.metric("Prêts conformes à la grille", f"{ok.mean():.1%}" if len(b) else "-")

g1, g2 = st.columns(2)
with g1:
    st.subheader("Recommandations d'épargne")
    st.bar_chart(d.recommendation.value_counts())
with g2:
    st.subheader("Revenu mensuel médian par région")
    st.bar_chart(d.groupby("region").monthly_income_usd.median())

st.subheader("DTI des emprunteurs")
fig, ax = plt.subplots(figsize=(10, 3))
ax.hist(b.debt_to_income_ratio.clip(upper=10), bins=60, color="#2a78d6", edgecolor="white", linewidth=0.4)
ax.axvline(DTI_MAX, color="#d03b3b", lw=2)
ax.spines[["top", "right"]].set_visible(False)
st.pyplot(fig)

# simulateur
st.header("Simulateur de prêt")
s1, s2, s3 = st.columns(3)
revenu = s1.number_input("Revenu mensuel ($)", 500, 20000, 4000, step=100)
depenses = s1.number_input("Dépenses mensuelles ($)", 0, 20000, 2000, step=100)
score = s2.slider("Score de crédit", 300, 850, 680)
montant = s2.number_input("Montant du prêt ($)", 1000, 1_000_000, 150_000, step=1000)
taux = s3.slider("Taux annuel (%)", 0.5, 15.0, 4.0, step=0.1)
duree = s3.selectbox("Durée (mois)", [60, 120, 180, 240, 300], index=3)

mensualite = float(monthly_payment(montant, taux, duree))
dti = mensualite / revenu
reste = revenu - depenses - mensualite
max_mens = max(min(DTI_MAX * revenu, revenu - depenses), 0)

r1, r2, r3 = st.columns(3)
r1.metric("Mensualité", f"{mensualite:,.0f} $")
r2.metric("DTI", f"{dti:.2f}")
r3.metric("Reste à vivre", f"{reste:,.0f} $")

if is_eligible(score, dti, reste):
    st.success("Dossier conforme à la grille (score, DTI et reste à vivre).")
else:
    raisons = []
    if score < SCORE_MIN:
        raisons.append(f"score < {SCORE_MIN}")
    if dti > DTI_MAX:
        raisons.append(f"DTI > {DTI_MAX}")
    if reste <= 0:
        raisons.append("reste à vivre négatif")
    st.error("Non conforme : " + ", ".join(raisons))
st.caption(f"Montant maximum empruntable sur {duree} mois à {taux} % : "
           f"{float(max_loan(max_mens, taux, duree)):,.0f} $")
