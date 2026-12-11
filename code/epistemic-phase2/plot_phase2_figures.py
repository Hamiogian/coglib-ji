import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("research/community_notes/figures", exist_ok=True)

with open("research/community_notes/h1_2023_clean_results.json") as f:
    r23 = json.load(f)
with open("research/community_notes/h1_2023_topic_heterogeneity.json") as f:
    t23 = json.load(f)
with open("research/community_notes/jan_feb_2024_results.json") as f:
    r24 = json.load(f)
with open("research/community_notes/jan_feb_2024_source_neutrality.json") as f:
    sn24 = json.load(f)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.alpha": 0.8,
})

# Figure 1: Cross-Year Backlash vs Bridging (2023 H1 vs 2024 Feb) & Anonymity Null
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)
fig.patch.set_facecolor("#ffffff")

cats = ["Aligned\n(|shift|<0.15)", "Moderate\n(0.15..0.35)", "Abrupt\n(|shift|>=0.35)", "Cross-camp\n(Sign Flip)"]
keys = ["Aligned (|shift| < 0.15)", "Moderate (0.15..0.35)", "Abrupt (|shift| >= 0.35)", "Cross-camp (sign flip)"]

x = np.arange(len(cats))
w = 0.19

nh23 = [r23["test_b_split_half"][k]["ingroup_NH"] for k in keys]
nh24 = [r24["main_split_half"][k]["ingroup_NH"] for k in keys]
br23 = [r23["test_b_split_half"][k]["bridging"] for k in keys]
br24 = [r24["main_split_half"][k]["bridging"] for k in keys]

b1 = ax1.bar(x - 1.5*w, nh23, w, label="2023 Q2 In-group Backlash", color="#dc2626", alpha=0.88)
b2 = ax1.bar(x - 0.5*w, nh24, w, label="2024 Feb In-group Backlash", color="#f87171", alpha=0.88)
b3 = ax1.bar(x + 0.5*w, br23, w, label="2023 Q2 Bridging Rate", color="#0f766e", alpha=0.88)
b4 = ax1.bar(x + 1.5*w, br24, w, label="2024 Feb Bridging Rate", color="#2dd4bf", alpha=0.88)

for bars in (b1, b2, b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, color="#334155")

ax1.set_xticks(x)
ax1.set_xticklabels(cats, fontsize=8.5)
ax1.set_ylabel("Rate (%)", fontsize=9.5)
ax1.set_ylim(0, 62)
ax1.set_title("A. Cross-Year Split-Half Reception (2023 Q2 vs 2024 Feb)", fontsize=10.5, fontweight="bold", pad=10)
ax1.legend(frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", fontsize=7.5, loc="upper left")

# Panel B: Topic Heterogeneity (2023 Q2 & 2024 Feb Cross-camp)
t_labels = ["Politics &\nConflict", "Media &\nFact Acc.", "Health &\nScience", "Other\n(Culture/Tech)"]
t_keys23 = ["Politics & Conflict", "Media & Fact Accuracy", "Health, Science & Climate", "Other (Culture/Tech/Sports/Misc)"]
t_keys24 = ["Politics & Conflict", "Media & Fact Accuracy", "Health, Science & Climate", "Other"]

xt = np.arange(len(t_labels))
t_nh23 = [t23[k]["Cross-camp"]["ingroup_NH"] for k in t_keys23]
t_nh24 = [r24["topics"][k]["cross_NH"] for k in t_keys24]
t_br23 = [t23[k]["Cross-camp"]["bridging"] for k in t_keys23]
t_br24 = [r24["topics"][k]["cross_br"] for k in t_keys24]

c1 = ax2.bar(xt - 1.5*w, t_nh23, w, label="2023 Q2 Cross In-group NH", color="#b91c1c", alpha=0.88)
c2 = ax2.bar(xt - 0.5*w, t_nh24, w, label="2024 Feb Cross In-group NH", color="#fb7185", alpha=0.88)
c3 = ax2.bar(xt + 0.5*w, t_br23, w, label="2023 Q2 Cross Bridging", color="#0369a1", alpha=0.88)
c4 = ax2.bar(xt + 1.5*w, t_br24, w, label="2024 Feb Cross Bridging", color="#38bdf8", alpha=0.88)

for bars in (c1, c2, c3, c4):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, color="#334155")

ax2.set_xticks(xt)
ax2.set_xticklabels(t_labels, fontsize=8.5)
ax2.set_ylabel("Rate (%)", fontsize=9.5)
ax2.set_ylim(0, 74)
ax2.set_title("B. Cross-Camp Reception by Topic Domain", fontsize=10.5, fontweight="bold", pad=10)
ax2.legend(frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", fontsize=7.5, loc="upper right")

plt.tight_layout(pad=1.6)
plt.savefig("research/community_notes/figures/fig1_cross_year_backlash_bridging.png", dpi=180)
plt.close()

# Figure 2: URL Evidence Shield Evolution (2023 Bare URL vs 2024 Source Neutrality)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)
fig.patch.set_facecolor("#ffffff")

# Panel A: 2023 Q2 URL interaction across shift levels
u_cats = ["Aligned", "Moderate", "Abrupt", "Cross-camp"]
u_keys = ["Aligned (|shift| < 0.15)", "Moderate (0.15..0.35)", "Abrupt (|shift| >= 0.35)", "Cross-camp (sign flip)"]
xu = np.arange(len(u_cats))
w2 = 0.28

br_no23 = [r23["test_b2_url_interaction"][k]["bridging_no_url"] for k in u_keys]
br_yes23 = [r23["test_b2_url_interaction"][k]["bridging_url"] for k in u_keys]

ub1 = ax1.bar(xu - w2/2, br_no23, w2, label="No URL (2023 Q2)", color="#94a3b8")
ub2 = ax1.bar(xu + w2/2, br_yes23, w2, label="With URL (2023 Q2)", color="#0f766e")

for i, k in enumerate(u_keys):
    delta = r23["test_b2_url_interaction"][k]["delta_bridging_pp"]
    top = max(br_no23[i], br_yes23[i])
    col = "#0f766e" if delta > 0 else "#dc2626"
    ax1.text(xu[i], top + 1.8, f"{delta:+.1f}pp", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)

ax1.set_xticks(xu)
ax1.set_xticklabels(u_cats, fontsize=8.8)
ax1.set_ylabel("Bridging Rate (%)", fontsize=9.5)
ax1.set_ylim(0, 54)
ax1.set_title("A. 2023 Q2: URL Citation Shifts Bridging (+21.8pp Interaction)", fontsize=10.2, fontweight="bold", pad=10)
ax1.legend(frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", fontsize=8, loc="upper left")

# Panel B: 2024 Feb Source Neutrality Stratification
tiers = ["No URL", "Neutral URL\n(|pol|<0.12)", "Moderate URL\n(0.12..0.25)", "Polarized URL\n(|pol|>=0.25)"]
tkeys = ["No URL", "Neutral URL (|dom_pol|<0.12)", "Moderate URL (0.12..0.25)", "Polarized URL (|dom_pol|>=0.25)"]
xs = np.arange(len(tiers))

al_br24 = [sn24["Aligned (|shift|<0.15)"][k]["bridging"] for k in tkeys]
cr_nh24 = [sn24["Cross-camp (sign flip)"][k]["ingroup_NH"] for k in tkeys[:3]]
cr_br24 = [sn24["Cross-camp (sign flip)"][k]["bridging"] for k in tkeys[:3]]

sb1 = ax2.bar(xs - w2/2, al_br24, w2, label="Aligned Bridging (all tiers)", color="#0284c7", alpha=0.88)
sb2 = ax2.bar(xs[:3] + w2/2, cr_br24, w2, label="Cross-camp Bridging (n>=113)", color="#0f766e", alpha=0.88)

for bar in sb1:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#0369a1")
for bar in sb2:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#0f766e")

ax2.annotate("Cross in-group NH:\nNeutral 45.7% vs NoURL 56.3%\n(-10.6pp backlash buffer)",
             xy=(1 + w2/2, 41.0), xytext=(1.45, 48.5),
             arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
             fontsize=7.6, color="#334155",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"))

ax2.set_xticks(xs)
ax2.set_xticklabels(tiers, fontsize=8.2)
ax2.set_ylabel("Bridging Rate (%)", fontsize=9.5)
ax2.set_ylim(0, 62)
ax2.set_title("B. 2024 Feb: Source Neutrality Drives Bridging & Shielding", fontsize=10.2, fontweight="bold", pad=10)
ax2.legend(frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", fontsize=7.8, loc="upper left")

plt.tight_layout(pad=1.6)
plt.savefig("research/community_notes/figures/fig2_topic_and_neutrality_shield.png", dpi=180)
plt.close()
print("Saved Phase 2 figures successfully.")
