"""
MODULE 2 — Semantic Continuity Analysis
Task   : Sentence-to-sentence coherence flow analysis via cosine similarity
Dataset: Coherence_bert_cls_embeddings_in_.csv
         Uses pre-computed 768-dim BERT CLS embeddings directly.

Pipeline:
    Paragraph → Sentence Embeddings → Cosine Similarity (adjacent pairs)
    → Continuity Scores → Coherence Break Detection → Heatmap Visualisation

No model training required — fully interpretable analysis layer.

Requirements:
    pip install scikit-learn pandas numpy matplotlib seaborn
"""

# ─── IMPORTS ───────────────────────────────────────────────────────────────────
import ast
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings('ignore')

print("=" * 65)
print("  MODULE 2 — Semantic Continuity Analysis")
print("=" * 65)

# ─── STEP 1 — LOAD & PARSE EMBEDDINGS ────────────────────────────────────────
print("\n[STEP 1] Loading dataset and parsing BERT embeddings...")
df = pd.read_csv("Coherence_bert_cls_embeddings_in_.csv")
print(f"  Rows: {df.shape[0]}  |  Paragraphs: {df['para_id'].nunique()}")

# Parse embedding strings to numpy arrays
print("  Parsing 768-dim embeddings...")
df['emb_vec'] = df['embedding'].apply(
    lambda x: np.array(ast.literal_eval(x), dtype=np.float32)
)
print("  Done.")

# ─── STEP 2 — GROUP BY PARAGRAPH ─────────────────────────────────────────────
print("\n[STEP 2] Grouping sentences by paragraph...")
paragraph_groups = df.groupby("para_id")
print(f"  Total paragraphs : {len(paragraph_groups)}")

# ─── STEP 3 — COMPUTE ADJACENT SENTENCE SIMILARITIES ────────────────────────
print("\n[STEP 3] Computing adjacent sentence cosine similarity...")

BREAK_THRESHOLD    = 0.30   # below this → coherence break
STRONG_THRESHOLD   = 0.80   # above this → strong continuity
MODERATE_LOW       = 0.50   # moderate lower bound

all_similarity_data = []    # for aggregate analysis

for para_id, group in paragraph_groups:
    group     = group.reset_index(drop=True)
    sentences = group['sentence'].tolist()
    label     = group['label'].iloc[0]
    n         = len(sentences)

    if n < 2:
        continue

    sims = []
    for i in range(n - 1):
        sim = cosine_similarity(
            [group['emb_vec'].iloc[i]],
            [group['emb_vec'].iloc[i + 1]]
        )[0][0]
        sims.append(float(sim))

    all_similarity_data.append({
        'para_id'       : para_id,
        'label'         : label,
        'n_sentences'   : n,
        'similarities'  : sims,
        'mean_sim'      : np.mean(sims),
        'min_sim'       : np.min(sims),
        'max_sim'       : np.max(sims),
        'std_sim'       : np.std(sims),
        'n_breaks'      : sum(1 for s in sims if s < BREAK_THRESHOLD),
        'n_strong'      : sum(1 for s in sims if s > STRONG_THRESHOLD),
    })

sim_df = pd.DataFrame(all_similarity_data)
print(f"  Processed {len(sim_df)} paragraphs.")

# ─── STEP 4 — AGGREGATE ANALYSIS ─────────────────────────────────────────────
print("\n[STEP 4] Aggregate Statistics by Coherence Class...")

agg = sim_df.groupby('label').agg(
    mean_similarity=('mean_sim', 'mean'),
    std_similarity =('std_sim',  'mean'),
    avg_breaks     =('n_breaks', 'mean'),
    avg_strong     =('n_strong', 'mean'),
    para_count     =('para_id',  'count'),
).round(4)

label_map = {1: "Class 1 (High)", 2: "Class 2 (Mid)", 3: "Class 3 (Low)"}
agg.index = [label_map.get(i, i) for i in agg.index]

print("\n" + "=" * 65)
print("  SEMANTIC CONTINUITY — CLASS-LEVEL SUMMARY")
print("=" * 65)
print(agg.to_string())
print("\n  Interpretation:")
print("  • mean_similarity : avg cosine sim between adjacent sentences")
print("  • avg_breaks      : avg number of sim < 0.30 pairs per paragraph")
print("  • avg_strong      : avg number of sim > 0.80 pairs per paragraph")

# ─── STEP 5 — VISUALISATION ───────────────────────────────────────────────────
print("\n[STEP 5] Generating visualisations...")

# ── Plot A: Mean similarity distribution per class ────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Module 2 — Semantic Continuity Analysis", fontsize=14, fontweight='bold')

# Violin plot — similarity distribution per class
class_data  = [sim_df[sim_df['label'] == c]['mean_sim'].values for c in [1, 2, 3]]
class_labels = ['Class 1\n(High)', 'Class 2\n(Mid)', 'Class 3\n(Low)']
colors = ['#2196F3', '#FF9800', '#F44336']

parts = axes[0, 0].violinplot(class_data, positions=[1, 2, 3], showmedians=True)
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(colors[i]); pc.set_alpha(0.7)
axes[0, 0].set_xticks([1, 2, 3])
axes[0, 0].set_xticklabels(class_labels)
axes[0, 0].set_title("Mean Sentence Similarity Distribution by Class")
axes[0, 0].set_ylabel("Mean Cosine Similarity")
axes[0, 0].set_ylim(0, 1)
axes[0, 0].axhline(STRONG_THRESHOLD, color='green',  ls='--', alpha=0.6, label='Strong (0.80)')
axes[0, 0].axhline(BREAK_THRESHOLD,  color='red',    ls='--', alpha=0.6, label='Break (0.30)')
axes[0, 0].legend(fontsize=8)

# Bar chart — avg coherence breaks per class
avg_breaks = [sim_df[sim_df['label'] == c]['n_breaks'].mean() for c in [1, 2, 3]]
bars = axes[0, 1].bar(class_labels, avg_breaks, color=colors, alpha=0.8)
axes[0, 1].set_title("Avg Coherence Breaks per Paragraph by Class")
axes[0, 1].set_ylabel("Avg # Breaks (sim < 0.30)")
for bar, val in zip(bars, avg_breaks):
    axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=10)

# Scatter: mean_sim vs std_sim coloured by class
for c, col, lbl in zip([1, 2, 3], colors, class_labels):
    sub = sim_df[sim_df['label'] == c]
    axes[1, 0].scatter(sub['mean_sim'], sub['std_sim'], c=col, alpha=0.5, s=25, label=lbl)
axes[1, 0].set_title("Mean vs Std of Sentence Similarity")
axes[1, 0].set_xlabel("Mean Cosine Similarity"); axes[1, 0].set_ylabel("Std Dev")
axes[1, 0].legend(fontsize=8)

# Histogram — similarity value distribution across all pairs
all_sims_flat = [s for row in sim_df['similarities'] for s in row]
axes[1, 1].hist(all_sims_flat, bins=40, color='steelblue', edgecolor='white', alpha=0.85)
axes[1, 1].axvline(STRONG_THRESHOLD, color='green', ls='--', lw=1.5, label='Strong threshold (0.80)')
axes[1, 1].axvline(BREAK_THRESHOLD,  color='red',   ls='--', lw=1.5, label='Break threshold  (0.30)')
axes[1, 1].set_title("Distribution of All Adjacent Sentence Similarities")
axes[1, 1].set_xlabel("Cosine Similarity"); axes[1, 1].set_ylabel("Count")
axes[1, 1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("module2_aggregate_analysis.png", dpi=150, bbox_inches='tight')
print("  Saved: module2_aggregate_analysis.png")

# ── Plot B: Similarity heatmaps for 3 sample paragraphs (one per class) ───────
sample_paras = {}
for c in [1, 2, 3]:
    candidates = sim_df[(sim_df['label'] == c) & (sim_df['n_sentences'] >= 4)]
    if len(candidates) > 0:
        sample_paras[c] = candidates.iloc[0]['para_id']

fig2, axes2 = plt.subplots(1, 3, figsize=(16, 5))
fig2.suptitle("Module 2 — Coherence Flow Heatmaps (Sample Paragraphs)",
               fontsize=13, fontweight='bold')

for ax, (c, pid) in zip(axes2, sample_paras.items()):
    grp      = df[df['para_id'] == pid].reset_index(drop=True)
    embs     = np.stack(grp['emb_vec'].values)
    sim_mat  = cosine_similarity(embs)
    n        = len(grp)
    labels_y = [f"S{i+1}" for i in range(n)]

    mask  = np.zeros_like(sim_mat, dtype=bool)
    np.fill_diagonal(mask, True)          # grey out diagonal
    annot = np.where(mask, np.nan, sim_mat)

    sns.heatmap(
        sim_mat, ax=ax, annot=(n <= 10),
        fmt=".2f" if n <= 10 else "",
        cmap="YlOrRd", vmin=0, vmax=1,
        xticklabels=labels_y, yticklabels=labels_y,
        linewidths=0.4, linecolor='white',
        mask=mask if n > 10 else np.zeros_like(sim_mat, dtype=bool)
    )
    ax.set_title(f"Para {pid}  |  {label_map.get(c, c)}\n"
                 f"({n} sentences, mean sim={sim_df[sim_df['para_id']==pid]['mean_sim'].values[0]:.3f})")
    ax.set_xlabel("Sentence Index"); ax.set_ylabel("Sentence Index")

plt.tight_layout()
plt.savefig("module2_similarity_heatmaps.png", dpi=150, bbox_inches='tight')
print("  Saved: module2_similarity_heatmaps.png")

# ── Plot C: Coherence flow line chart for the same sample paragraphs ──────────
fig3, axes3 = plt.subplots(1, 3, figsize=(16, 4))
fig3.suptitle("Module 2 — Coherence Flow (Adjacent Similarity)",
               fontsize=13, fontweight='bold')

for ax, (c, pid) in zip(axes3, sample_paras.items()):
    row  = sim_df[sim_df['para_id'] == pid].iloc[0]
    sims = row['similarities']
    xs   = [f"S{i+1}→S{i+2}" for i in range(len(sims))]

    ax.plot(xs, sims, 'o-', color=colors[c-1], lw=2, markersize=7)
    ax.axhline(STRONG_THRESHOLD, color='green', ls='--', alpha=0.6, lw=1.2,
               label='Strong (0.80)')
    ax.axhline(BREAK_THRESHOLD,  color='red',   ls='--', alpha=0.6, lw=1.2,
               label='Break (0.30)')
    ax.fill_between(range(len(sims)), sims, BREAK_THRESHOLD,
                    where=[s < BREAK_THRESHOLD for s in sims],
                    color='red', alpha=0.2, label='Break zone')
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Para {pid}  |  {label_map.get(c, c)}")
    ax.set_xlabel("Sentence Transition"); ax.set_ylabel("Cosine Similarity")
    ax.tick_params(axis='x', rotation=35)
    ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig("module2_coherence_flow.png", dpi=150, bbox_inches='tight')
print("  Saved: module2_coherence_flow.png")

# ─── STEP 6 — SAVE RESULTS CSV ───────────────────────────────────────────────
output_cols = ['para_id', 'label', 'n_sentences', 'mean_sim',
               'min_sim', 'max_sim', 'std_sim', 'n_breaks', 'n_strong']
sim_df[output_cols].to_csv("module2_similarity_results.csv", index=False)
print("  Saved: module2_similarity_results.csv")

print("\n" + "=" * 65)
print("  MODULE 2 COMPLETE")
print("=" * 65)
print(f"\n  Total paragraphs analysed : {len(sim_df)}")
print(f"  Total adjacent pairs      : {sum(len(r) for r in sim_df['similarities'])}")
print(f"  Overall mean similarity   : {np.mean(all_sims_flat):.4f}")
print(f"  Coherence breaks (< 0.30) : "
      f"{sum(1 for s in all_sims_flat if s < BREAK_THRESHOLD)} pairs")
print(f"  Strong continuity (>0.80) : "
      f"{sum(1 for s in all_sims_flat if s > STRONG_THRESHOLD)} pairs")
print("\n  Key finding: Higher-coherence classes should show higher mean")
print("  similarity and fewer coherence breaks — compare against Class labels.")
