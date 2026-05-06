palette = plt.cm.tab10.colors
EMOTION_COLORS = {name: palette[i] for i, name in enumerate(label_names)}

# ════════════════════════════════════════════════════
# 1. CONFUSION MATRICES — BoW vs TF-IDF (best model)
# ════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (title, results, X_te) in zip(axes, [
    ('BoW — Logistic Regression',   bow_results,   X_test_bow),
    ('TF-IDF — Logistic Regression', tfidf_results, X_test_tfidf)
]):
    preds = results['Logistic Regression']['best_model'].predict(X_te)
    ConfusionMatrixDisplay.from_predictions(y_test, preds, display_labels=label_names,
                                            ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.tick_params(axis='x', rotation=40)
fig.suptitle('Confusion Matrices', fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# ════════════════════════════════════════════════════
# 2. PCA EXPLAINED VARIANCE + PCA DIM SWEEP
# ════════════════════════════════════════════════════
pca_sweep_results = {}
for n in [32, 64, 128, 256, 512]:
    p = PCA(n_components=n, random_state=42).fit(train_cls_n)
    X_tr = p.fit_transform(train_cls_n)
    X_vl = p.transform(val_cls_n)
    lr   = LogisticRegression(C=1, max_iter=500).fit(X_tr, train_labels)
    pca_sweep_results[n] = {'var': p.explained_variance_ratio_.sum(), 'acc': lr.score(X_vl, val_labels)}

fig, axes = plt.subplots(1, 3, figsize=(18, 4))

for ax, (pca_obj, title) in zip(axes[:2], [(pca, 'CLS Embeddings'), (pca_mean, 'Mean Pooled')]):
    cumvar = np.cumsum(pca_obj.explained_variance_ratio_)
    ax.plot(cumvar, color='steelblue', linewidth=2)
    ax.axhline(0.95, color='tomato', linestyle='--', label='95% threshold')
    idx_95 = np.searchsorted(cumvar, 0.95)
    ax.axvline(idx_95, color='tomato', linestyle=':', alpha=0.6)
    ax.fill_between(range(len(cumvar)), cumvar, alpha=0.15, color='steelblue')
    ax.set_title(f'PCA Variance — {title}', fontweight='bold')
    ax.set_xlabel('Components'); ax.set_ylabel('Cumulative Variance')
    ax.legend(); ax.set_ylim(0, 1.05)

ax = axes[2]
dims = list(pca_sweep_results.keys())
accs = [pca_sweep_results[d]['acc'] for d in dims]
vars_ = [pca_sweep_results[d]['var'] for d in dims]
ax2 = ax.twinx()
ax.plot(dims, accs,  'o-', color='steelblue', label='Val Accuracy', linewidth=2)
ax2.plot(dims, vars_, 's--', color='coral',   label='Variance Retained', linewidth=2)
ax.set_xlabel('PCA Components'); ax.set_ylabel('Val Accuracy', color='steelblue')
ax2.set_ylabel('Variance Retained', color='coral')
ax.set_title('PCA Dim Sweep — CLS Embeddings', fontweight='bold')
lines1, l1 = ax.get_legend_handles_labels()
lines2, l2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, l1 + l2, loc='lower right')
plt.tight_layout()
plt.show()

# ════════════════════════════════════════════════════
# 3. t-SNE — CLS Embeddings
# ════════════════════════════════════════════════════
N = 800
emb_2d = TSNE(n_components=2, random_state=42, perplexity=40, n_iter=1000).fit_transform(train_cls_pca[:N])
fig, ax = plt.subplots(figsize=(9, 7))
for i, name in enumerate(label_names):
    mask = np.array(train_labels[:N]) == i
    ax.scatter(emb_2d[mask, 0], emb_2d[mask, 1], label=name,
               color=EMOTION_COLORS[name], alpha=0.65, s=18, edgecolors='none')
ax.legend(title='Emotion', bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=9)
ax.set_title('t-SNE — CLS Embeddings (800 samples)', fontsize=13, fontweight='bold')
ax.axis('off')
plt.tight_layout()
plt.show()

# ════════════════════════════════════════════════════
# 4. ALL MODELS × ALL FEATURE TYPES — grouped bar
# ════════════════════════════════════════════════════
all_results = {'BoW': bow_results, 'TF-IDF': tfidf_results,
               'GloVe': glove_results, 'CLS': cls_results, 'Mean': mean_results}
model_names = list(bow_results.keys())
x = np.arange(len(model_names))
width = 0.15

fig, ax = plt.subplots(figsize=(14, 5))
for i, (feat, res) in enumerate(all_results.items()):
    accs = [res[m]['val_accuracy'] for m in model_names]
    bars = ax.bar(x + (i - 2) * width, accs, width, label=feat, color=palette[i], alpha=0.88)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f'{acc:.2f}', ha='center', va='bottom', fontsize=6.5, rotation=90)

ax.set_xticks(x); ax.set_xticklabels(model_names, rotation=15, ha='right')
ax.set_ylabel('Validation Accuracy'); ax.set_ylim(0, 1.05)
ax.set_title('Model Accuracy Across All Feature Types', fontsize=13, fontweight='bold')
ax.legend(title='Features', bbox_to_anchor=(1.01, 1), loc='upper left')
plt.tight_layout()
plt.show()

# ════════════════════════════════════════════════════
# 5. MACRO F1 HEATMAP — models × features
# ════════════════════════════════════════════════════
f1_matrix = np.array([[res[m]['val_f1_macro'] for m in model_names] for res in all_results.values()])
fig, ax = plt.subplots(figsize=(10, 4))
im = ax.imshow(f1_matrix, cmap='YlGn', aspect='auto', vmin=0, vmax=1)
ax.set_xticks(range(len(model_names))); ax.set_xticklabels(model_names, rotation=20, ha='right')
ax.set_yticks(range(len(all_results))); ax.set_yticklabels(list(all_results.keys()))
for i in range(len(all_results)):
    for j in range(len(model_names)):
        ax.text(j, i, f'{f1_matrix[i, j]:.2f}', ha='center', va='center', fontsize=9,
                color='black' if f1_matrix[i, j] < 0.7 else 'white')
plt.colorbar(im, ax=ax, label='Macro F1')
ax.set_title('Macro F1 — Models × Feature Types', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

# ════════════════════════════════════════════════════
# 6. WORD CLOUDS per emotion
# ════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for idx, (lid, lname) in enumerate(enumerate(label_names)):
    text = ' '.join(X_train[i] for i, l in enumerate(y_train) if l == lid)
    wc = WordCloud(width=500, height=350, background_color='white',
                   colormap='plasma', max_words=120).generate(text)
    ax = axes[idx // 3][idx % 3]
    ax.imshow(wc, interpolation='bilinear')
    ax.set_title(lname.capitalize(), fontsize=13, fontweight='bold',
                 color=EMOTION_COLORS[lname])
    ax.axis('off')
fig.suptitle('Word Clouds per Emotion', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# ════════════════════════════════════════════════════
# 7. CLASS DISTRIBUTION + TEXT LENGTH SIDE BY SIDE
# ════════════════════════════════════════════════════
counts = Counter(y)
lengths = [len(t.split()) for t in X]

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

ax = axes[0]
bars = ax.bar([label_names[i] for i in sorted(counts)],
              [counts[i] for i in sorted(counts)],
              color=[EMOTION_COLORS[label_names[i]] for i in sorted(counts)], edgecolor='white')
for bar, count in zip(bars, [counts[i] for i in sorted(counts)]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
            str(count), ha='center', fontsize=9)
ax.set_title('Class Distribution', fontsize=12, fontweight='bold')
ax.set_ylabel('Count'); ax.set_xlabel('Emotion')

ax = axes[1]
for lid, lname in enumerate(label_names):
    cl = [lengths[i] for i, l in enumerate(y) if l == lid]
    ax.hist(cl, bins=30, alpha=0.55, label=lname, color=EMOTION_COLORS[lname], edgecolor='none')
ax.set_title('Text Length Distribution per Class', fontsize=12, fontweight='bold')
ax.set_xlabel('Word Count'); ax.set_ylabel('Frequency')
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# ════════════════════════════════════════════════════
# 8. ENSEMBLE SUMMARY — final comparison table
# ════════════════════════════════════════════════════
ens_data = {
    'BoW':    bow_ens_acc,
    'TF-IDF': tfidf_ens_acc,
    'CLS':    cls_ens_acc,
    'Mean':   mean_ens_acc
}
fig, ax = plt.subplots(figsize=(7, 3.5))
feat_names = list(ens_data.keys())
ens_accs   = list(ens_data.values())
bars = ax.barh(feat_names, ens_accs, color=[palette[i] for i in range(len(feat_names))],
               edgecolor='white', height=0.5)
for bar, acc in zip(bars, ens_accs):
    ax.text(acc + 0.003, bar.get_y() + bar.get_height()/2,
            f'{acc:.4f}', va='center', fontsize=10, fontweight='bold')
ax.set_xlim(0, 1.05)
ax.set_xlabel('Ensemble Accuracy')
ax.set_title('Weighted Ensemble — Final Accuracy by Feature Type', fontsize=12, fontweight='bold')
ax.axvline(max(ens_accs), linestyle='--', color='gray', alpha=0.5)
plt.tight_layout()
plt.show()