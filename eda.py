# ── EDA ──
palette = dict(zip(label_names, plt.cm.tab10.colors))
lengths = df['text'].str.split().str.len()

fig, axes = plt.subplots(1, 3, figsize=(18, 4))

# Class distribution
counts = df['label'].value_counts().sort_index()
axes[0].bar([label_names[i] for i in counts.index], counts.values,
            color=[palette[label_names[i]] for i in counts.index], edgecolor='white')
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 15, str(v), ha='center', fontsize=9)
axes[0].set(title='Class Distribution', xlabel='Emotion', ylabel='Count')

# Text length distribution
for lid, lname in enumerate(label_names):
    axes[1].hist(lengths[df['label'] == lid], bins=30, alpha=0.55,
                 label=lname, color=palette[lname], edgecolor='none')
axes[1].set(title='Text Length by Emotion', xlabel='Word Count', ylabel='Frequency')
axes[1].legend(fontsize=8)

# Boxplot of length per class
data_per_class = [lengths[df['label'] == lid].values for lid in range(len(label_names))]
bp = axes[2].boxplot(data_per_class, patch_artist=True, medianprops=dict(color='white', linewidth=2))
for patch, lname in zip(bp['boxes'], label_names):
    patch.set_facecolor(palette[lname])
axes[2].set_xticks(range(1, len(label_names)+1))
axes[2].set_xticklabels(label_names, rotation=15)
axes[2].set(title='Text Length Spread per Class', ylabel='Word Count')

plt.suptitle('Emotion Dataset — EDA', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# Stats table
stats = df.groupby('label').apply(
    lambda g: pd.Series({
        'emotion':  label_names[g['label'].iloc[0]],
        'count':    len(g),
        'pct':      f"{100*len(g)/len(df):.1f}%",
        'avg_words': f"{g['text'].str.split().str.len().mean():.1f}",
        'med_words': f"{g['text'].str.split().str.len().median():.0f}"
    })
).reset_index(drop=True)
print(stats.to_string(index=False))