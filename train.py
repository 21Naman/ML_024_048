import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from wordcloud import WordCloud
from collections import Counter
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV

# ── PCA + Model Training ──
def fit_pca_and_train(train, val, test, labels_tr, labels_val, name, n_components=128):
    pca = PCA(n_components=n_components, random_state=42)
    tr, vl, te = pca.fit_transform(train), pca.transform(val), pca.transform(test)
    results = train_all_models(tr, labels_tr, vl, labels_val, feature_name=name)
    return pca, tr, vl, te, results

pca,      train_cls_pca,  val_cls_pca,  test_cls_pca,  cls_results  = fit_pca_and_train(train_cls_n,  val_cls_n,  test_cls_n,  train_labels, val_labels, "CLS Embeddings (DistilBERT)")
pca_mean, train_mean_pca, val_mean_pca, test_mean_pca, mean_results = fit_pca_and_train(train_mean_n, val_mean_n, test_mean_n, train_labels, val_labels, "Mean Pooled Embeddings (DistilBERT)")

bow_results   = train_all_models(X_train_bow,   y_train, X_val_bow,   y_val, feature_name="Bag-of-Words")
tfidf_results = train_all_models(X_train_tfidf, y_train, X_val_tfidf, y_val, feature_name="TF-IDF")

# ── GloVe ──
glove_model = gensim_api.load('glove-wiki-gigaword-50')

def embed_glove(texts, model, dim=50):
    return np.vstack([
        np.mean([model[w] for w in t.lower().split() if w in model] or [np.zeros(dim)], axis=0)
        for t in texts
    ])

GLOVE_CACHE = 'glove_embeddings.pkl'
if os.path.exists(GLOVE_CACHE):
    with open(GLOVE_CACHE, 'rb') as f:
        d = pickle.load(f)
    X_train_glove, X_val_glove, X_test_glove = d['train'], d['val'], d['test']
else:
    X_train_glove = embed_glove(X_train_clean, glove_model)
    X_val_glove   = embed_glove(X_val_clean,   glove_model)
    X_test_glove  = embed_glove(X_test_clean,  glove_model)
    with open(GLOVE_CACHE, 'wb') as f:
        pickle.dump({'train': X_train_glove, 'val': X_val_glove, 'test': X_test_glove}, f)

glove_results = train_all_models(X_train_glove, y_train, X_val_glove, y_val, feature_name="GloVe 50d")

# ── Ensembles ──
cls_ens_preds,   cls_ens_acc   = weighted_ensemble_predict(cls_results,   val_cls_pca,  val_labels)
mean_ens_preds,  mean_ens_acc  = weighted_ensemble_predict(mean_results,  val_mean_pca, val_labels)
bow_ens_preds,   bow_ens_acc   = weighted_ensemble_predict(bow_results,   X_test_bow,   y_test)
tfidf_ens_preds, tfidf_ens_acc = weighted_ensemble_predict(tfidf_results, X_test_tfidf, y_test)

#cross embedding ensemble 
def cross_embedding_ensemble(all_results_and_X, y_true):
    all_probas, weights = [], []
    for results, X in all_results_and_X:
        for name, res in results.items():
            model = res['best_model']
            w = res['val_accuracy']
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X)
            elif hasattr(model, 'decision_function'):
                dec = model.decision_function(X)
                dec -= dec.min(axis=1, keepdims=True)
                proba = dec / (dec.sum(axis=1, keepdims=True) + 1e-8)
            else:
                proba = np.eye(len(label_names))[model.predict(X)]
            all_probas.append(w * proba)
            weights.append(w)
    final_preds = np.argmax(sum(all_probas) / sum(weights), axis=1)
    print(f"Cross-Embedding Ensemble Accuracy: {accuracy_score(y_true, final_preds):.4f}")
    print(classification_report(y_true, final_preds, target_names=label_names))

cross_embedding_ensemble([
    (cls_results,   val_cls_pca),
    (mean_results,  val_mean_pca),
    (bow_results,   X_val_bow),
    (tfidf_results, X_val_tfidf),
    (glove_results, X_val_glove),
], val_labels)