from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import mode
import numpy as np

label_names = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']

models_and_params = {
    'Logistic Regression': {
        'model':  LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial'),
        'params': {'C': [0.1, 1, 10]}
    },
    'Linear SVM': {
        'model':  LinearSVC(max_iter=2000, random_state=42),
        'params': {'C': [0.1, 1, 10]}
    },
    'KNN': {
        'model':  KNeighborsClassifier(n_jobs=-1),
        'params': {'n_neighbors': [5, 11], 'weights': ['uniform', 'distance']}
    },
    'Random Forest': {
        'model':  RandomForestClassifier(random_state=42, n_jobs=-1, n_estimators=100),
        'params': {'max_depth': [10, 20, None]}
    },
}

def metrics(y_true, y_pred):
    return {
        'val_accuracy':  accuracy_score(y_true, y_pred),
        'val_f1_macro':  f1_score(y_true, y_pred, average='macro'),
        'val_precision': precision_score(y_true, y_pred, average='macro'),
        'val_recall':    recall_score(y_true, y_pred, average='macro')
    }

def evaluate_kmeans(X_tr, y_tr, X_vl, y_vl):
    best_acc, best = -1, (None, None)
    for k in [5, 6]:
        km    = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_tr)
        cmap  = np.array([
            mode(y_tr[km.labels_ == c], keepdims=True).mode[0]
            if (km.labels_ == c).sum() else 0 for c in range(k)
        ])
        preds = cmap[km.predict(X_vl)]
        acc   = accuracy_score(y_vl, preds)
        if acc > best_acc:
            best_acc, best = acc, (km, preds)
    return best[0], best[1]


def train_all_models(X_tr, y_tr, X_vl, y_vl, feature_name):
    print(f"\n── {feature_name} ──")
    results = {}

    km, km_preds = evaluate_kmeans(X_tr, np.array(y_tr), X_vl, np.array(y_vl))
    results['KMeans'] = {'best_model': km, 'best_params': {}, 'cv_score': None,
                         'val_preds': km_preds, **metrics(y_vl, km_preds)}

    for name, cfg in models_and_params.items():
        search = GridSearchCV(cfg['model'], cfg['params'],
                              cv=2, scoring='accuracy', n_jobs=-1, verbose=0)
        search.fit(X_tr, y_tr)
        preds = search.best_estimator_.predict(X_vl)
        results[name] = {'best_model': search.best_estimator_,
                         'best_params': search.best_params_,
                         'cv_score': search.best_score_,
                         'val_preds': preds, **metrics(y_vl, preds)}
        print(f"  {name:<22} acc={results[name]['val_accuracy']:.4f}  f1={results[name]['val_f1_macro']:.4f}")

    return results

def weighted_ensemble_predict(results, X, y_true):
    all_probas, weights = [], []

    for name, res in results.items():
        model, weight = res['best_model'], res['val_accuracy']
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)
        elif hasattr(model, 'decision_function'):
            dec = model.decision_function(X)
            dec -= dec.min(axis=1, keepdims=True)
            proba = dec / (dec.sum(axis=1, keepdims=True) + 1e-8)
        else:
            proba = np.eye(len(label_names))[model.predict(X)]

        all_probas.append(weight * proba)
        weights.append(weight)

    ensemble_preds = np.argmax(sum(all_probas) / sum(weights), axis=1)
    ensemble_acc = accuracy_score(y_true, ensemble_preds)
    print(f"Ensemble Accuracy: {ensemble_acc:.4f}")
    print(classification_report(y_true, ensemble_preds, target_names=label_names))
    return ensemble_preds, ensemble_acc