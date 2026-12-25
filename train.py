import joblib, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import *

# Data: 10 fitur "mean" agar form aplikasi ringkas. Target: 1 = ganas
d = load_breast_cancer(as_frame=True)
X = d.data[[c for c in d.data.columns if c.startswith("mean ")]]
y = 1 - d.target
print(X.shape, y.value_counts().to_dict(), "missing:", int(X.isna().sum().sum()), "duplikat:", int(X.duplicated().sum()))

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# EDA (hanya data latih)
corr = Xtr.assign(target=ytr).corr()["target"].drop("target").sort_values()
corr.plot.barh(title="Korelasi fitur dengan diagnosis ganas")
plt.tight_layout(); plt.savefig("eda_korelasi.png", dpi=150); plt.close()

cv = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
 "Logistic Regression": (LogisticRegression(max_iter=5000), {"model__C": [0.01, 0.1, 1, 10, 100], "model__class_weight": [None, "balanced"]}),
 "SVM (RBF)": (SVC(), {"model__C": [0.1, 1, 10, 100], "model__gamma": ["scale", 0.01, 0.1], "model__class_weight": [None, "balanced"]}),
 "Random Forest": (RandomForestClassifier(random_state=42), {"model__n_estimators": [100, 300], "model__max_depth": [None, 4, 8], "model__min_samples_leaf": [1, 3]}),
}
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
rows, fitted = [], {}
for name, (m, grid) in models.items():
    pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", m)])
    g = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, refit="f1", n_jobs=-1).fit(Xtr, ytr)
    fitted[name] = g.best_estimator_
    i = g.best_index_
    p = g.predict(Xte)
    s = g.decision_function(Xte) if hasattr(g.best_estimator_, "decision_function") else g.predict_proba(Xte)[:, 1]
    rows.append({"model": name, **{"cv_"+k: g.cv_results_["mean_test_"+k][i] for k in scoring},
      "cv_f1_std": g.cv_results_["std_test_f1"][i],
      "test_accuracy": accuracy_score(yte, p), "test_precision": precision_score(yte, p),
      "test_recall": recall_score(yte, p), "test_f1": f1_score(yte, p), "test_roc_auc": roc_auc_score(yte, s)})
    print(name, g.best_params_, "CM:", confusion_matrix(yte, p).tolist())
    RocCurveDisplay.from_predictions(yte, s, name=name, ax=plt.gca())
plt.title("Kurva ROC (data uji)"); plt.savefig("kurva_roc.png", dpi=150); plt.close()

res = pd.DataFrame(rows).set_index("model")
res.to_csv("hasil_model.csv"); print(res.round(4).T.to_string())
res[["cv_f1", "cv_recall", "cv_roc_auc"]].plot.bar(rot=0, ylim=(0.8, 1.01), title="Perbandingan performa (CV)")
plt.tight_layout(); plt.savefig("perbandingan_model.png", dpi=150); plt.close()

# Pemilihan model berdasarkan CV, bukan data uji
best = res.cv_f1.idxmax()
ConfusionMatrixDisplay.from_estimator(fitted[best], Xte, yte, display_labels=["Jinak", "Ganas"])
plt.title(best); plt.savefig("confusion_matrix.png", dpi=150); plt.close()
imp = permutation_importance(fitted[best], Xte, yte, scoring="f1", n_repeats=30, random_state=42)
s = pd.Series(imp.importances_mean, index=X.columns).sort_values()
s.plot.barh(title="Permutation importance"); plt.tight_layout(); plt.savefig("feature_importance.png", dpi=150)
print("TERBAIK:", best); print(s[::-1].head().round(4))

joblib.dump({"pipeline": fitted[best], "nama": best, "fitur": list(X.columns),
  "rentang": {c: (float(Xtr[c].min()), float(Xtr[c].median()), float(Xtr[c].max())) for c in X}}, "model.joblib")
