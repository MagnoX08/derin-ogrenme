import glob
import os
import warnings

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import callbacks, layers, models, regularizers


# ==============================================================================
# 1. VERİ YÜKLEME VE TEMİZLİK
# ==============================================================================
def find_dataset_csv():
  exact_path = "/kaggle/input/datasets/uciml/indian-liver-patient-records/indian_liver_patient.csv"
  if os.path.exists(exact_path):
    return exact_path

  for candidate in ["indian_liver_patient.csv", "data.csv"]:
    if os.path.exists(candidate):
      return candidate

  csv_files = glob.glob("/kaggle/input/**/*.csv", recursive=True)
  for path in csv_files:
    try:
      temp = pd.read_csv(path, nrows=5)
      if {"Dataset", "Albumin_and_Globulin_Ratio"}.issubset(set(temp.columns)):
        return path
    except Exception:
      continue

  if csv_files:
    return csv_files[0]
  raise FileNotFoundError("CSV dosyası bulunamadı. Kaggle 'Add Data' kontrol et.")


csv_path = find_dataset_csv()
print(f"Veri kaynağı: {csv_path}")

df = pd.read_csv(csv_path)

# Eksik değer doldurma ve hedef/kategorik dönüşüm
df["Albumin_and_Globulin_Ratio"] = df["Albumin_and_Globulin_Ratio"].fillna(
    df["Albumin_and_Globulin_Ratio"].mean()
)
if "Dataset" in df.columns:
  df.rename(columns={"Dataset": "target"}, inplace=True)

df["target"] = df["target"].map({1: 1, 2: 0})
if df["Gender"].dtype == object:
  df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

df = df.dropna().reset_index(drop=True)

X = df.drop(columns=["target"])
y = df["target"].astype(int)

# ==============================================================================
# 2. EĞİTİM / TEST BÖLÜNME VE DÖNÜŞÜM HATTI (LOG1P + STANDARDSCALER)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Sağa çarpık (ağır kuyruklu) biyokimyasal enzim ve bilirubin sütunları
skewed_cols = [
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkaline_Phosphotase",
    "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase",
]
other_cols = [col for col in X.columns if col not in skewed_cols]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "skewed",
            Pipeline([
                ("log", FunctionTransformer(np.log1p, validate=False)),
                ("scaler", StandardScaler()),
            ]),
            skewed_cols,
        ),
        ("normal", StandardScaler(), other_cols),
    ]
)

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

# ==============================================================================
# 3. KLASİK MAKİNE ÖĞRENMESİ MODELLERİ
# ==============================================================================
ml_models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    ),
    "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance"),
    "SVM (RBF)": SVC(
        kernel="rbf",
        C=1.0,
        class_weight="balanced",
        probability=True,
        random_state=42,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    ),
}

summary_rows = []
trained_models = {}

def evaluate_and_log(name, y_true, y_pred, y_prob):
  cm = confusion_matrix(y_true, y_pred)
  tn, fp, fn, tp = cm.ravel()
  specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

  summary_rows.append({
      "Model": name,
      "Accuracy": round(accuracy_score(y_true, y_pred), 4),
      "Precision (1)": round(precision_score(y_true, y_pred, zero_division=0), 4),
      "Recall (1)": round(recall_score(y_true, y_pred, zero_division=0), 4),
      "Specificity (0)": round(specificity, 4),
      "F1-Score": round(f1_score(y_true, y_pred, zero_division=0), 4),
      "ROC-AUC": round(roc_auc_score(y_true, y_prob), 4),
  })

  print(f"\n==================== {name} ====================")
  print("Confusion Matrix:\n", cm)
  print(classification_report(y_true, y_pred, digits=4))


for name, model in ml_models.items():
  model.fit(X_train_proc, y_train)
  trained_models[name] = model

  y_pred = model.predict(X_test_proc)
  y_prob = model.predict_proba(X_test_proc)[:, 1]
  evaluate_and_log(name, y_test, y_pred, y_prob)

# ==============================================================================
# 4. DERİN ÖĞRENME MODELİ: YAPAY SİNİR AĞI (KERAS ANN)
# ==============================================================================
tf.random.set_seed(42)
np.random.seed(42)

# Sınıf dengesizliği için ağırlık hesabı
classes = np.unique(y_train)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weight_dict = dict(zip(classes, weights))

ann_model = models.Sequential([
    layers.Input(shape=(X_train_proc.shape[1],)),
    layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-3)),
    layers.BatchNormalization(),
    layers.Dropout(0.30),
    layers.Dense(16, activation="relu", kernel_regularizer=regularizers.l2(1e-3)),
    layers.Dropout(0.20),
    layers.Dense(1, activation="sigmoid"),
])

ann_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=[tf.keras.metrics.AUC(name="auc")],
)

early_stop = callbacks.EarlyStopping(
    monitor="val_loss", patience=20, restore_best_weights=True
)
reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_loss", factor=0.5, patience=8, min_lr=1e-5
)

ann_model.fit(
    X_train_proc,
    y_train,
    validation_split=0.20,
    epochs=200,
    batch_size=32,
    class_weight=class_weight_dict,
    callbacks=[early_stop, reduce_lr],
    verbose=0,
)

y_prob_ann = ann_model.predict(X_test_proc, verbose=0).ravel()
y_pred_ann = (y_prob_ann >= 0.50).astype(int)
evaluate_and_log("ANN (Keras Dense)", y_test, y_pred_ann, y_prob_ann)

# ==============================================================================
# 5. TÜM MODELLERİN KARŞILAŞTIRMASI VE KAYIT
# ==============================================================================
results_df = (
    pd.DataFrame(summary_rows)
    .sort_values(by="ROC-AUC", ascending=False)
    .reset_index(drop=True)
)

print("\n==================== GENEL MODEL KARŞILAŞTIRMA ====================")
print(results_df.to_string(index=False))

os.makedirs("artifacts_all", exist_ok=True)
joblib.dump(preprocessor, "artifacts_all/preprocessor.joblib")
for name, model in trained_models.items():
  safe_name = (
      name.lower()
      .replace(" ", "_")
      .replace("(", "")
      .replace(")", "")
  )
  joblib.dump(model, f"artifacts_all/{safe_name}.joblib")

ann_model.save("artifacts_all/ann_keras.keras")
print("\nTüm modeller ve ön işleyici 'artifacts_all/' klasörüne kaydedildi.")