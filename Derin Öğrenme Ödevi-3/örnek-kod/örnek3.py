import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from tensorflow import keras
from tensorflow.keras import layers

# 1. Veri setini yükle ve encode et
df = pd.read_csv('diabetes_prediction_dataset.csv')
df_encoded = pd.get_dummies(df, columns=['gender', 'smoking_history'], drop_first=True)

X = df_encoded.drop(columns=['diabetes']).values.astype(np.float32)
y = df_encoded['diabetes'].values.astype(np.float32)
input_size = X.shape[1]

# 2. 5 K-Fold kurulumu
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_probs = np.zeros(len(y), dtype=np.float32)
fold_histories = []

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
    print(f"\n--- Fold {fold}/5 Eğitiliyor ---")
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    model = keras.Sequential([
        layers.Input(shape=(input_size,)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    history = model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.2,
        verbose=0
    )
    fold_histories.append(history.history)
    oof_probs[val_idx] = model.predict(X_val, verbose=0).flatten()

# 3. Tüm 5 fold birleşik sonucu ve metrikler
y_true_int = y.astype(int)
y_pred = (oof_probs >= 0.5).astype(int)
cm = confusion_matrix(y_true_int, y_pred)
tn, fp, fn, tp = cm.ravel()

precision = precision_score(y_true_int, y_pred, zero_division=0)
recall = recall_score(y_true_int, y_pred, zero_division=0)
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
f1 = f1_score(y_true_int, y_pred, zero_division=0)
auc = roc_auc_score(y_true_int, oof_probs)

print(f"\nTN={tn}, FP={fp}, FN={fn}, TP={tp}")
print(f"Precision={precision:.4f} | Recall={recall:.4f} | Specificity={specificity:.4f} | F1={f1:.4f} | AUC={auc:.4f}")
print("\n--- Sınıflandırma Raporu ---")
print(classification_report(y_true_int, y_pred, target_names=['Diyabet Yok (0)', 'Diyabet Var (1)']))

# 4. Görselleştirme (Fold ortalaması Doğruluk, Kayıp ve Confusion Matrix)
mean_acc = np.mean([h['accuracy'] for h in fold_histories], axis=0)
mean_val_acc = np.mean([h['val_accuracy'] for h in fold_histories], axis=0)
mean_loss = np.mean([h['loss'] for h in fold_histories], axis=0)
mean_val_loss = np.mean([h['val_loss'] for h in fold_histories], axis=0)

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

ax1.plot(mean_acc, label='Ort. Eğitim Doğruluğu', color='blue', linewidth=2)
ax1.plot(mean_val_acc, label='Ort. Doğrulama Doğruluğu', color='orange', linestyle='--', linewidth=2)
ax1.set_title('5-Fold Ortalama Doğruluk (Accuracy)')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Doğruluk')
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.5)

ax2.plot(mean_loss, label='Ort. Eğitim Kaybı', color='blue', linewidth=2)
ax2.plot(mean_val_loss, label='Ort. Doğrulama Kaybı', color='orange', linestyle='--', linewidth=2)
ax2.set_title('5-Fold Ortalama Kayıp (Loss)')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Kayıp')
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.5)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Diyabet Yok (0)', 'Diyabet Var (1)'])
disp.plot(ax=ax3, cmap='Blues', colorbar=False, values_format='d')
ax3.set_title('5-Fold Birleşik Karmaşıklık Matrisi')
ax3.grid(False)

plt.tight_layout()
plt.savefig('kfold_training_history.png', dpi=150)
print("\nGrafik 'kfold_training_history.png' olarak kaydedildi.")
plt.show()