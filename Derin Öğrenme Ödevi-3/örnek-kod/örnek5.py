import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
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
target_size = 1

# 2. Eğitim ve Test ayrımı (%80 Eğitim, %20 Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Ölçeklendirme (StandardScaler)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Model mimarisi (Son katmanda softmax)
model = keras.Sequential([
    layers.Input(shape=(input_size,)),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(32, activation='relu'),
    layers.Dense(target_size, activation='softmax')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# 5. Eğitim
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

# 6. Değerlendirme ve metrikler
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
y_pred_probs = np.nan_to_num(model.predict(X_test).flatten(), nan=0.0)
y_pred_binary = (y_pred_probs >= 0.5).astype(int)

y_test_int = y_test.astype(int)
cm = confusion_matrix(y_test_int, y_pred_binary, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

precision = precision_score(y_test_int, y_pred_binary, zero_division=0)
recall = recall_score(y_test_int, y_pred_binary, zero_division=0)
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
f1 = f1_score(y_test_int, y_pred_binary, zero_division=0)

try:
    auc = roc_auc_score(y_test_int, y_pred_probs)
except ValueError:
    auc = 0.5

print(f"\n>> Test Kaybı (Loss)        : {test_loss:.4f}")
print(f">> Test Doğruluğu (Accuracy): %{test_acc * 100:.2f}")
print(f"\nTN={tn}, FP={fp}, FN={fn}, TP={tp}")
print(f"Precision={precision:.4f} | Recall={recall:.4f} | Specificity={specificity:.4f} | F1={f1:.4f} | AUC={auc:.4f}")
print("\n--- Sınıflandırma Raporu ---")
print(classification_report(y_test_int, y_pred_binary, target_names=['Diyabet Yok (0)', 'Diyabet Var (1)'], zero_division=0))

# 7. Görselleştirme
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

ax1.plot(history.history['accuracy'], label='Eğitim Doğruluğu', color='blue', linewidth=2)
ax1.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu', color='orange', linestyle='--', linewidth=2)
ax1.set_title('Model Doğruluk (Softmax)')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Doğruluk')
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.5)

ax2.plot(history.history['loss'], label='Eğitim Kaybı', color='blue', linewidth=2)
ax2.plot(history.history['val_loss'], label='Doğrulama Kaybı', color='orange', linestyle='--', linewidth=2)
ax2.set_title('Model Kayıp (Softmax)')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Kayıp')
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.5)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Diyabet Yok (0)', 'Diyabet Var (1)'])
disp.plot(ax=ax3, cmap='Blues', colorbar=False, values_format='d')
ax3.set_title('Karmaşıklık Matrisi (Softmax)')
ax3.grid(False)

plt.tight_layout()
plt.savefig('softmax_training_history.png', dpi=150)
print("\nGrafik 'softmax_training_history.png' olarak kaydedildi.")
plt.show()