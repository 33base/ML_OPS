import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

# 1. Готуємо дані (X - вхід, y - вихід)
# Вчимо модель, що y = 2x + 1
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([3, 5, 7, 9, 11])

# 2. Тренуємо модель
print("Training model...")
model = LinearRegression()
model.fit(X, y)

# 3. Перевірка
test_val = 10
prediction = model.predict([[test_val]])[0]
print(f"Test prediction for {test_val}: {prediction} (Expected: 21)")

# 4. Зберігаємо файл моделі (Artifact)
joblib.dump(model, 'model.joblib')
print("Model saved to 'model.joblib'")