import numpy as np
from sklearn.linear_model import LinearRegression

# 1. Sample training data: Hours studied (X) vs. Exam score (y)
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([50, 55, 65, 70, 80])

# 2. Create and train a Linear Regression model
model = LinearRegression()
model.fit(X, y)

# 3. Predict the score for 6 hours of studying
hours = np.array([[6]])
predicted_score = model.predict(hours)

print(
    f"Estimated score after {hours[0][0]} hours of studying:"
    f" {predicted_score[0]:.1f}"
)
