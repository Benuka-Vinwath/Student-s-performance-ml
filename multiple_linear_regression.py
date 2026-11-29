
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. CREATE THE DATASET
# ==========================================

# Features: Study Hours, Sleep Hours, Practice Hours
# These are synthetic examples for learning purposes.

X = np.array([
    [2, 6, 1],
    [3, 7, 2],
    [4, 6, 3],
    [5, 8, 2],
    [6, 7, 4],
    [7, 8, 3],
    [8, 7, 5],
    [9, 8, 4]
], dtype=float)

# Target: Exam Scores
Y = np.array([40, 48, 55, 65, 75, 80, 90, 95], dtype=float)


print("=" * 50)
print("MULTIPLE LINEAR REGRESSION")
print("=" * 50)

print("\nOriginal Features:")
print(X)

print("\nActual Exam Scores:")
print(Y)

print("\nDataset Shape:", X.shape)
print("Number of Students:", X.shape[0])
print("Number of Features:", X.shape[1])


# ==========================================
# 2. SPLIT DATA INTO TRAINING AND TESTING SETS
# ==========================================

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.25,
    random_state=42
)

print("\n========== DATA SPLIT ==========")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ==========================================
# 3. FEATURE SCALING
# ==========================================

# Create the scaler
scaler = StandardScaler()

# Fit the scaler ONLY on training data
X_train_scaled = scaler.fit_transform(X_train)

# Transform testing data using the same scaler
X_test_scaled = scaler.transform(X_test)

print("\n========== FEATURE SCALING ==========")

print("\nScaled Training Features:")
print(X_train_scaled)

print("\nScaled Testing Features:")
print(X_test_scaled)


# ==========================================
# 4. PREDICTION FUNCTION
# ==========================================

def predict(X, weights, bias):
    return np.dot(X, weights) + bias


# ==========================================
# 5. COST FUNCTION (MEAN SQUARED ERROR)
# ==========================================

def compute_cost(X, Y, weights, bias):

    predictions = predict(X, weights, bias)

    errors = predictions - Y

    squared_errors = errors ** 2

    mse = np.mean(squared_errors)

    return mse


# ==========================================
# 6. GRADIENT DESCENT
# ==========================================

def gradient_descent(
    X,
    Y,
    weights,
    bias,
    learning_rate,
    iterations
):

    n = len(Y)

    cost_history = []

    for i in range(iterations):

        # Calculate predictions
        predictions = predict(X, weights, bias)

        # Calculate prediction errors
        errors = predictions - Y

        # Calculate gradients
        dw = (2 / n) * np.dot(X.T, errors)

        db = (2 / n) * np.sum(errors)

        # Update weights and bias
        weights = weights - learning_rate * dw

        bias = bias - learning_rate * db

        # Reuse this iteration's errors instead of a second forward pass;
        # cost is therefore measured just before the update.
        cost = np.mean(errors ** 2)

        cost_history.append(cost)

        # Display progress every 100 iterations
        if i % 100 == 0:
            print(f"Iteration {i}: MSE = {cost:.4f}")

    return weights, bias, cost_history


# ==========================================
# 7. INITIALIZE MODEL PARAMETERS
# ==========================================

weights = np.zeros(X_train_scaled.shape[1])

bias = 0.0

print("\n========== MODEL TRAINING ==========")

print("Initial Weights:", weights)
print("Initial Bias:", bias)


# ==========================================
# 8. TRAIN THE MODEL
# ==========================================

weights, bias, cost_history = gradient_descent(
    X_train_scaled,
    Y_train,
    weights,
    bias,
    learning_rate=0.01,
    iterations=2000
)


# ==========================================
# 9. DISPLAY TRAINED MODEL
# ==========================================

print("\n========== TRAINED MODEL ==========")

print("Final Weights:", weights)
print("Final Bias:", bias)

print("\nModel Equation:")

print(
    f"Predicted Score = "
    f"{weights[0]:.4f} * Scaled Study Hours + "
    f"{weights[1]:.4f} * Scaled Sleep Hours + "
    f"{weights[2]:.4f} * Scaled Practice Hours + "
    f"{bias:.4f}"
)


# ==========================================
# 10. EVALUATE MODEL PERFORMANCE
# ==========================================

# Predictions on training data
train_predictions = predict(
    X_train_scaled,
    weights,
    bias
)

# Predictions on testing data
test_predictions = predict(
    X_test_scaled,
    weights,
    bias
)

# Calculate Mean Squared Error
train_mse = compute_cost(
    X_train_scaled,
    Y_train,
    weights,
    bias
)

test_mse = compute_cost(
    X_test_scaled,
    Y_test,
    weights,
    bias
)

# Calculate Root Mean Squared Error
train_rmse = np.sqrt(train_mse)

test_rmse = np.sqrt(test_mse)


print("\n========== MODEL EVALUATION ==========")

print(f"Training MSE:  {train_mse:.4f}")
print(f"Testing MSE:   {test_mse:.4f}")

print(f"Training RMSE: {train_rmse:.4f}")
print(f"Testing RMSE:  {test_rmse:.4f}")


# ==========================================
# 11. COMPARE ACTUAL AND PREDICTED TEST SCORES
# ==========================================

print("\n========== TEST PREDICTIONS ==========")

for i in range(len(Y_test)):

    actual = Y_test[i]

    predicted = test_predictions[i]

    absolute_error = abs(actual - predicted)

    print(f"\nStudent {i + 1}")

    print(f"Actual Score:    {actual:.2f}")

    print(f"Predicted Score: {predicted:.2f}")

    print(f"Absolute Error:  {absolute_error:.2f}")


# ==========================================
# 12. PREDICT A NEW STUDENT'S SCORE
# ==========================================

# Features: Study Hours, Sleep Hours, Practice Hours
new_student = np.array([[5, 7, 3]], dtype=float)

# Scale the new student's features using the fitted scaler
new_student_scaled = scaler.transform(new_student)

# Predict the exam score
new_student_prediction = predict(
    new_student_scaled,
    weights,
    bias
)

print("\n========== NEW STUDENT PREDICTION ==========")

print("Study Hours:", new_student[0][0])

print("Sleep Hours:", new_student[0][1])

print("Practice Hours:", new_student[0][2])

print(
    f"Predicted Exam Score: "
    f"{new_student_prediction[0]:.2f}"
)

print("\n" + "=" * 50)
print("PROGRAM COMPLETED SUCCESSFULLY")
print("=" * 50)
