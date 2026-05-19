import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
data = pd.read_csv(r"C:\Users\Siri Reddy\OneDrive\Desktop\KODBUD\Task 5\Salary_dataset.csv")

# Input and output
X = data[['YearsExperience']]
y = data['Salary']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Model accuracy
mse = mean_squared_error(y_test, predictions)

print("Mean Squared Error:", mse)

# Predict salary
experience = [[5]]
salary = model.predict(experience)

print("\nPredicted Salary for 5 Years Experience:")
print(salary[0])

# Graph
plt.scatter(X, y)
plt.plot(X, model.predict(X), color='red')
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Salary Prediction")
plt.show()