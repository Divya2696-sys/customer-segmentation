import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load data
data = pd.read_csv("data.csv")

X = data[["Hours"]]
y = data["Score"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict score for 7.5 hours
prediction = model.predict([[7.5]])

print("Predicted Score for 7.5 study hours:", prediction[0])

# Plot data
plt.scatter(X, y)
plt.plot(X, model.predict(X))

plt.title("Study Hours vs Score Prediction")
plt.xlabel("Hours Studied")
plt.ylabel("Score")

plt.show()