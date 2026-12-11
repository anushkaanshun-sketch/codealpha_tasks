
# 1. Import Required Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# 2. Load the Iris Dataset

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target


# 3. Explore the Dataset

print("\nFirst Five Rows:")
print(df.head())

print("\nLast Five Rows:")
print(df.tail())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()

print("\nStatistical Description:")
print(df.describe())


# 4. Convert Target Numbers into Species Names

df["species"] = df["species"].map({
    0: "setosa",
    1: "versicolor",
    2: "virginica"
})

print("\nSpecies Distribution:")
print(df["species"].value_counts())


# 5. Separate Features and Target

X = df[iris.feature_names]
y = iris.target


# 6. Split the Dataset into Training and Testing Data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)


# 7. Create the KNN Classification Model

model = KNeighborsClassifier(n_neighbors=5)


# 8. Train the Model

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")


# 9. Predict Using Testing Data

y_pred = model.predict(X_test)

print("\nPredicted Values:")
print(y_pred)

print("\nActual Values:")
print(y_test)


# 10. Calculate Model Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy)

print("\nAccuracy Percentage:")
print(accuracy * 100, "%")


# 11. Generate Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


# 12. Generate Classification Report

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)


# 13. Predict a New Flower Using User Input

print("\nEnter Flower Measurements:")

sepal_length = float(input("Enter Sepal Length (cm): "))
sepal_width = float(input("Enter Sepal Width (cm): "))
petal_length = float(input("Enter Petal Length (cm): "))
petal_width = float(input("Enter Petal Width (cm): "))

new_flower = pd.DataFrame(
    [[sepal_length, sepal_width, petal_length, petal_width]],
    columns=iris.feature_names
)

prediction = model.predict(new_flower)

predicted_species = iris.target_names[prediction[0]]

print("\nNew Flower Measurements:")
print(new_flower)

print("\nPredicted Flower Species:")
print(predicted_species)


# 14. Visualize Actual vs Predicted Values

plt.figure(figsize=(10, 5))

plt.plot(
    y_test,
    label="Actual Values",
    marker="o"
)

plt.plot(
    y_pred,
    label="Predicted Values",
    marker="x"
)

plt.xlabel("Test Samples")
plt.ylabel("Flower Classes")
plt.title("Actual vs Predicted Values")

plt.legend()
plt.show()


# 15. Visualize the Confusion Matrix

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.title("Iris Model Performance")

plt.show()
