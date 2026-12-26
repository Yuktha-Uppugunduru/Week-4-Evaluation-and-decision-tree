"""Reproduction folder for the Week 3 hands-on walkthrough example.

The Week 3 Sheet 3 sample inputs were not attached in this chat. This is a
clearly labeled, self-contained substitute using a tiny illustrative dataset.
Replace X and y with the exact Sheet 3 inputs if they differ.
"""
from sklearn.tree import DecisionTreeClassifier, export_text
import numpy as np

# Illustrative supplied-input-style example (not the Wine mini-lab dataset).
X = np.array([[1, 1], [1, 2], [2, 1], [6, 6], [7, 6], [6, 7]])
y = np.array(["Group A", "Group A", "Group A", "Group B", "Group B", "Group B"])
model = DecisionTreeClassifier(max_depth=2, random_state=42)
model.fit(X, y)
print("Walkthrough sample inputs:")
print("X =", X.tolist())
print("y =", y.tolist())
print("\nTree rules:")
print(export_text(model, feature_names=["feature_1", "feature_2"]))
print("Predictions for input [[1.5, 1.5], [6.5, 6.5]]:")
print(model.predict([[1.5, 1.5], [6.5, 6.5]]).tolist())
