from sklearn.model_selection import KFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
X = [[2, 50], [3, 55], [4, 60], [5, 65],
[6, 70], [7, 80], [8, 85], [9, 90]]
y = [0, 0, 0, 1, 1, 1, 1, 1]
model = DecisionTreeClassifier(random_state=42)
kf = KFold(n_splits=4, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=kf)
for i, score in enumerate(scores, start=1):
    print(f"Fold {i} Accuracy: {score * 100:.2f}%")
average = scores.mean() * 100
print(f"Average Model Accuracy: {average:.2f}%")
from sklearn.model_selection import KFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
X = [
[2, 50], [3, 55], [4, 60], [5, 65],
[6, 70], [7, 80], [8, 85], [9, 90]]
y = [0, 0, 0, 1, 1, 1, 1, 1]
model = DecisionTreeClassifier(random_state=42)
kf = KFold(n_splits=4, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=kf)
for i, score in enumerate(scores, start=1):
    print(f"Fold {i} Accuracy: {score * 100:.2f}%")
average = scores.mean() * 100
print(f"Average Model Accuracy: {average:.2f}%")