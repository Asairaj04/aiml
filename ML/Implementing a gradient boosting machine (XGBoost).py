from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
X = [[1,40], [2,45], [3,50], [4,55], [5,70],
[6,75], [7,80], [8,90], [2,42], [6,78]]
y = [0,0,0,0,1,1,1,1,0,1]
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.4, random_state=None, stratify=y)
for trees in [50, 100]:
model = GradientBoostingClassifier(
n_estimators=trees, learning_rate=0.1, max_depth=2,
random_state=42)
model.fit(X_train, y_train)
print("Trees:", trees, "Accuracy:",
accuracy_score(y_test, model.predict(X_test)))
plt.bar(["Study Hours", "Attendance"], model.feature_importances_)
plt.title("Feature Importance")
plt.show()