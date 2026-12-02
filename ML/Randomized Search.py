from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier
X = [[2,50], [3,55], [4,60], [5,65],
[6,70], [7,80], [8,85], [9,90]]
y = [0, 0, 0, 1, 1, 1, 1, 1]
model = DecisionTreeClassifier()
params = {
'max_depth': [2, 3, 4],
'min_samples_split': [2, 3, 4],
'criterion': ['gini', 'entropy']}
random = RandomizedSearchCV(
model, params, n_iter=5, cv=3, random_state=42)
random.fit(X, y)
print("Best Parameters:", random.best_params_)