import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
data = pd.read_csv("roc_data.csv")
X = data[["Hours_Study", "Attendance"]]
y = data["Result"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
model.fit(X_train, y_train)
for a, p in zip(y_test, model.predict(X_test)):
print("Correct" if a == p else "Wrong", "Actual:", a, "Predicted:", p)
hours = float(input("Study hours: "))
attendance = float(input("Attendance: "))
new = pd.DataFrame([[hours, attendance]], columns=X.columns)
knn = model.named_steps["kneighborsclassifier"]
scale = model.named_steps["standardscaler"]
_, idx = knn.kneighbors(scale.transform(new))
votes = y_train.iloc[idx[0]].value_counts()
print("Neighbor votes:", votes.to_dict())
print("Predicted:", "Pass" if model.predict(new)[0] == 1 else "Fail")