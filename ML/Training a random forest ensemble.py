from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
X = [[1,40], [2,45], [3,50], [4,55], [5,70],
[6,75], [7,80], [8,90], [2,42], [6,78]]
y = [0,0,0,0,1,1,1,1,0,1] # 0=Fail, 1=Pass
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.3, random_state=None, stratify=y)
hr=int(input("Enter study hours: "))
attnd=int(input("Enter attendance: "))
dt = DecisionTreeClassifier(random_state=None)
dt.fit(X_train, y_train)
print("Decision Tree:", accuracy_score(y_test, dt.predict(X_test)))
rf = RandomForestClassifier(n_estimators=50, max_features="sqrt",
random_state=None)
rf.fit(X_train, y_train)
print("Random Forest:", accuracy_score(y_test, rf.predict(X_test)))
print("New student result:",
"Pass" if rf.predict([[hr,attnd]])[0] == 1 else "Fail")