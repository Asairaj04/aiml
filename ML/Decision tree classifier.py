import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
X = [[1], [2], [3], [4], [5], [6], [7]]
y = [0, 0, 0, 0, 1, 1, 1]
model = DecisionTreeClassifier(max_depth=2)
model.fit(X, y)
hr=int(input("Enter the no. of study hours: "))
prediction = model.predict([[hr]])
print("Predicted Result for student who studied for ",hr,"hours: ", "Pass" if prediction[0] == 1 else "Fail")
plt.figure(figsize=(10, 6))
plot_tree(model,
feature_names=["Study Hours"], class_names=["Fail", "Pass"], filled=True)
plt.show()
