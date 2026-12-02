import matplotlib.pyplot as plt
from sklearn.svm import SVC
X = [[1,40], [2,45], [3,50], [4,55],
[5,70], [6,75], [7,80], [8,90],[9,50]]
y = [0,0,0,0,1,1,1,1,1]
model = SVC(kernel="linear")
model.fit(X, y)
hr=int(input("Enter study hours: "))
attnd=int(input("Enter attendance: "))
print("Result:", "Pass" if model.predict([[hr,attnd]])[0] == 1 else "Fail")
plt.scatter([a[0] for a in X], [a[1] for a in X], c=y)
plt.xlabel("Study Hours")
plt.ylabel("Attendance")
plt.title("Student Pass/Fail Prediction")
plt.show()