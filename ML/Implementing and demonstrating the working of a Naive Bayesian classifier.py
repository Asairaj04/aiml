import pandas as pd
from sklearn.naive_bayes import GaussianNB
data = {
'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 9],
'Attendance': [40, 45, 50, 60, 70, 75, 85, 90],
'Result': ['Fail', 'Fail', 'Fail', 'Fail',
'Pass', 'Pass', 'Pass', 'Pass']}
df = pd.DataFrame(data)
X = df[['Study_Hours', 'Attendance']]
y = df['Result']
model = GaussianNB()
model.fit(X, y)
hr=int(input("Enter study hrs: "))
attnd=int(input("Enter attendance: "))
new_student = pd.DataFrame([[hr, attnd]],
columns=['Study_Hours', 'Attendance'])
prediction = model.predict(new_student)
print("Student Result:", prediction[0])