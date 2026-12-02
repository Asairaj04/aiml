import csv
data = [
['Sky', 'Temperature', 'Humidity', 'Wind', 'Enjoy Sport'],
['Sunny', 'Warm', 'Normal', 'Strong', 'Yes'],
['Sunny', 'Warm', 'High', 'Strong', 'Yes'],
['Rainy', 'Cold', 'High', 'Strong', 'No'],
['Sunny', 'Warm', 'High', 'Weak', 'Yes']]
hypothesis = None
for row in data[1:]:
    if row[-1] == "Yes":
        if hypothesis is None:
            hypothesis = row[:-1].copy()
    else:
        for i in range(len(hypothesis)):
            if hypothesis[i] != row[i]:
                hypothesis[i] = "?"
print("Final Specific Hypothesis:")
print(hypothesis)