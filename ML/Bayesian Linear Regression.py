import numpy as np
from sklearn.linear_model import BayesianRidge
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8]])
y = np.array([35, 40, 50, 55, 65, 70, 80, 90])
model = BayesianRidge()
model.fit(X, y)
hr=int(input("Enter study hrs: "))
test = np.array([[hr]])
print("Predicted Marks:", model.predict(test)[0])
print("Prior Precision:", model.lambda_)
print("Posterior Coefficient:", model.coef_)
print("Posterior Intercept:", model.intercept_)
print("Prediction Uncertainty:", model.sigma_)