import pandas
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
data = {'hours': [1, 2, 3, 4, 5],
'marks': [30, 35, 40, 45, 50]}
df = pandas.DataFrame(data)
print(df)
x = df[['hours']]
y = df['marks']
model = LinearRegression()
model.fit(x, y)
print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_[0])
pred = model.predict(x)
print("Predictions:", pred)
print("MSE:", mean_squared_error(y, pred))
print("R2 Score:", r2_score(y, pred))
print("New Prediction:", model.predict(pandas.DataFrame({'hours': [6]}))[0])