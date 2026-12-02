from flask import Flask, request, jsonify
from sklearn.linear_model import LinearRegression
app = Flask(__name__)
hours = [[1], [2], [3], [4], [5]]
marks = [30, 40, 50, 60, 70]
model = LinearRegression()
model.fit(hours, marks)
@app.route('/')
def home():
    return "Student Marks Prediction API is Running!"
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        study_hours = float(request.args.get('hours', 5))
    else:
        data = request.get_json()
study_hours = float(data['hours'])
prediction = model.predict([[study_hours]])
return jsonify({
"Study Hours": study_hours,
"Predicted Marks": round(float(prediction[0]), 2)})
if __name__ == '__main__':
    app.run(debug=True) 