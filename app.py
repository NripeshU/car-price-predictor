from flask_cors import CORS
from flask import Flask, request, jsonify
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)
CORS(app)

# Load dataset
data = pd.read_csv("data.csv")

# Train model
X = data[['year', 'mileage']]
y = data['price']

model = LinearRegression()
model.fit(X, y)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    year = int(data.get('year'))
    mileage = int(data.get('mileage'))

    prediction = model.predict([[year, mileage]])

    return jsonify({"price": int(prediction[0])})

if __name__ == "__main__":
    app.run(debug=True)