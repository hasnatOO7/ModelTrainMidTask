from flask import Flask, render_template, request, jsonify
from flasgger import Swagger
import pandas as pd
import pickle
import os

app = Flask(__name__)

# Swagger config taake /docs par khule
app.config["SWAGGER"] = {
    "title": "Sales Prediction API",
    "uiversion": 3,
    "specs_route": "/docs/"
}
swagger = Swagger(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load Dataset & Pre-Trained Model
df = pd.read_csv(os.path.join(BASE_DIR, "Advertising.csv"))
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    preview_data = df.head().to_dict(orient="records")
    return render_template("index.html", preview=preview_data)

@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict Advertising Sales
    ---
    tags:
      - Prediction
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          properties:
            tv:
              type: number
              example: 150.0
            radio:
              type: number
              example: 25.0
            newspaper:
              type: number
              example: 20.0
    responses:
      200:
        description: Estimated Sales in units
        schema:
          type: object
          properties:
            prediction:
              type: number
              example: 14.35
    """
    data = request.get_json()
    input_df = pd.DataFrame([{
        "TV": float(data.get("tv", 0)),
        "Radio": float(data.get("radio", 0)),
        "Newspaper": float(data.get("newspaper", 0))
    }])

    prediction = model.predict(input_df)[0]
    return jsonify({"prediction": round(float(prediction), 2)})

if __name__ == "__main__":
    app.run(debug=True)