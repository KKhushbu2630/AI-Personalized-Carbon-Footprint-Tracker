import pickle
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    df = pd.DataFrame([data])

    # Convert categorical
    df = pd.get_dummies(df)

    # Match training columns
    df = df.reindex(columns=columns, fill_value=0)

    prediction = model.predict(df)[0]

    
    if prediction < 150:
        level = "Low"
    elif prediction < 300:
        level = "Medium"
    else:
        level = "High"

    return jsonify({
        "carbon": round(float(prediction), 2),
        "level": level
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)