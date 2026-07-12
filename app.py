from flask import Flask, request,jsonify,render_template
import joblib

app=Flask(__name__)
model=joblib.load("model.pkl")

@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=["POST"])
def predict():
    exp = float(request.form['experience'])

    prediction = model.predict([[exp]]).item()

    return render_template(
        "index.html",
        prediction_text=f"Predicted Salary is: Rs{prediction:,.2f}"
    )

if __name__=="__main__":
    app.run(debug=True)