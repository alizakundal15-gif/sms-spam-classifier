from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    msg = request.form.get('message')

    # Empty input check
    if not msg or msg.strip() == "":
        return render_template('index.html', prediction="Please enter a message")

    transformed = tfidf.transform([msg])
    result = model.predict(transformed)[0]

    prediction = "Spam" if result == 1 else "Ham"

    return render_template('index.html', prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)