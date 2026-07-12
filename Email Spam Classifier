from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# Load Dataset
data = pd.read_csv("spam.csv")

# Convert labels
data["label"] = data["label"].map({"ham": 0, "spam": 1})

# Features
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data["message"])
y = data["label"]

# Train Model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = MultinomialNB()
model.fit(X_train, y_train)

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    if request.method == "POST":
        email = request.form["email"]
        email_vector = vectorizer.transform([email])
        prediction = model.predict(email_vector)

        if prediction[0] == 1:
            result = "🚫 Spam Email"
        else:
            result = "✅ Not Spam (Ham)"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)