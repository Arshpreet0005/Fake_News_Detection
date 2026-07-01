"""Flask web app for the fake news detection demo.
Author: Arshpreet Singh
GitHub: @Arshpreet0005
"""

from flask import Flask, render_template, request, url_for
import pickle

# Serve static files from the repository root so existing CSS/images load.
app = Flask(__name__, template_folder='templates', static_folder='.')

# Load the trained pipeline saved as `final_model.sav`.
try:
    loaded_model = pickle.load(open('final_model.sav', 'rb'))
except Exception:
    loaded_model = None


def fake_news_det(news: str) -> str:
    """Return a concise prediction string using the loaded pipeline."""
    if loaded_model is None:
        return "Model not available. Please train or provide final_model.sav"
    try:
        pred = loaded_model.predict([news])[0]
        prob_text = ""
        if hasattr(loaded_model, 'predict_proba'):
            probs = loaded_model.predict_proba([news])[0]
            # assume binary [prob_false, prob_true]
            score = probs[1] if len(probs) > 1 else probs[0]
            prob_text = f" (truth probability: {score:.3f})"
        return f"{pred}{prob_text}"
    except Exception as e:
        return f"Prediction error: {e}"

@app.route('/')
def home():
    return render_template('index.html')



@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        message = request.form.get('news', '')
        pred = fake_news_det(message)
        return render_template('index.html', prediction=pred)
    return render_template('index.html', prediction="Something went wrong")



if __name__ == '__main__':
    app.run(debug=True)