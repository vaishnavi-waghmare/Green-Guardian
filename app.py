from flask import Flask, render_template, request, url_for
import numpy as np
import pandas as pd
from PIL import Image
import json
import os
from tensorflow.keras.models import load_model

app = Flask(__name__)

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = os.path.join(BASE_DIR, "FINAL_MODEL.keras")
CLASS_INDICES_PATH = os.path.join(BASE_DIR, "class_indices.json")
CSV_PATH = os.path.join(BASE_DIR, "data-info.csv")

# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------
print("Loading trained model...")
model = load_model(MODEL_PATH, compile=False)
print("MODEL LOADED SUCCESSFULLY")

# load class labels
with open(CLASS_INDICES_PATH, "r") as f:
    class_indices = json.load(f)

class_labels = {v: k for k, v in class_indices.items()}
print("Classes loaded:", len(class_labels))

# ---------------------------------------------------------
# LOAD CSV (supplement info)
# ---------------------------------------------------------
try:
    supplement_data = pd.read_csv(CSV_PATH)
    print("Supplement CSV loaded")
except:
    supplement_data = pd.DataFrame()
    print("No CSV found")

# ---------------------------------------------------------
# PREDICTION FUNCTION
# ---------------------------------------------------------
def predict_image_class(model, image_path):

    img = Image.open(image_path).convert('RGB').resize((224, 224))
    img_array = np.array(img).astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)

    pred_idx = int(np.argmax(preds[0]))
    pred_class = class_labels.get(pred_idx, "Unknown")

    print("\n=== DEBUG ===")
    print("Predicted:", pred_class)
    print("Confidence:", np.max(preds[0]))
    print("=============\n")

    return pred_class

# ---------------------------------------------------------
# ROUTE
# ---------------------------------------------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    image_path = None
    supplement_name = 'No supplement found'
    product_link = '#'
    prevention_tips = 'No prevention tips available'
    care_tips = 'No care tips available'

    if request.method == 'POST':
        file = request.files.get('image')

        if file and file.filename != '':
            image_filename = file.filename
            image_full_path = os.path.join(UPLOAD_FOLDER, image_filename)
            file.save(image_full_path)

            prediction = predict_image_class(model, image_full_path)

            if not supplement_data.empty and prediction != "Unknown":
                info = supplement_data[supplement_data['disease_name'] == prediction]
                if not info.empty:
                    supplement_name = info.iloc[0].get('supplement_name', supplement_name)
                    product_link = info.iloc[0].get('product_link', product_link)
                    prevention_tips = info.iloc[0].get('prevention_tips', prevention_tips)
                    care_tips = info.iloc[0].get('care_tips', care_tips)

            image_path = url_for('static', filename=f'uploads/{image_filename}')

    return render_template(
        'index.html',
        prediction=prediction,
        image_path=image_path,
        supplement_name=supplement_name,
        product_link=product_link,
        prevention_tips=prevention_tips,
        care_tips=care_tips
    )

# ---------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)