from flask import Flask, render_template, request
import tensorflow as tf
from PIL import Image
import numpy as np

app = Flask(__name__)


model = tf.keras.models.load_model("akash_model.keras")


class_names = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]

@app.route("/", methods=["GET", "POST"])
def index():
    answer = None
    if request.method == "POST":
        file = request.files.get("taking")
        if file:
            img = Image.open(file).convert("RGB")
            img = img.resize((32, 32))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            pred = model.predict(img_array)
            pre_index = np.argmax(pred, axis=1)[0]
            answer = class_names[pre_index]

    return render_template("myproc.html", answer=answer)

if __name__ == "__main__":
    app.run(debug=True)
