import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("models/potato_cnn_model.h5")

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

def predict_disease(image_array):
    prediction = model.predict(image_array)
    index = np.argmax(prediction)

    return {
        "disease": CLASS_NAMES[index],
        "confidence": float(np.max(prediction))
    }