# pip install fastapi uvicorn python-multipart tensorflow pillow
# تشغيل:  uvicorn server:app --port 8000
import io, json, glob
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

MODEL_DIR = "sea_animals_model"          # نفس فولدر SAVE_DIR اللي في الـ notebook
IMG_SIZE, TTA_SCALES = 300, (1.0, 0.9)

cfg = json.load(open(f"{MODEL_DIR}/model_config.json", encoding="utf-8"))
CLASSES = cfg["class_names"]
MODELS = [tf.keras.models.load_model(f"{MODEL_DIR}/{a}.keras", compile=False) for a in cfg["final"]["members"]]
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def load_image(raw):  # نفس preprocessing بتاع التدريب (letterbox + bicubic)
    img = np.array(Image.open(io.BytesIO(raw)).convert("RGB"), dtype="float32")
    img = tf.image.resize_with_pad(img, IMG_SIZE, IMG_SIZE, method="bicubic", antialias=True)
    return tf.clip_by_value(img, 0.0, 255.0)[None]


def probs(m, x):  # TTA: zoom levels x horizontal flip
    views = []
    for s in TTA_SCALES:
        v = x if s == 1.0 else tf.clip_by_value(
            tf.image.resize(tf.image.central_crop(x, s), (IMG_SIZE, IMG_SIZE), method="bicubic"), 0.0, 255.0)
        views += [v, tf.image.flip_left_right(v)]
    return np.mean([tf.nn.softmax(tf.cast(m(v, training=False), tf.float32), -1).numpy()[0] for v in views], axis=0)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    x = load_image(await file.read())
    p = np.mean([probs(m, x) for m in MODELS], axis=0)
    top = np.argsort(p)[::-1][:3]
    return {"predictions": [{"label": CLASSES[i], "confidence": float(p[i])} for i in top]}
