import os
import sys
import tensorflow as tf

SRC = r"C:\Users\omarm\Desktop\advanced ai\resnet50_inference.keras"   # عدّل الاسم لو مختلف
OUT_DIR = r"C:\Users\omarm\Desktop\advanced ai\veg_fixed_savedmodel"  # فولدر ناتج
OUT_H5 = r"C:\Users\omarm\Desktop\advanced ai\veg_fixed.h5"           # ملف H5 ناتج

print("Python:", sys.version)
print("TF:", tf.__version__)
print("Loading:", SRC)

if not os.path.exists(SRC):
    raise FileNotFoundError(f"Model not found: {SRC}")

# 1) Load
model = tf.keras.models.load_model(SRC, compile=False)
print("✅ Loaded OK")
print("Model output shape:", model.output_shape)

# 2) Save SavedModel (folder)
if os.path.exists(OUT_DIR):
    # remove old folder safely
    import shutil
    shutil.rmtree(OUT_DIR)

tf.saved_model.save(model, OUT_DIR)
print("✅ SavedModel saved to:", OUT_DIR)

# 3) Save H5 (optional but useful)
model.save(OUT_H5)
print("✅ H5 saved to:", OUT_H5)

print("DONE ✅")
