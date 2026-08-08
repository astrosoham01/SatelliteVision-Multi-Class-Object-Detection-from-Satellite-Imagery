from ultralytics import YOLO
import cv2

# ==========================
# Load your trained model
# ==========================
model = YOLO("best (1).pt")     # Change path if needed

# ==========================
# Image to test
# ==========================
image_path = r"E:\DIOR__\testing images\image.png"

# ==========================
# Run inference
# ==========================
results = model.predict(
    source=image_path,
    imgsz=800,
    conf=0.25,
    save=True,
    save_txt=True,
    save_conf=True
)

print("\nDetected Objects:\n")

for r in results:
    for box in r.boxes:
        cls = int(box.cls[0])
        name = model.names[cls]
        conf = float(box.conf[0])

        print(f"{name:25s} Confidence: {conf:.2f}")

print("\nPrediction saved in:")
print("runs/detect/predict/")