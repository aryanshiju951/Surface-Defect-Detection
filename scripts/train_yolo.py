from ultralytics import YOLO
model=YOLO("yolov8n.pt")
model.train(
    data="../data.yaml",
    epochs=50,
    batch=4,
    project="../runs",
    name="trained_model",
    imgsz=200,
    device="cpu",
    patience=10
)