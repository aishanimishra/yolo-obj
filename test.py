from ultralytics import YOLO

model = YOLO("best.pt")
print(model.names)  # should print your 85 Indian road sign classes