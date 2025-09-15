from ultralytics import YOLO
import cv2

# Load the model
model = YOLO("best.pt")  # Use the correct filename and path if needed

# Load your test image
image_path = "1.jpg"  # Replace with your actual image filename
results = model(image_path)

# Show results with bounding boxes
for r in results:
    result_image = r.plot()
    cv2.imshow("YOLOv8 Detection", result_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
