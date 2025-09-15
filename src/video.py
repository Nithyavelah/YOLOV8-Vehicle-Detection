from ultralytics import YOLO
import cv2

# Load the model
model = YOLO("best (1).pt")

# Load the video
cap = cv2.VideoCapture("night3.mp4")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Run YOLO detection
    results = model(frame)
    annotated_frame = results[0].plot()

    # Resize for display (e.g., to 800x600 or any size that fits your screen)
    resized_frame = cv2.resize(annotated_frame, (800, 600))

    # Display the resized frame
    cv2.imshow("Vehicle Detection", resized_frame)

    # Exit if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
