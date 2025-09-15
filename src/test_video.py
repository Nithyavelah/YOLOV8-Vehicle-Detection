from ultralytics import YOLO
import cv2

# Load your trained model
model = YOLO("best.pt")  # make sure it's in the same folder or provide full path

# Load video file
video_path = "2.mp4"
cap = cv2.VideoCapture(video_path)

while cap.isOpened():
    success, frame = cap.read()
    if not success or frame is None:
        print("Video ended or frame read failed.")
        break

    # Run inference
    results = model(frame)
    annotated_frame = results[0].plot()  # Draw bounding boxes

    # Show frame in window
    cv2.imshow("Vehicle Detection", annotated_frame)

    # Wait for 1ms between frames, exit if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Interrupted by user.")
        break

cap.release()
cv2.destroyAllWindows()
