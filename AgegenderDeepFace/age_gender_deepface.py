import cv2
from ultralytics import YOLO
from deepface import DeepFace

# Load YOLO face model
model = YOLO("yolov8n-face.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Reduce resolution for speed
cap.set(3,640)
cap.set(4,480)

frame_count = 0
last_label = ""

while True:

    ret, frame = cap.read()
    if not ret:
        break

    # Resize frame (speed improvement)
    frame = cv2.resize(frame,(640,480))

    frame_count += 1

    # Detect faces
    results = model(frame, verbose=False)

    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()

        for box in boxes:

            x1,y1,x2,y2 = map(int,box)

            # Crop face
            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            # Run DeepFace every 5 frames
            if frame_count % 5 == 0:

                try:

                    analysis = DeepFace.analyze(
                        face,
                        actions=['age','gender'],
                        enforce_detection=False
                    )

                    age = analysis[0]['age']
                    gender = analysis[0]['dominant_gender']

                    last_label = f"{gender}, Age:{age}"

                except:
                    pass

            # Draw rectangle
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

            # Display cached label
            cv2.putText(frame,last_label,
                        (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,(0,255,255),2)

    cv2.imshow("YOLO + DeepFace Face Analysis",frame)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()