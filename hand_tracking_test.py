
import cv2
import mediapipe as mp
import time

# Configure MediaPipe
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2
)

# Hand connections
connections = [
    (0,1), (1,2), (2,3), (3,4),
    (0,5), (5,6), (6,7), (7,8),
    (5,9), (9,10), (10,11), (11,12),
    (9,13), (13,14), (14,15), (15,16),
    (13,17), (17,18), (18,19), (19,20),
    (0,17)
]

# Open laptop camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera opening failed")
    exit()

start_time = time.monotonic()
last_timestamp = -1

print("Hand tracking started")

with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int((time.monotonic() - start_time) * 1000)
        timestamp = max(timestamp, last_timestamp + 1)
        last_timestamp = timestamp

        result = detector.detect_for_video(image, timestamp)

        for hand in result.hand_landmarks:

            points = []

            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

            # Draw green lines
            for a, b in connections:

                cv2.line(
                    frame, points[a], points[b],
                    (0,255,0), 2
                )

            # Draw red landmarks
            for i, point in enumerate(points):

                cv2.circle(
                    frame, point, 5,
                    (0,0,255), -1
                )

                cv2.putText(
                    frame, str(i), point,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255,255,255), 1
                )

        cv2.putText(
            frame,
            f"Hands: {len(result.hand_landmarks)}",
            (10,30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0,255,0), 2
        )

        cv2.imshow("AI Hand Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

print("Hand tracking stopped")
