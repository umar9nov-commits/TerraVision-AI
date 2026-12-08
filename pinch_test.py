import cv2
import mediapipe as mp
import time
import math

# Pinch distance threshold
PINCH_THRESHOLD = 35

# Configure MediaPipe
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2
)

# Open laptop camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera opening failed")
    exit()

start_time = time.monotonic()
last_timestamp = -1

print("Pinch detection started")
print("Press Q to exit")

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

        timestamp = int(
            (time.monotonic() - start_time) * 1000
        )

        timestamp = max(timestamp, last_timestamp + 1)
        last_timestamp = timestamp

        result = detector.detect_for_video(
            image, timestamp
        )

        pinch_count = 0

        for hand in result.hand_landmarks:

            # Thumb tip coordinates
            x1 = int(hand[4].x * width)
            y1 = int(hand[4].y * height)

            # Index fingertip coordinates
            x2 = int(hand[8].x * width)
            y2 = int(hand[8].y * height)

            # Calculate distance
            distance = math.hypot(
                x2 - x1,
                y2 - y1
            )

            # Calculate midpoint
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Detect pinch gesture
            if distance < PINCH_THRESHOLD:

                color = (0, 255, 0)
                status = "PINCHED"
                pinch_count += 1

            else:

                color = (0, 0, 255)
                status = "OPEN"

            # Draw thumb tip
            cv2.circle(
                frame, (x1, y1), 8, color, -1
            )

            # Draw index fingertip
            cv2.circle(
                frame, (x2, y2), 8, color, -1
            )

            # Connect the fingertips
            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                color, 3
            )

            # Draw midpoint
            cv2.circle(
                frame, (cx, cy), 5,
                (255, 255, 0), -1
            )

            # Display distance
            cv2.putText(
                frame,
                f"{distance:.1f} px",
                (cx, cy - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, color, 2
            )

            # Display gesture status
            cv2.putText(
                frame,
                status,
                (cx, cy + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2
            )

        # Display number of detected hands
        cv2.putText(
            frame,
            f"Hands: {len(result.hand_landmarks)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2
        )

        # Display number of pinched hands
        cv2.putText(
            frame,
            f"Pinches: {pinch_count}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2
        )

        cv2.imshow("Pinch Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

print("Pinch detection stopped")