
import cv2

# Open the laptop camera
cap = cv2.VideoCapture(0)

# Check whether the camera opened successfully
if not cap.isOpened():
    print("Error: Camera could not be opened")
    exit()

print("Camera opened successfully")
print("Press Q to close the camera")

while True:

    # Capture one frame
    ret, frame = cap.read()

    # Check whether the frame was captured
    if not ret:
        print("Error: Unable to capture frame")
        break

    # Flip the frame horizontally
    frame = cv2.flip(frame, 1)

    # Display the camera feed
    cv2.imshow("3D Globe - Camera Test", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()

print("Camera closed successfully")
