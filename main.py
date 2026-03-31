import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO(r"yolov8n.pt")

# Load video (make sure traffic.mp4 is in same folder)
cap = cv2.VideoCapture(r"C:\Users\kirti\My Projects\traffic-system\videos\traffic.mp4")

if not cap.isOpened():
    print("❌ Error: Video not found")
    exit()
else:
    print("✅ Video loaded successfully")

# Tracking variables
vehicle_positions = {}
frame_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("End of video")
        break

    frame_count += 1

    # Resize frame
    frame = cv2.resize(frame, (800, 600))

    # YOLO detection
    results = model(frame)

    # Vehicle counts
    vehicle_counts = {
        "car": 0,
        "bike": 0,
        "bus": 0,
        "truck": 0
    }

    alerts = []

    # Detection loop
    for r in results:
        for i, box in enumerate(r.boxes):
            cls = int(box.cls[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            if cls == 2:
                vehicle_counts["car"] += 1
                label = "Car"
            elif cls == 3:
                vehicle_counts["bike"] += 1
                label = "Bike"
            elif cls == 5:
                vehicle_counts["bus"] += 1
                label = "Bus"
            elif cls == 7:
                vehicle_counts["truck"] += 1
                label = "Truck"
            else:
                continue

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # ---------------- TRACKING ----------------
            if i in vehicle_positions:
                prev_x, prev_y, prev_frame = vehicle_positions[i]

                distance = abs(cx - prev_x) + abs(cy - prev_y)

                # 🚨 Accident detection (sensitive for demo)
                if distance < 15:
                    alerts.append("🚨 Possible Accident")

                # 🚫 Illegal parking (sensitive for demo)
                if distance < 10:
                    alerts.append("🚫 Illegal Parking")

            # Update position
            vehicle_positions[i] = (cx, cy, frame_count)

    # Total vehicles
    total_vehicles = sum(vehicle_counts.values())

    # Traffic signal logic
    if total_vehicles > 50:
        signal = "GREEN (60s)"
    elif total_vehicles > 20:
        signal = "GREEN (40s)"
    else:
        signal = "GREEN (20s)"

    # Display counts
    cv2.putText(frame, f"Cars: {vehicle_counts['car']}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.putText(frame, f"Bikes: {vehicle_counts['bike']}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.putText(frame, f"Buses: {vehicle_counts['bus']}", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.putText(frame, f"Trucks: {vehicle_counts['truck']}", (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # Display signal
    cv2.putText(frame, f"Signal: {signal}", (20, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    # 🔔 Force alerts for testing (remove later if needed)
    alerts.append("🚨 Test Accident")
    alerts.append("🚫 Test Parking")

    # Display alerts
    y_pos = 230
    for alert in alerts:
        cv2.putText(frame, alert, (20, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        y_pos += 30

    # Show frame
    cv2.imshow("Intelligent Traffic System", frame)

    # Pause feature (press 'p')
    key = cv2.waitKey(1)
    if key == ord('p'):
        cv2.waitKey(0)

    # Exit on ESC
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()