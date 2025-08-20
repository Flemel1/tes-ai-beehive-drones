import supervision as sv
import cv2
import numpy as np
from ultralytics import YOLO
import time
from custom_line_zone import LineZone, LineZoneAnnotator
import os


#model = YOLO('best.pt')
#model = YOLO('best_2.pt')
model = YOLO('yolov8n.pt')
LINE_START = sv.Point(0, 700)
LINE_END = sv.Point(1920, 700)

byte_tracker = sv.ByteTrack()

line_zone = LineZone(start=LINE_START, end=LINE_END)
line_zone_annotator = LineZoneAnnotator(thickness=4, text_thickness=4, text_scale=2, color=sv.Color.GREEN)
label_annotator = sv.LabelAnnotator(text_position=sv.Position.TOP_CENTER, text_thickness=2, text_scale=1)
box_annotator = sv.BoxAnnotator(thickness=4)
color_annotator = sv.ColorAnnotator()
trace_annotator = sv.TraceAnnotator(thickness=4, trace_length=50)

# Counter untuk frame
frame_counter = 0

def clear_console():
    """Clear console screen"""
    os.system('cls' if os.name == 'nt' else 'clear')

def print_detection_results(detections, line_zone, frame_number):
    """Print detection results to console"""
    print(f"\n{'='*60}")
    print(f"FRAME #{frame_number}")
    print(f"{'='*60}")
    
    # Print jumlah objek yang terdeteksi
    print(f"Total Objek Terdeteksi: {len(detections.xyxy)}")
    
    # Print detail setiap objek
    if len(detections.xyxy) > 0:
        print(f"\nDetail Objek:")
        print(f"{'No':<3} {'ID':<5} {'Class':<15} {'Confidence':<12} {'Position (x,y,w,h)'}")
        print(f"{'-'*60}")
        
        for i, (class_id, tracker_id, confidence, bbox) in enumerate(
            zip(detections.class_id, detections.tracker_id, detections.confidence, detections.xyxy)
        ):
            class_name = model.model.names[class_id]
            x1, y1, x2, y2 = bbox
            w, h = x2 - x1, y2 - y1
            
            print(f"{i+1:<3} #{tracker_id:<4} {class_name:<15} {confidence:.2f}        "
                  f"({int(x1)},{int(y1)},{int(w)},{int(h)})")
    else:
        print("Tidak ada objek yang terdeteksi")
    
    # Print informasi line zone
    print(f"\n{'='*30}")
    print(f"LINE COUNTER")
    print(f"{'='*30}")
    print(f"In Count: {line_zone.in_count}")
    print(f"Out Count: {line_zone.out_count}")
    print(f"Total: {line_zone.in_count + line_zone.out_count}")
    
    print(f"\n{'='*60}")

def detec(frame, frame_num):
    global frame_counter
    
    # Get the current frame size
    height, width, _ = frame.shape

    # Resize the frame
    scale_percent = 50
    new_width = int(width * scale_percent / 100)
    new_height = int(height * scale_percent / 100)
    dim = (new_width, new_height)
    
    result = model(frame, agnostic_nms=True)[0]
    detections = sv.Detections.from_ultralytics(result)
    detections = byte_tracker.update_with_detections(detections)
    
    labels = [
        f"#{tracker_id} {model.model.names[class_id]} {confidence:.2f}"
        for class_id, tracker_id, confidence
        in zip(detections.class_id, detections.tracker_id, detections.confidence)
    ]

    # annotated_frame = trace_annotator.annotate(scene=frame.copy(), detections=detections)
    annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=detections)
    annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
    
    # update line counter
    line_zone.trigger(detections)

    x,y,w,h = 0,0,300,150
    # Draw black background rectangle
    cv2.rectangle(annotated_frame, (x, x), (x + w, y + h), (0,0,0), -1)
    annotated_frame = line_zone_annotator.annotate(annotated_frame, line_counter=line_zone)
    resized = cv2.resize(annotated_frame, dim, interpolation = cv2.INTER_AREA)

    # Print hasil deteksi setiap 30 frame (sekitar 1 detik pada 30fps)
    if frame_num % 30 == 0:
        clear_console()
        print_detection_results(detections, line_zone, frame_num)

    return resized

# open webcam
def main():
    global frame_counter
    
    webcam = cv2.VideoCapture(0)
    frame_width = 1920
    frame_height = 1080
    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
    # webcam.set(cv2.CAP_PROP_BUFFERSIZE, 60)
    webcam.set(cv2.CAP_PROP_FPS, 30)
    webcam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

    print(cv2.CAP_PROP_BUFFERSIZE)

    fps = webcam.get(cv2.CAP_PROP_FPS)
    print("fps:", fps)

    if not webcam.isOpened():
        print("Could not open webcam")
        exit()
    
    print("\n" + "="*60)
    print("REAL-TIME OBJECT DETECTION STARTED")
    print("Tekan 'q' untuk keluar")
    print("="*60)
    
    # loop through frames
    while webcam.isOpened():
        # read frame from webcam 
        status, frame = webcam.read()
        
        if not status:
            break

        frame_counter += 1
        frame = detec(frame, frame_counter)
        
        # display output
        cv2.imshow("Real-time object detection", frame)
        
        # press "Q" to stop
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
        
    # release resources
    webcam.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print("DETEKSI SELESAI")
    print(f"Total frame yang diproses: {frame_counter}")
    print("="*60)

if __name__ == "__main__":
    main()