import supervision as sv
import cv2
import numpy as np
from ultralytics import YOLO
import time

# Tambahkan folder custom_line_zone ke sys.path
import os, sys
current_dir = os.path.dirname(os.path.abspath(__file__))
custom_path = os.path.abspath(os.path.join(current_dir, '..', 'AI_Section'))
sys.path.append(custom_path)
from custom_line_zone import LineZone, LineZoneAnnotator

current_dir = os.path.dirname(os.path.abspath(__file__))
custom_path = os.path.abspath(os.path.join(current_dir, '..', 'models'))
print(custom_path)
sys.path.append(custom_path)

#model = YOLO(os.path.join(custom_path, 'best.pt'))
model = YOLO(os.path.join(custom_path, 'best_2.pt'))
#model = YOLO(os.path.join(custom_path,'yolov8n.pt'))
LINE_START = sv.Point(0, 600)
LINE_END = sv.Point(1920, 600)


byte_tracker = sv.ByteTrack()

line_zone = LineZone(start=LINE_START, end=LINE_END)
line_zone_annotator = LineZoneAnnotator(thickness=4, text_thickness=4, text_scale=2, color=sv.Color.GREEN)
label_annotator = sv.LabelAnnotator(text_position=sv.Position.TOP_CENTER, text_thickness=2, text_scale=1)
box_annotator = sv.BoxAnnotator(thickness=4)
# box_annotator = sv.MaskAnnotator()
color_annotator = sv.ColorAnnotator()
trace_annotator = sv.TraceAnnotator(thickness=4, trace_length=50)


def detec(frame):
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

    annotated_frame = trace_annotator.annotate(scene=frame.copy(), detections=detections)
    annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections)
    annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
    
    # update line counter
    crossed_in, crossed_out = line_zone.trigger(detections)
    if np.any(crossed_out):
        print("someone crossed in")

    x,y,w,h = 0,0,300,250
    # Draw black background rectangle
    cv2.rectangle(annotated_frame, (x, x), (x + w, y + h), (0,0,0), -1)
    annotated_frame = line_zone_annotator.annotate(annotated_frame, line_counter=line_zone)
    resized = cv2.resize(annotated_frame, dim, interpolation = cv2.INTER_AREA)

    return resized

# open webcam
def main():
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
        

    # loop through frames
    while webcam.isOpened():

        # read frame from webcam 
        status, frame = webcam.read()
        # print(status, frame)
        if not status:
            break

        
        frame = detec(frame)
        
        # display output
        cv2.imshow("Real-time object detection", frame)
        # time.sleep(1) 
        # press "Q" to stop
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
        
    # release resources
    webcam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
