import supervision as sv
import cv2
import numpy as np
from ultralytics import YOLO

# model = YOLO('best.pt')
# model = YOLO('best_2.pt')
model = YOLO('yolov8n.pt')
LINE_START = sv.Point(0, 700)
LINE_END = sv.Point(1920, 700)

# create BYTETracker instance
byte_tracker = sv.ByteTrack(track_thresh=0.25, track_buffer=30, match_thresh=0.8, frame_rate=30)


# create LineZone instance, it is previously called LineCounter class
line_zone = sv.LineZone(start=LINE_START, end=LINE_END)

# create instance of BoxAnnotator
box_annotator = sv.BoxAnnotator(thickness=4)
label_annotator = sv.LabelAnnotator(text_position=sv.Position.TOP_CENTER, text_thickness=2, text_scale=1)

# create instance of TraceAnnotator
trace_annotator = sv.TraceAnnotator(thickness=4, trace_length=50)
line_zone_annotator = sv.LineZoneAnnotator(thickness=4, text_thickness=4, text_scale=2, color=sv.Color.GREEN, custom_in_text="OUT", custom_out_text="IN")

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

        # Get the current frame size
        height, width, _ = frame.shape

        # Resize the frame
        scale_percent = 50
        new_width = int(width * scale_percent / 100)
        new_height = int(height * scale_percent / 100)
        dim = (new_width, new_height)
            
        result = model(frame, verbose=False)[0]
        # labels = [item["class"] for item in result["predictions"]]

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

        annotated_frame = line_zone_annotator.annotate(annotated_frame, line_counter=line_zone)
        # update line counter
        # line_zone.trigger(detections)
        crossed_in, crossed_out = line_zone.trigger(detections)
        if np.any(crossed_in) or np.any(crossed_out):
            print("someone crossed")
            print(detections)

        # car = 0
        # if np.any(crossed_in):

        #     for class_name in detections['class_name']:
        #         print(class_name)
        #         if class_name == 'car':
        #             car += 1
    
        # return frame with box and line annotated result

        resized = cv2.resize(annotated_frame, dim, interpolation = cv2.INTER_AREA)
        
        x,y,w,h = 0,0,100,100

        # Draw black background rectangle
        # cv2.rectangle(resized, (x, x), (x + w, y + h), (0,0,0), -1)
        # cv2.putText(resized, f'Car : {car}', (20,40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255,255,255), 2)
        # display output
        cv2.imshow("Real-time object detection", resized)
        # cv2.imshow("Real-time object detection", frame)
        # time.sleep(1) 
        # press "Q" to stop
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
        
    # release resources
    webcam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
