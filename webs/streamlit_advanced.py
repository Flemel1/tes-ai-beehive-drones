import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time
import threading
from queue import Queue
import supervision as sv
from ultralytics import YOLO
from supervision import LineZone, LineZoneAnnotator
import json
import os
from PIL import Image
import base64
import io
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
custom_path = os.path.abspath(os.path.join(current_dir, '..', 'models'))
sys.path.append(custom_path)

# Page configuration
st.set_page_config(
    page_title="Advanced Object Detection Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for smooth UI
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 2rem;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    
    .main-header p {
        margin: 0.5rem 0 0 0;
        font-size: 1.2rem;
        opacity: 0.9;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
    }
    
    .metric-card h3 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }
    
    .metric-card p {
        margin: 0.5rem 0 0 0;
        font-size: 0.9rem;
        opacity: 0.9;
    }
    
    .detection-item {
        background: #f8f9fa;
        padding: 0.8rem;
        border-radius: 8px;
        color : black;
        margin-bottom: 0.5rem;
        border-left: 4px solid #4CAF50;
        transition: all 0.3s ease;
    }
    
    .detection-item.alert {
        border-left-color: #ff4444;
        background: #fff5f5;
    }
    
    .detection-item:hover {
        background: #e9ecef;
        transform: translateX(5px);
    }
    
    .status-indicator {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 8px;
    }
    
    .status-active {
        background-color: #4CAF50;
        animation: pulse 2s infinite;
    }
    
    .status-inactive {
        background-color: #f44336;
    }
    
    .status-recording {
        background-color: #ff9800;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0% {
            box-shadow: 0 0 0 0 rgba(76, 175, 80, 0.7);
        }
        70% {
            box-shadow: 0 0 0 10px rgba(76, 175, 80, 0);
        }
        100% {
            box-shadow: 0 0 0 0 rgba(76, 175, 80, 0);
        }
    }
    
    .alert-banner {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        animation: flash 1s infinite alternate;
    }
    
    @keyframes flash {
        0% { opacity: 1; }
        100% { opacity: 0.8; }
    }
    
    .feature-card {
        background: white;
        border: 1px solid #e1e5e9;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .zone-config {
        background: #f8f9fa;
        border: 2px dashed #007bff;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    .stButton > button {
        width: 100%;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def initialize_session_state():
    defaults = {
        'detection_running': False,
        'current_detections': [],
        'line_in_count': 0,
        'line_out_count': 0,
        'frame_count': 0,
        'detection_data': [],
        'fps': 0,
        'frame_buffer': Queue(maxsize=3),
        'last_frame': None,
        'recording': False,
        'recorded_frames': [],
        'detection_history': [],
        'alert_threshold': 5,
        'alert_active': False,
        'selected_classes': [],
        'confidence_threshold': 0.5,
        'detection_zones': [],
        'heatmap_data': np.zeros((360, 480)),
        'object_stats': {},
        'session_start_time': datetime.now(),
        'snapshots': [],
        'export_data': [],
        'filter_confidence': 0.3,
        'show_trails': False,
        'object_trails': {},
        'zone_alerts': {},
        'custom_line_zones': []
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

initialize_session_state()

class AdvancedObjectDetectionApp:
    def __init__(self):
        self.model = None
        self.webcam = None
        self.byte_tracker = sv.ByteTrack()
        self.line_zone = None
        self.frame_queue = Queue(maxsize=3)
        self.detection_thread = None
        self.running = False
        self.last_frame_time = time.time()
        self.fps_history = []
        self.frame_skip = 0
        self.last_detections = sv.Detections.empty()
        self.video_writer = None
        self.setup_model()
        self.setup_annotators()
        
    def setup_model(self):
        """Initialize YOLO model with better error handling"""
        try:
            model_options = ['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'best.pt', 'best_2.pt']
            
            for model_path in model_options:
                try:
                    self.model = YOLO(os.path.join(custom_path, model_path))
                    self.model.model.eval()
                    
                    # Warm up the model
                    dummy_frame = np.zeros((320, 240, 3), dtype=np.uint8)
                    self.model(dummy_frame, verbose=False, conf=0.5)
                    st.success(f"✅ Model loaded: {model_path}")
                    
                    # Get class names for filtering
                    if hasattr(self.model.model, 'names'):
                        st.session_state.available_classes = list(self.model.model.names.values())
                    
                    return True
                except Exception as e:
                    continue
            
            if self.model is None:
                st.error("❌ Could not load any YOLO model")
                return False
                
        except Exception as e:
            st.error(f"❌ Error loading model: {str(e)}")
            return False
        
        return True
    
    def setup_annotators(self):
        """Initialize annotation tools"""
        LINE_START = sv.Point(50, 240)
        LINE_END = sv.Point(430, 240)
        
        self.line_zone = LineZone(start=LINE_START, end=LINE_END)
        self.line_zone_annotator = LineZoneAnnotator(
            thickness=2, 
            text_thickness=1, 
            text_scale=0.5, 
            color=sv.Color.GREEN
        )
        self.label_annotator = sv.LabelAnnotator(
            text_position=sv.Position.TOP_LEFT, 
            text_thickness=1, 
            text_scale=0.4
        )
        self.box_annotator = sv.BoxAnnotator(thickness=1)
        self.trace_annotator = sv.TraceAnnotator(thickness=2, trace_length=50)
    
    def calculate_smooth_fps(self):
        """Calculate smooth FPS with moving average"""
        current_time = time.time()
        fps = 1.0 / max(current_time - self.last_frame_time, 0.001)
        self.last_frame_time = current_time
        
        self.fps_history.append(fps)
        if len(self.fps_history) > 10:
            self.fps_history.pop(0)
        
        return sum(self.fps_history) / len(self.fps_history)
    
    def update_heatmap(self, detections):
        """Update detection heatmap"""
        if len(detections.xyxy) > 0:
            for bbox in detections.xyxy:
                x1, y1, x2, y2 = bbox
                center_x = int((x1 + x2) / 2 * 480 / 640)  # Scale to heatmap size
                center_y = int((y1 + y2) / 2 * 360 / 480)
                
                # Add gaussian blob to heatmap
                y_min = max(0, center_y - 20)
                y_max = min(360, center_y + 20)
                x_min = max(0, center_x - 20)
                x_max = min(480, center_x + 20)
                
                st.session_state.heatmap_data[y_min:y_max, x_min:x_max] += 1
    
    def update_object_trails(self, detections):
        """Update object movement trails"""
        if st.session_state.show_trails and len(detections.xyxy) > 0 and detections.tracker_id is not None:
            for bbox, tracker_id in zip(detections.xyxy, detections.tracker_id):
                center_x = int((bbox[0] + bbox[2]) / 2)
                center_y = int((bbox[1] + bbox[3]) / 2)
                
                if tracker_id not in st.session_state.object_trails:
                    st.session_state.object_trails[tracker_id] = []
                
                st.session_state.object_trails[tracker_id].append((center_x, center_y))
                
                # Keep only recent trail points
                if len(st.session_state.object_trails[tracker_id]) > 30:
                    st.session_state.object_trails[tracker_id] = st.session_state.object_trails[tracker_id][-30:]
    
    def draw_trails(self, frame):
        """Draw object movement trails"""
        if st.session_state.show_trails:
            for tracker_id, trail in st.session_state.object_trails.items():
                if len(trail) > 1:
                    # Draw trail
                    for i in range(1, len(trail)):
                        alpha = i / len(trail)  # Fade effect
                        color = (int(255 * alpha), int(100 * alpha), int(50 * alpha))
                        cv2.line(frame, trail[i-1], trail[i], color, 2)
        return frame
    
    def check_zone_alerts(self, detections):
        """Check for zone-based alerts"""
        for zone_name, zone_config in st.session_state.zone_alerts.items():
            zone_rect = zone_config['rect']
            max_objects = zone_config['max_objects']
            
            objects_in_zone = 0
            if len(detections.xyxy) > 0:
                for bbox in detections.xyxy:
                    x1, y1, x2, y2 = bbox
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    
                    if (zone_rect['x'] <= center_x <= zone_rect['x'] + zone_rect['w'] and
                        zone_rect['y'] <= center_y <= zone_rect['y'] + zone_rect['h']):
                        objects_in_zone += 1
            
            if objects_in_zone > max_objects:
                st.session_state.alert_active = True
                return f"Zone '{zone_name}' alert: {objects_in_zone} objects detected!"
        
        return None
    
    def process_frame_advanced(self, frame):
        """Enhanced frame processing with new features"""
        if self.model is None:
            return frame, []
        
        try:
            # Skip frames for performance
            self.frame_skip += 1
            if self.frame_skip % 2 == 0:
                detection_frame = cv2.resize(frame, (320, 240))
                
                results = self.model(
                    detection_frame, 
                    verbose=False,
                    conf=st.session_state.confidence_threshold,
                    iou=0.5,
                    max_det=20
                )
                
                detections = sv.Detections.from_ultralytics(results[0])
                
                # Scale detections back
                height, width = frame.shape[:2]
                scale_x = width / 320
                scale_y = height / 240
                
                if len(detections.xyxy) > 0:
                    detections.xyxy[:, [0, 2]] *= scale_x
                    detections.xyxy[:, [1, 3]] *= scale_y
                
                # Filter by selected classes
                if st.session_state.selected_classes and len(detections.xyxy) > 0:
                    class_names = [self.model.model.names[int(class_id)] for class_id in detections.class_id]
                    mask = [name in st.session_state.selected_classes for name in class_names]
                    if any(mask):
                        indices = [i for i, m in enumerate(mask) if m]
                        detections.xyxy = detections.xyxy[indices]
                        detections.class_id = detections.class_id[indices]
                        detections.confidence = detections.confidence[indices]
                
                # Update tracker
                detections = self.byte_tracker.update_with_detections(detections)
                
                # Update features
                self.update_heatmap(detections)
                self.update_object_trails(detections)
                
                self.last_detections = detections
            else:
                detections = self.last_detections
            
            # Optimize frame for display
            display_frame = self.optimize_frame_for_web(frame)
            
            # Draw trails
            display_frame = self.draw_trails(display_frame)
            
            # Create labels
            labels = []
            if len(detections.xyxy) > 0 and detections.tracker_id is not None:
                for class_id, tracker_id, confidence in zip(
                    detections.class_id, detections.tracker_id, detections.confidence
                ):
                    class_name = self.model.model.names[class_id]
                    label = f"#{tracker_id} {class_name} ({confidence:.2f})"
                    labels.append(label)
            
            # Annotate frame
            annotated_frame = display_frame.copy()
            
            if len(detections.xyxy) > 0:
                # Scale detections for display
                display_detections = sv.Detections(
                    xyxy=detections.xyxy.copy(),
                    class_id=detections.class_id.copy() if detections.class_id is not None else None,
                    confidence=detections.confidence.copy() if detections.confidence is not None else None,
                    tracker_id=detections.tracker_id.copy() if detections.tracker_id is not None else None
                )
                
                display_height, display_width = display_frame.shape[:2]
                orig_height, orig_width = frame.shape[:2]
                
                scale_x = display_width / orig_width
                scale_y = display_height / orig_height
                
                display_detections.xyxy[:, [0, 2]] *= scale_x
                display_detections.xyxy[:, [1, 3]] *= scale_y
                
                # Draw annotations
                annotated_frame = self.box_annotator.annotate(
                    scene=annotated_frame, 
                    detections=display_detections
                )
                
                annotated_frame = self.label_annotator.annotate(
                    scene=annotated_frame, 
                    detections=display_detections, 
                    labels=labels
                )
                
                # Draw trails for display
                if st.session_state.show_trails:
                    annotated_frame = self.trace_annotator.annotate(
                        scene=annotated_frame,
                        detections=display_detections
                    )
                
                # Update line counter
                if self.line_zone:
                    self.line_zone.trigger(detections)
                    annotated_frame = self.line_zone_annotator.annotate(
                        annotated_frame, line_counter=self.line_zone
                    )
            
            # Draw custom zones
            for zone_name, zone_config in st.session_state.zone_alerts.items():
                zone_rect = zone_config['rect']
                # Scale zone for display
                x = int(zone_rect['x'] * scale_x)
                y = int(zone_rect['y'] * scale_y)
                w = int(zone_rect['w'] * scale_x)
                h = int(zone_rect['h'] * scale_y)
                
                cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
                cv2.putText(annotated_frame, zone_name, (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # Check alerts
            zone_alert = self.check_zone_alerts(detections)
            
            # Prepare detection data
            detection_list = []
            if len(detections.xyxy) > 0 and detections.tracker_id is not None:
                for class_id, tracker_id, confidence, bbox in zip(
                    detections.class_id, detections.tracker_id, 
                    detections.confidence, detections.xyxy
                ):
                    class_name = self.model.model.names[class_id]
                    x1, y1, x2, y2 = bbox
                    detection_data = {
                        'id': int(tracker_id),
                        'class': class_name,
                        'confidence': float(confidence),
                        'bbox': [int(x1), int(y1), int(x2-x1), int(y2-y1)],
                        'timestamp': datetime.now(),
                        'alert': zone_alert is not None
                    }
                    detection_list.append(detection_data)
                    
                    # Update object stats
                    if class_name not in st.session_state.object_stats:
                        st.session_state.object_stats[class_name] = 0
                    st.session_state.object_stats[class_name] += 1
            
            # Record frame if recording
            if st.session_state.recording:
                st.session_state.recorded_frames.append(annotated_frame.copy())
                if len(st.session_state.recorded_frames) > 300:  # Limit to 300 frames
                    st.session_state.recorded_frames.pop(0)
            
            return annotated_frame, detection_list
            
        except Exception as e:
            st.error(f"Error processing frame: {str(e)}")
            return self.optimize_frame_for_web(frame), []
    
    def optimize_frame_for_web(self, frame):
        """Optimize frame for web display"""
        target_width = 480
        target_height = 360
        
        frame_resized = cv2.resize(
            frame, 
            (target_width, target_height), 
            interpolation=cv2.INTER_LINEAR
        )
        
        frame_smooth = cv2.bilateralFilter(frame_resized, 5, 80, 80)
        frame_enhanced = cv2.convertScaleAbs(frame_smooth, alpha=1.1, beta=5)
        
        return frame_enhanced
    
    def start_camera_optimized(self, camera_source=0):
        """Initialize camera with optimal settings"""
        try:
            if self.webcam is not None:
                self.webcam.release()
            
            self.webcam = cv2.VideoCapture(camera_source)
            
            self.webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.webcam.set(cv2.CAP_PROP_FPS, 30)
            self.webcam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.webcam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
            
            # Warm up camera
            for _ in range(3):
                ret, _ = self.webcam.read()
                if not ret:
                    break
                time.sleep(0.1)
            
            return self.webcam.isOpened()
            
        except Exception as e:
            st.error(f"Camera initialization error: {str(e)}")
            return False
    
    def stop_camera(self):
        """Safely stop camera"""
        if self.webcam is not None:
            self.webcam.release()
            self.webcam = None
            cv2.destroyAllWindows()
    
    def take_snapshot(self, frame):
        """Take a snapshot of current frame"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        snapshot_data = {
            'timestamp': timestamp,
            'frame': frame.copy(),
            'detections': st.session_state.current_detections.copy(),
            'counts': {
                'in': st.session_state.line_in_count,
                'out': st.session_state.line_out_count,
                'total': len(st.session_state.current_detections)
            }
        }
        st.session_state.snapshots.append(snapshot_data)
        return timestamp

def create_advanced_sidebar():
    """Create enhanced sidebar with new features"""
    with st.sidebar:
        st.header("🎛️ Advanced Controls")
        
        # Camera Settings
        with st.expander("📹 Camera Settings", expanded=True):
            camera_source = st.selectbox("Camera Source", [0, 1, 2], index=0)
            st.session_state.confidence_threshold = st.slider(
                "Confidence Threshold", 0.1, 1.0, 0.5, 0.05
            )
        
        # Class Filtering
        with st.expander("🎯 Detection Filters"):
            if 'available_classes' in st.session_state:
                st.session_state.selected_classes = st.multiselect(
                    "Filter Classes", 
                    st.session_state.available_classes,
                    default=[]
                )
            
            st.session_state.filter_confidence = st.slider(
                "Display Confidence", 0.1, 1.0, 0.3, 0.05
            )
        
        # Performance Settings
        with st.expander("⚡ Performance & Display"):
            show_fps = st.checkbox("Show FPS", value=True)
            st.session_state.show_trails = st.checkbox("Show Object Trails", value=False)
            smooth_mode = st.checkbox("Smooth Mode", value=True)
        
        # Recording Controls
        with st.expander("📹 Recording & Snapshots"):
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🔴 Start/Stop Recording"):
                    st.session_state.recording = not st.session_state.recording
                    if st.session_state.recording:
                        st.success("Recording started!")
                    else:
                        st.success("Recording stopped!")
            
            with col2:
                if st.button("📸 Take Snapshot"):
                    if st.session_state.last_frame is not None:
                        timestamp = st.session_state.get('detection_app').take_snapshot(st.session_state.last_frame)
                        st.success(f"Snapshot saved: {timestamp}")
        
        # Alert Settings
        with st.expander("🚨 Alert Configuration"):
            st.session_state.alert_threshold = st.number_input(
                "Object Count Alert", min_value=1, max_value=50, value=5
            )
            
            # Zone alert configuration
            st.subheader("Detection Zones")
            zone_name = st.text_input("Zone Name", value="Zone_1")
            
            col1, col2 = st.columns(2)
            with col1:
                zone_x = st.number_input("X Position", 0, 640, 100)
                zone_w = st.number_input("Width", 10, 640, 200)
            with col2:
                zone_y = st.number_input("Y Position", 0, 480, 100)
                zone_h = st.number_input("Height", 10, 480, 150)
            
            max_objects_in_zone = st.number_input("Max Objects in Zone", 1, 20, 3)
            
            if st.button("Add Detection Zone"):
                st.session_state.zone_alerts[zone_name] = {
                    'rect': {'x': zone_x, 'y': zone_y, 'w': zone_w, 'h': zone_h},
                    'max_objects': max_objects_in_zone
                }
                st.success(f"Zone '{zone_name}' added!")
        
        # Control Buttons
        with st.expander("▶️ Control Panel", expanded=True):
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("🚀 Start Detection", use_container_width=True):
                    app = st.session_state.detection_app
                    if app.start_camera_optimized(camera_source):
                        st.session_state.detection_running = True
                        st.session_state.session_start_time = datetime.now()
                        st.success("Detection started!")
                    else:
                        st.error("Failed to start camera!")
            
            with col2:
                if st.button("⏹️ Stop Detection", use_container_width=True):
                    st.session_state.detection_running = False
                    st.session_state.detection_app.stop_camera()
                    st.success("Detection stopped!")
            
            if st.button("🔄 Reset All", use_container_width=True):
                # Reset counters and data
                st.session_state.line_in_count = 0
                st.session_state.line_out_count = 0
                st.session_state.frame_count = 0
                st.session_state.detection_data = []
                st.session_state.object_stats = {}
                st.session_state.heatmap_data = np.zeros((360, 480))
                st.session_state.object_trails = {}
                st.session_state.alert_active = False
                
                app = st.session_state.detection_app
                if app.line_zone:
                    app.line_zone.in_count = 0
                    app.line_zone.out_count = 0
                
                st.success("All data reset!")
        
        # Export Options
        with st.expander("💾 Export & Data"):
            if st.button("📊 Export Detection Data"):
                if st.session_state.detection_data:
                    df = pd.DataFrame(st.session_state.detection_data)
                    csv = df.to_csv(index=False)
                    st.download_button(
                        "Download CSV",
                        csv,
                        f"detection_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        "text/csv"
                    )
            
            if st.button("📈 Export Statistics"):
                stats = {
                    'session_duration': str(datetime.now() - st.session_state.session_start_time),
                    'total_frames': st.session_state.frame_count,
                    'objects_detected': st.session_state.object_stats,
                    'line_crossings': {
                        'in': st.session_state.line_in_count,
                        'out': st.session_state.line_out_count
                    }
                }
                json_str = json.dumps(stats, indent=2, default=str)
                st.download_button(
                    "Download JSON",
                    json_str,
                    f"session_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    "application/json"
                )

def create_main_interface():
    """Create the main interface with enhanced features"""
    # Header with session info
    session_duration = datetime.now() - st.session_state.session_start_time
    st.markdown(f"""
    <div class="main-header">
        <h1>🎯 Advanced Object Detection Dashboard</h1>
        <p>Session Duration: {str(session_duration).split('.')[0]} | Enhanced with AI Analytics</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Alert Banner
    if st.session_state.alert_active:
        st.markdown("""
        <div class="alert-banner">
            🚨 ALERT: Detection threshold exceeded or zone violation detected!
        </div>
        """, unsafe_allow_html=True)
        # Reset alert after showing
        st.session_state.alert_active = False
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📹 Live Video Feed")
        
        # Enhanced status indicator
        recording_status = "🔴 Recording" if st.session_state.recording else ""
        status_color = "status-active" if st.session_state.detection_running else "status-inactive"
        if st.session_state.recording:
            status_color = "status-recording"
        
        status_text = "Active" if st.session_state.detection_running else "Inactive"
        fps_text = f"FPS: {st.session_state.fps:.1f}"
        
        st.markdown(f"""
        <div style="margin-bottom: 1rem;">
            <span class="status-indicator {status_color}"></span>
            <strong>Status:</strong> {status_text} {recording_status} | 
            <strong>Frame:</strong> {st.session_state.frame_count} | 
            <strong>{fps_text}</strong> |
            <strong>Objects:</strong> {len(st.session_state.current_detections)}
        </div>
        """, unsafe_allow_html=True)
        
        # Video container
        video_placeholder = st.empty()
        
        # Process video feed
        if st.session_state.detection_running and st.session_state.detection_app.webcam is not None:
            try:
                ret, frame = st.session_state.detection_app.webcam.read()
                if ret:
                    # Calculate FPS
                    current_fps = st.session_state.detection_app.calculate_smooth_fps()
                    st.session_state.fps = current_fps
                    
                    # Process frame with advanced features
                    processed_frame, detections = st.session_state.detection_app.process_frame_advanced(frame)
                    
                    # Update session state
                    st.session_state.frame_count += 1
                    st.session_state.current_detections = detections
                    
                    # Check for alerts
                    if len(detections) > st.session_state.alert_threshold:
                        st.session_state.alert_active = True
                    
                    # Update line counts
                    if st.session_state.detection_app.line_zone:
                        st.session_state.line_in_count = st.session_state.detection_app.line_zone.in_count
                        st.session_state.line_out_count = st.session_state.detection_app.line_zone.out_count
                    
                    # Store detection data
                    current_time = datetime.now()
                    detection_entry = {
                        'timestamp': current_time,
                        'count': len(detections),
                        'in_count': st.session_state.line_in_count,
                        'out_count': st.session_state.line_out_count,
                        'fps': current_fps,
                        'objects': [d['class'] for d in detections]
                    }
                    st.session_state.detection_data.append(detection_entry)
                    
                    # Keep only recent data for performance
                    if len(st.session_state.detection_data) > 100:
                        st.session_state.detection_data = st.session_state.detection_data[-100:]
                    
                    # Display frame
                    processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                    st.session_state.last_frame = processed_frame_rgb
                    
                    video_placeholder.image(
                        processed_frame_rgb, 
                        channels="RGB", 
                        use_column_width=True,
                        clamp=True
                    )
                    
                else:
                    if st.session_state.last_frame is not None:
                        video_placeholder.image(
                            st.session_state.last_frame,
                            channels="RGB",
                            use_column_width=True,
                            clamp=True
                        )
                    else:
                        st.error("Failed to capture frame from camera")
                        st.session_state.detection_running = False
                        
            except Exception as e:
                st.error(f"Camera error: {str(e)}")
                st.session_state.detection_running = False
                st.session_state.detection_app.stop_camera()
        else:
            # Show placeholder
            placeholder_frame = create_advanced_placeholder()
            video_placeholder.image(
                placeholder_frame, 
                channels="RGB", 
                use_column_width=True,
                clamp=True
            )
    
    with col2:
        # Enhanced Statistics Panel
        create_statistics_panel()

def create_statistics_panel():
    """Create enhanced statistics panel"""
    st.subheader("📊 Live Analytics")
    
    # Real-time metrics
    col1_metrics, col2_metrics = st.columns(2)
    
    with col1_metrics:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{len(st.session_state.current_detections)}</h3>
            <p>Live Objects</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="metric-card" style="margin-top: 1rem;">
            <h3>{st.session_state.line_in_count}</h3>
            <p>Line In</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2_metrics:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{st.session_state.line_out_count}</h3>
            <p>Line Out</p>
        </div>
        """, unsafe_allow_html=True)
        
        total_detected = sum(st.session_state.object_stats.values()) if st.session_state.object_stats else 0
        st.markdown(f"""
        <div class="metric-card" style="margin-top: 1rem;">
            <h3>{total_detected}</h3>
            <p>Total Detected</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Object Statistics
    st.subheader("📈 Object Statistics")
    if st.session_state.object_stats:
        # Create a simple bar chart
        stats_df = pd.DataFrame(
            list(st.session_state.object_stats.items()),
            columns=['Class', 'Count']
        )
        fig_stats = px.bar(
            stats_df, 
            x='Class', 
            y='Count',
            title='Objects Detected by Class'
        )
        fig_stats.update_layout(height=250, showlegend=False)
        st.plotly_chart(fig_stats, use_container_width=True)
    else:
        st.info("No object statistics available yet")
    
    # Current Detections with enhanced info
    st.subheader("🎯 Live Detections")
    
    if st.session_state.current_detections:
        for i, detection in enumerate(st.session_state.current_detections[:8]):  # Show up to 8
            alert_class = "alert" if detection.get('alert', False) else ""
            confidence_color = "🟢" if detection['confidence'] > 0.8 else "🟡" if detection['confidence'] > 0.6 else "🔴"
            
            st.markdown(f"""
            <div class="detection-item {alert_class}">
                <strong>#{detection['id']} {detection['class']}</strong> {confidence_color}<br>
                <small>Confidence: {detection['confidence']:.1%}</small><br>
                <small>Position: ({detection['bbox'][0]}, {detection['bbox'][1]})</small>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No objects currently detected")
    
    # Zone Status
    if st.session_state.zone_alerts:
        st.subheader("🗺️ Detection Zones")
        for zone_name, zone_config in st.session_state.zone_alerts.items():
            objects_in_zone = 0  # This would be calculated in real processing
            max_objects = zone_config['max_objects']
            status = "🟢" if objects_in_zone <= max_objects else "🔴"
            
            st.markdown(f"""
            <div class="feature-card">
                <strong>{zone_name}</strong> {status}<br>
                <small>Objects: {objects_in_zone}/{max_objects}</small>
            </div>
            """, unsafe_allow_html=True)

def create_analytics_tabs():
    """Create analytics tabs with advanced features"""
    if st.session_state.detection_data and len(st.session_state.detection_data) > 5:
        st.subheader("📊 Advanced Analytics")
        
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Trends", "🔥 Heatmap", "📸 Snapshots", "📋 Activity Log"])
        
        with tab1:
            create_trends_analysis()
        
        with tab2:
            create_heatmap_view()
            
        with tab3:
            create_snapshots_view()
            
        with tab4:
            create_activity_log()

def create_trends_analysis():
    """Create trend analysis charts"""
    df = pd.DataFrame(st.session_state.detection_data[-50:])  # Last 50 points
    
    col1_chart, col2_chart = st.columns(2)
    
    with col1_chart:
        # Objects over time
        fig_objects = px.line(
            df, 
            x='timestamp', 
            y='count', 
            title='Objects Detected Over Time',
            line_shape='spline'
        )
        fig_objects.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig_objects, use_container_width=True)
        
        # Line crossings
        fig_crossings = go.Figure()
        fig_crossings.add_trace(go.Scatter(
            x=df['timestamp'], 
            y=df['in_count'], 
            mode='lines', 
            name='In Count',
            line=dict(color='green')
        ))
        fig_crossings.add_trace(go.Scatter(
            x=df['timestamp'], 
            y=df['out_count'], 
            mode='lines', 
            name='Out Count',
            line=dict(color='red')
        ))
        fig_crossings.update_layout(
            title='Line Crossing Trends',
            height=300,
            xaxis_title='Time',
            yaxis_title='Count'
        )
        st.plotly_chart(fig_crossings, use_container_width=True)
    
    with col2_chart:
        # FPS monitoring
        fig_fps = px.line(
            df, 
            x='timestamp', 
            y='fps', 
            title='Performance (FPS)',
            line_shape='spline'
        )
        fig_fps.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig_fps, use_container_width=True)
        
        # Object class distribution
        all_objects = []
        for entry in st.session_state.detection_data[-20:]:
            all_objects.extend(entry.get('objects', []))
        
        if all_objects:
            from collections import Counter
            object_counts = Counter(all_objects)
            
            fig_pie = px.pie(
                values=list(object_counts.values()),
                names=list(object_counts.keys()),
                title='Recent Object Distribution'
            )
            fig_pie.update_layout(height=300)
            st.plotly_chart(fig_pie, use_container_width=True)

def create_heatmap_view():
    """Create detection heatmap visualization"""
    st.write("**Detection Heatmap** - Areas with most object activity")
    
    if np.sum(st.session_state.heatmap_data) > 0:
        # Normalize heatmap data
        heatmap_normalized = st.session_state.heatmap_data / np.max(st.session_state.heatmap_data)
        
        # Create heatmap visualization
        fig_heatmap = px.imshow(
            heatmap_normalized,
            color_continuous_scale='hot',
            title='Object Detection Heatmap',
            aspect='auto'
        )
        fig_heatmap.update_layout(height=400)
        st.plotly_chart(fig_heatmap, use_container_width=True)
        
        # Heatmap statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Hottest Spot", f"({np.argmax(st.session_state.heatmap_data) % 480}, {np.argmax(st.session_state.heatmap_data) // 480})")
        with col2:
            st.metric("Total Detections", f"{int(np.sum(st.session_state.heatmap_data))}")
        with col3:
            st.metric("Coverage", f"{np.count_nonzero(st.session_state.heatmap_data)}/{st.session_state.heatmap_data.size}")
    else:
        st.info("No heatmap data available yet. Start detection to see activity patterns.")

def create_snapshots_view():
    """Create snapshots gallery"""
    st.write("**Saved Snapshots** - Key moments captured")
    
    if st.session_state.snapshots:
        # Display snapshots in a grid
        cols = st.columns(3)
        for i, snapshot in enumerate(st.session_state.snapshots[-9:]):  # Show last 9
            with cols[i % 3]:
                st.image(snapshot['frame'], caption=f"Snapshot {snapshot['timestamp']}", use_column_width=True)
                st.write(f"Objects: {snapshot['counts']['total']}")
                st.write(f"In/Out: {snapshot['counts']['in']}/{snapshot['counts']['out']}")
                
                # Show detected objects
                if snapshot['detections']:
                    detected_classes = [d['class'] for d in snapshot['detections']]
                    st.write(f"Classes: {', '.join(set(detected_classes))}")
        
        # Clear snapshots button
        if st.button("🗑️ Clear All Snapshots"):
            st.session_state.snapshots = []
            st.success("Snapshots cleared!")
    else:
        st.info("No snapshots saved yet. Use the 📸 Take Snapshot button to capture moments.")

def create_activity_log():
    """Create detailed activity log"""
    st.write("**Activity Log** - Detailed detection events")
    
    if st.session_state.detection_data:
        # Create detailed log
        log_data = []
        for i, entry in enumerate(st.session_state.detection_data[-20:]):  # Last 20 entries
            log_data.append({
                'Time': entry['timestamp'].strftime('%H:%M:%S'),
                'Objects': entry['count'],
                'Line In': entry['in_count'],
                'Line Out': entry['out_count'],
                'FPS': f"{entry['fps']:.1f}",
                'Classes': ', '.join(set(entry.get('objects', []))) if entry.get('objects') else 'None'
            })
        
        # Display as table
        log_df = pd.DataFrame(log_data)
        st.dataframe(log_df, use_container_width=True, height=400)
        
        # Export log
        if st.button("📄 Export Activity Log"):
            csv = log_df.to_csv(index=False)
            st.download_button(
                "Download Activity Log",
                csv,
                f"activity_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv"
            )
    else:
        st.info("No activity logged yet. Start detection to see events.")

def create_advanced_placeholder():
    """Create an advanced placeholder frame"""
    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    
    # Create animated gradient background
    current_time = time.time()
    wave_offset = int(current_time * 20) % 360
    
    for y in range(360):
        intensity = int(30 + 25 * np.sin((y + wave_offset) * 0.02))
        frame[y, :] = [intensity, intensity, intensity + 20]
    
    # Add animated text
    texts = [
        "🎯 Advanced Object Detection Ready",
        "Click 'Start Detection' to begin",
        "Enhanced with AI Analytics"
    ]
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, text in enumerate(texts):
        font_scale = 0.8 if i == 0 else 0.6
        thickness = 2 if i == 0 else 1
        
        (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
        x = (480 - text_width) // 2
        y = 150 + i * 40
        
        cv2.putText(frame, text, (x, y), font, font_scale, (255, 255, 255), thickness)
    
    # Add feature indicators
    features = ["🔥 Heatmaps", "📊 Analytics", "🚨 Alerts", "📸 Snapshots"]
    for i, feature in enumerate(features):
        x = 60 + (i % 2) * 200
        y = 280 + (i // 2) * 30
        cv2.putText(frame, feature, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    return frame

def main():
    # Initialize the enhanced detection app
    if 'detection_app' not in st.session_state:
        st.session_state.detection_app = AdvancedObjectDetectionApp()
    
    # Create sidebar
    create_advanced_sidebar()
    
    # Create main interface
    create_main_interface()
    
    # Create analytics section
    create_analytics_tabs()
    
    # Auto-refresh for smooth operation
    if st.session_state.detection_running:
        time.sleep(0.05)  # 20 FPS for smooth display
        st.rerun()

if __name__ == "__main__":
    main()