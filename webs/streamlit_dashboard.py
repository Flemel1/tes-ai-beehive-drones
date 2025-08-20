import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import time
import threading
from queue import Queue
import supervision as sv
from ultralytics import YOLO
from supervision import LineZone, LineZoneAnnotator

# Page configuration
st.set_page_config(
    page_title="Object Detection Dashboard",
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
    
    .video-container {
        background: #000;
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        position: relative;
    }
    
    .video-overlay {
        position: absolute;
        top: 10px;
        left: 10px;
        background: rgba(0, 0, 0, 0.7);
        color: white;
        padding: 5px 10px;
        border-radius: 5px;
        font-size: 12px;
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
    
    /* Smooth video styling */
    .video-frame {
        transition: opacity 0.1s ease-in-out;
        image-rendering: -webkit-optimize-contrast;
        image-rendering: optimize-contrast;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'detection_running' not in st.session_state:
    st.session_state.detection_running = False
if 'current_detections' not in st.session_state:
    st.session_state.current_detections = []
if 'line_in_count' not in st.session_state:
    st.session_state.line_in_count = 0
if 'line_out_count' not in st.session_state:
    st.session_state.line_out_count = 0
if 'frame_count' not in st.session_state:
    st.session_state.frame_count = 0
if 'detection_data' not in st.session_state:
    st.session_state.detection_data = []
if 'fps' not in st.session_state:
    st.session_state.fps = 0
if 'frame_buffer' not in st.session_state:
    st.session_state.frame_buffer = Queue(maxsize=3)
if 'last_frame' not in st.session_state:
    st.session_state.last_frame = None

class SmoothObjectDetectionApp:
    def __init__(self):
        self.model = None
        self.webcam = None
        self.byte_tracker = sv.ByteTrack()
        self.line_zone = None
        self.frame_queue = Queue(maxsize=3)  # Reduced buffer size
        self.detection_thread = None
        self.running = False
        self.last_frame_time = time.time()
        self.fps_history = []
        self.frame_skip = 0  # Skip frames for smoother performance
        self.last_detections = sv.Detections.empty()  # Initialize last_detections
        self.setup_model()
        self.setup_annotators()
        
    def setup_model(self):
        """Initialize YOLO model with better error handling"""
        try:
            model_options = ['yolov8n.pt', 'best.pt', 'best_2.pt']
            for model_path in model_options:
                try:
                    self.model = YOLO(model_path)
                    # Set model to evaluation mode and optimize
                    self.model.model.eval()
                    
                    # Warm up the model with smaller dummy frame
                    dummy_frame = np.zeros((320, 240, 3), dtype=np.uint8)
                    self.model(dummy_frame, verbose=False, conf=0.5)
                    st.success(f"✅ Model loaded: {model_path}")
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
        """Initialize annotation tools with better styling"""
        LINE_START = sv.Point(50, 240)  # Adjusted for smaller frame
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
    
    def calculate_smooth_fps(self):
        """Calculate smooth FPS with moving average"""
        current_time = time.time()
        fps = 1.0 / max(current_time - self.last_frame_time, 0.001)
        self.last_frame_time = current_time
        
        # Keep FPS history for smoothing
        self.fps_history.append(fps)
        if len(self.fps_history) > 10:
            self.fps_history.pop(0)
        
        # Return smoothed FPS
        return sum(self.fps_history) / len(self.fps_history)
    
    def optimize_frame_for_web(self, frame):
        """Optimize frame for smooth web display"""
        # Resize to optimal web resolution
        target_width = 480
        target_height = 360
        
        # Resize with high quality interpolation
        frame_resized = cv2.resize(
            frame, 
            (target_width, target_height), 
            interpolation=cv2.INTER_LINEAR
        )
        
        # Apply subtle smoothing filter
        frame_smooth = cv2.bilateralFilter(frame_resized, 5, 80, 80)
        
        # Enhance contrast slightly for better web display
        frame_enhanced = cv2.convertScaleAbs(frame_smooth, alpha=1.1, beta=5)
        
        return frame_enhanced
    
    def process_frame_optimized(self, frame):
        """Process frame with optimized performance for smooth display"""
        if self.model is None:
            return frame, []
        
        try:
            # Skip frames for smoother performance
            self.frame_skip += 1
            if self.frame_skip % 2 == 0:  # Process every 2nd frame
                # Use smaller resolution for detection
                detection_frame = cv2.resize(frame, (320, 240))
                
                # Run detection with optimized settings
                results = self.model(
                    detection_frame, 
                    verbose=False,
                    conf=0.6,  # Higher confidence for stability
                    iou=0.5,   # Higher IoU for stability
                    max_det=20  # Limit detections
                )
                
                detections = sv.Detections.from_ultralytics(results[0])
                
                # Scale detections back to original frame size
                height, width = frame.shape[:2]
                scale_x = width / 320
                scale_y = height / 240
                
                if len(detections.xyxy) > 0:
                    detections.xyxy[:, [0, 2]] *= scale_x
                    detections.xyxy[:, [1, 3]] *= scale_y
                
                # Update tracker
                detections = self.byte_tracker.update_with_detections(detections)
                
                # Store detections for next frame
                self.last_detections = detections
            else:
                # Use previous detections for smoother display
                detections = self.last_detections
            
            # Optimize frame for web display
            display_frame = self.optimize_frame_for_web(frame)
            
            # Create smooth labels
            labels = []
            if len(detections.xyxy) > 0 and detections.tracker_id is not None:
                for class_id, tracker_id, confidence in zip(
                    detections.class_id, detections.tracker_id, detections.confidence
                ):
                    class_name = self.model.model.names[class_id]
                    label = f"#{tracker_id} {class_name}"
                    labels.append(label)
            
            # Annotate with optimized settings
            annotated_frame = display_frame.copy()
            
            # Scale detections for display frame
            if len(detections.xyxy) > 0:
                # Create new detections object for display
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
                
                # Update line counter with original detections
                if self.line_zone:
                    # Use original detections for line counting
                    self.line_zone.trigger(detections)
                    annotated_frame = self.line_zone_annotator.annotate(
                        annotated_frame, line_counter=self.line_zone
                    )
            
            # Prepare detection data
            detection_list = []
            if len(detections.xyxy) > 0 and detections.tracker_id is not None:
                for class_id, tracker_id, confidence, bbox in zip(
                    detections.class_id, detections.tracker_id, 
                    detections.confidence, detections.xyxy
                ):
                    class_name = self.model.model.names[class_id]
                    x1, y1, x2, y2 = bbox
                    detection_list.append({
                        'id': int(tracker_id),
                        'class': class_name,
                        'confidence': float(confidence),
                        'bbox': [int(x1), int(y1), int(x2-x1), int(y2-y1)]
                    })
            
            return annotated_frame, detection_list
            
        except Exception as e:
            st.error(f"Error processing frame: {str(e)}")
            return self.optimize_frame_for_web(frame), []
    
    def start_camera_optimized(self, camera_source=0):
        """Initialize camera with settings optimized for smooth web display"""
        try:
            if self.webcam is not None:
                self.webcam.release()
            
            self.webcam = cv2.VideoCapture(camera_source)
            
            # Set optimal camera properties for smooth streaming
            self.webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.webcam.set(cv2.CAP_PROP_FPS, 30)
            self.webcam.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimal buffer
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

def create_smooth_placeholder():
    """Create a smooth placeholder frame"""
    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    
    # Create smooth gradient background
    for y in range(360):
        intensity = int(20 + (y / 360) * 60)
        frame[y, :] = [intensity, intensity, intensity]
    
    # Add smooth text
    text = "Click 'Start Detection' to begin"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x = (480 - text_width) // 2
    y = (360 + text_height) // 2
    
    # Draw text with smooth outline
    cv2.putText(frame, text, (x, y), font, font_scale, (255, 255, 255), thickness)
    
    return frame

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎯 Smooth Object Detection Dashboard</h1>
        <p>Optimized for Smooth Web Performance</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize the detection app
    if 'detection_app' not in st.session_state:
        st.session_state.detection_app = SmoothObjectDetectionApp()
    
    app = st.session_state.detection_app
    
    # Sidebar controls
    with st.sidebar:
        st.header("🎛️ Controls")
        
        # Camera settings
        st.subheader("📹 Camera Settings")
        camera_source = st.selectbox("Camera Source", [0, 1, 2], index=0)
        
        # Performance settings
        st.subheader("⚡ Performance")
        show_fps = st.checkbox("Show FPS", value=True)
        smooth_mode = st.checkbox("Smooth Mode", value=True, help="Optimized for smooth display")
        
        # Control buttons
        st.subheader("▶️ Control Panel")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🚀 Start Detection", use_container_width=True):
                if app.start_camera_optimized(camera_source):
                    st.session_state.detection_running = True
                    st.success("Detection started!")
                else:
                    st.error("Failed to start camera!")
        
        with col2:
            if st.button("⏹️ Stop Detection", use_container_width=True):
                st.session_state.detection_running = False
                app.stop_camera()
                st.success("Detection stopped!")
        
        # Reset counters
        if st.button("🔄 Reset Counters", use_container_width=True):
            st.session_state.line_in_count = 0
            st.session_state.line_out_count = 0
            st.session_state.frame_count = 0
            st.session_state.detection_data = []
            if app.line_zone:
                app.line_zone.in_count = 0
                app.line_zone.out_count = 0
            st.success("Counters reset!")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📹 Live Video Feed")
        
        # Status indicator
        status_color = "status-active" if st.session_state.detection_running else "status-inactive"
        status_text = "Active" if st.session_state.detection_running else "Inactive"
        
        fps_text = f"FPS: {st.session_state.fps:.1f}" if show_fps else ""
        
        st.markdown(f"""
        <div style="margin-bottom: 1rem;">
            <span class="status-indicator {status_color}"></span>
            <strong>Status:</strong> {status_text} | 
            <strong>Frame:</strong> {st.session_state.frame_count} | 
            <strong>{fps_text}</strong>
        </div>
        """, unsafe_allow_html=True)
        
        # Video container with smooth styling
        video_placeholder = st.empty()
        
        # Real-time detection with smooth optimization
        if st.session_state.detection_running and app.webcam is not None:
            try:
                ret, frame = app.webcam.read()
                if ret:
                    # Calculate smooth FPS
                    current_fps = app.calculate_smooth_fps()
                    st.session_state.fps = current_fps
                    
                    # Process frame with optimization
                    processed_frame, detections = app.process_frame_optimized(frame)
                    
                    # Update session state
                    st.session_state.frame_count += 1
                    st.session_state.current_detections = detections
                    
                    if app.line_zone:
                        st.session_state.line_in_count = app.line_zone.in_count
                        st.session_state.line_out_count = app.line_zone.out_count
                    
                    # Store detection data
                    current_time = datetime.now()
                    st.session_state.detection_data.append({
                        'timestamp': current_time,
                        'count': len(detections),
                        'in_count': st.session_state.line_in_count,
                        'out_count': st.session_state.line_out_count,
                        'fps': current_fps
                    })
                    
                    # Keep only recent data
                    if len(st.session_state.detection_data) > 50:
                        st.session_state.detection_data = st.session_state.detection_data[-50:]
                    
                    # Display with smooth transition
                    processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                    
                    # Store current frame for smooth transitions
                    st.session_state.last_frame = processed_frame_rgb
                    
                    video_placeholder.image(
                        processed_frame_rgb, 
                        channels="RGB", 
                        use_column_width=True,
                        clamp=True
                    )
                else:
                    # Try to display last good frame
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
                app.stop_camera()
        else:
            # Show smooth placeholder when not running
            placeholder_frame = create_smooth_placeholder()
            video_placeholder.image(
                placeholder_frame, 
                channels="RGB", 
                use_column_width=True,
                clamp=True
            )
    
    with col2:
        st.subheader("📊 Statistics")
        
        # Metrics with smooth animations
        col1_metrics, col2_metrics = st.columns(2)
        
        with col1_metrics:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{len(st.session_state.current_detections)}</h3>
                <p>Objects</p>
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
            
            avg_conf = 0
            if st.session_state.current_detections:
                avg_conf = sum(d['confidence'] for d in st.session_state.current_detections) / len(st.session_state.current_detections)
            
            st.markdown(f"""
            <div class="metric-card" style="margin-top: 1rem;">
                <h3>{avg_conf:.1%}</h3>
                <p>Avg Confidence</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Current Detections
        st.subheader("🎯 Current Detections")
        
        if st.session_state.current_detections:
            for detection in st.session_state.current_detections[:5]:  # Limit to 5 for performance
                st.markdown(f"""
                <div class="detection-item">
                    <strong>#{detection['id']} {detection['class']}</strong><br>
                    <small>Confidence: {detection['confidence']:.1%}</small>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No objects detected")
    
    # Simplified charts for better performance
    if st.session_state.detection_data and len(st.session_state.detection_data) > 5:
        st.subheader("📈 Real-time Analytics")
        
        # Create DataFrame for plotting
        df = pd.DataFrame(st.session_state.detection_data[-30:])  # Last 30 points only
        
        col1_chart, col2_chart = st.columns(2)
        
        with col1_chart:
            # Simple objects chart
            fig_objects = px.line(
                df, 
                x='timestamp', 
                y='count', 
                title='Objects Detected',
            )
            fig_objects.update_layout(height=250, showlegend=False)
            st.plotly_chart(fig_objects, use_container_width=True)
        
        with col2_chart:
            # Simple FPS chart
            if show_fps:
                fig_fps = px.line(
                    df, 
                    x='timestamp', 
                    y='fps', 
                    title='Performance (FPS)',
                )
                fig_fps.update_layout(height=250, showlegend=False)
                st.plotly_chart(fig_fps, use_container_width=True)
    
    # Optimized refresh rate
    if st.session_state.detection_running:
        if smooth_mode:
            time.sleep(0.05)  # 20 FPS for smooth display
        else:
            time.sleep(0.033)  # 30 FPS
        st.rerun()

if __name__ == "__main__":
    main()