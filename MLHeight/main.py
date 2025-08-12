import base64
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import tensorflow as tf
import joblib
import mediapipe as mp
from ultralytics import YOLO

# --- 1. Initialize FastAPI App & Models ---
app = FastAPI(
    title="Height Prediction API",
    description="Predicts height from an image using door detection and pose estimation.",
    version="2.0.0"
)

# MediaPipe Initialization
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=True, model_complexity=2, min_detection_confidence=0.5)

# Load your models
try:
    door_detector_model = YOLO('models/best.pt')
    scaler = joblib.load('models/height_scaler.save')
    interpreter = tf.lite.Interpreter(model_path='models/height_model.tflite')
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print("✅ All models loaded successfully.")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    door_detector_model = scaler = interpreter = None

# --- 2. Helper Functions from your Notebook ---

def get_door_bbox_from_model(image, model):
    """Detects a door and returns the bounding box with the highest confidence."""
    if model is None: return None
    results = model(image, verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy()
    confs = results[0].boxes.conf.cpu().numpy()
    if len(boxes) == 0: return None
    return boxes[np.argmax(confs)]

def extract_features(image, door_bbox):
    """Extracts pose and calibration features from the image."""
    try:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = pose.process(image_rgb)
        if not result.pose_landmarks:
            return None, None

        landmarks = result.pose_landmarks.landmark
        h_img, w_img, _ = image.shape

        person_pixel_height = ((landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y + landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y) / 2 - landmarks[mp_pose.PoseLandmark.NOSE.value].y) * h_img
        
        calibrated_height, has_door = 0.0, 0
        if door_bbox is not None:
            xmin, ymin, xmax, ymax = door_bbox
            door_pixel_height = abs(ymax - ymin)
            if door_pixel_height > 10:
                calibrated_height = (person_pixel_height / door_pixel_height) * 200.0
                has_door = 1
                
        left_shoulder = np.array([landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y])
        right_shoulder = np.array([landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y])
        shoulder_mid = (left_shoulder + right_shoulder) / 2
        left_hip = np.array([landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y])
        right_hip = np.array([landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y])
        hip_mid = (left_hip + right_hip) / 2
        torso_scale = np.linalg.norm(shoulder_mid - hip_mid) + 1e-6

        body_features = [np.linalg.norm(np.array([lm.x, lm.y]) - hip_mid) / torso_scale for lm in landmarks]
        body_features.append(np.linalg.norm(left_shoulder - right_shoulder) / torso_scale)
        left_ankle = np.array([landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y])
        right_ankle = np.array([landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y])
        avg_leg_length = (np.linalg.norm(left_hip - left_ankle) + np.linalg.norm(right_hip - right_ankle)) / 2
        body_features.append(avg_leg_length / torso_scale)
        
        final_features = body_features + [calibrated_height, has_door]
        return final_features, result.pose_landmarks

    except Exception as e:
        print(f"Error during feature extraction: {e}")
        return None, None

# --- 3. API Endpoint ---

@app.post("/predict-height/")
async def predict_height_json(file: UploadFile = File(...)):
    if not all([door_detector_model, scaler, interpreter]):
        return JSONResponse(status_code=503, content={"error": "Models are not available."})

    try:
        contents = await file.read()
        np_arr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            return JSONResponse(status_code=400, content={"error": "Invalid image file"})

        # Step 1: Detect the door
        door_bbox = get_door_bbox_from_model(image, door_detector_model)

        # Step 2: Extract features
        features, landmarks = extract_features(image, door_bbox)
        if features is None or landmarks is None:
            return JSONResponse(status_code=422, content={"error": "Landmark detection failed or features could not be extracted."})

        # Step 3: Predict height
        input_data = scaler.transform([features])
        input_data = np.array(input_data, dtype=np.float32)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        predicted_height_np = interpreter.get_tensor(output_details[0]['index'])[0][0]
        predicted_height = float(predicted_height_np)

        # Step 4: Annotate the image
        annotated_image = image.copy()
        # Draw door bounding box if detected
        if door_bbox is not None:
            xmin, ymin, xmax, ymax = map(int, door_bbox)
            cv2.rectangle(annotated_image, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            cv2.putText(annotated_image, "Door", (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        # Draw pose landmarks
        mp_drawing.draw_landmarks(
            image=annotated_image,
            landmark_list=landmarks,
            connections=mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing.DrawingSpec(color=(255,0,0), thickness=2, circle_radius=2),
            connection_drawing_spec=mp_drawing.DrawingSpec(color=(0,0,255), thickness=2)
        )
        # Draw prediction text
        cv2.putText(annotated_image, f"Predicted Height: {predicted_height:.2f} cm", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        # Step 5: Encode image to Base64 to store in database
        success, encoded_image = cv2.imencode('.png', annotated_image)
        if not success:
            return JSONResponse(status_code=500, content={"error": "Failed to encode image"})
        base64_img = base64.b64encode(encoded_image.tobytes()).decode('utf-8')

        # Step 6: Return the final JSON response
        return {
            "predicted_height_cm": round(predicted_height, 2),
            "annotated_image_base64": base64_img
        }

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"Error processing request: {e}\n{tb}")
        return JSONResponse(status_code=500, content={"error": "Internal server error", "details": str(e)})