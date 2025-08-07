import base64
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import tensorflow as tf
import joblib
import mediapipe as mp

app = FastAPI()

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

pose = mp_pose.Pose(static_image_mode=True, model_complexity=2, min_detection_confidence=0.5)

tflite_model_path = 'height_model_holistic.tflite'
scaler_path = 'scaler_holistic.save'

interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
interpreter.allocate_tensors()
scaler = joblib.load(scaler_path)
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()


def extract_holistic_features(image):
    try:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = pose.process(image_rgb)

        if not result.pose_landmarks:
            print("No pose landmarks detected")
            return None, None

        landmarks = result.pose_landmarks.landmark

        required_landmarks = [
            mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.RIGHT_SHOULDER,
            mp_pose.PoseLandmark.LEFT_HIP, mp_pose.PoseLandmark.RIGHT_HIP,
            mp_pose.PoseLandmark.LEFT_ANKLE, mp_pose.PoseLandmark.RIGHT_ANKLE
        ]

        min_visibility = 0.6
        if not all(landmarks[lm.value].visibility > min_visibility for lm in required_landmarks):
            print("Required landmarks visibility below threshold")
            return None, None

        left_shoulder = np.array([landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                                  landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y])
        right_shoulder = np.array([landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                                   landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y])
        shoulder_midpoint = (left_shoulder + right_shoulder) / 2

        left_hip = np.array([landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                             landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y])
        right_hip = np.array([landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                              landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y])
        hip_midpoint = (left_hip + right_hip) / 2

        torso_scale = np.linalg.norm(shoulder_midpoint - hip_midpoint) + 1e-6

        holistic_features = []
        for lm in landmarks:
            landmark_point = np.array([lm.x, lm.y])
            distance = np.linalg.norm(landmark_point - hip_midpoint)
            normalized_distance = distance / torso_scale
            holistic_features.append(normalized_distance)

        shoulder_width = np.linalg.norm(left_shoulder - right_shoulder)
        holistic_features.append(shoulder_width / torso_scale)

        left_ankle = np.array([landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                               landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y])
        right_ankle = np.array([landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                                landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y])
        avg_leg_length = (np.linalg.norm(left_hip - left_ankle) + np.linalg.norm(right_hip - right_ankle)) / 2
        holistic_features.append(avg_leg_length / torso_scale)

        return holistic_features, result.pose_landmarks

    except Exception as e:
        print(f"Error in extract_holistic_features: {e}")
        return None, None


@app.post("/predict-height/")
async def predict_height_json(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        np_arr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            return JSONResponse(status_code=400, content={"error": "Invalid image file"})

        result = extract_holistic_features(image)
        if result is None or result == (None, None):
            return JSONResponse(status_code=422, content={"error": "Landmark detection failed"})

        features, landmarks = result

        input_data = scaler.transform([features])
        input_data = np.array(input_data, dtype=np.float32)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        predicted_height_np = interpreter.get_tensor(output_details[0]['index'])[0][0]
        predicted_height = float(predicted_height_np)  # Convert numpy.float32 to native float

        annotated_image = image.copy()
        mp_drawing.draw_landmarks(
            image=annotated_image,
            landmark_list=landmarks,
            connections=mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
        )
        cv2.putText(annotated_image, f"Predicted Height: {predicted_height:.2f} cm", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        success, encoded_image = cv2.imencode('.png', annotated_image)
        if not success:
            return JSONResponse(status_code=500, content={"error": "Failed to encode image"})

        base64_img = base64.b64encode(encoded_image.tobytes()).decode('utf-8')

        return {
            "predicted_height_cm": round(predicted_height, 2),
            "annotated_image_base64": base64_img
        }

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"Error processing request: {e}\n{tb}")
        return JSONResponse(status_code=500, content={"error": "Internal server error", "details": str(e)})
