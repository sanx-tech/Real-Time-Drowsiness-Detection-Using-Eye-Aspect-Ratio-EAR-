import dlib
import cv2
import numpy as np
from scipy.spatial import distance as dist
from playsound import playsound  


predictor_path = "shape_predictor_68_face_landmarks.dat"  
face_detector = dlib.get_frontal_face_detector()
landmark_predictor = dlib.shape_predictor(predictor_path)


EAR_THRESHOLD = 0.25  
CONSECUTIVE_FRAMES = 20  


counter = 0
drowsiness_alert = False

def eye_aspect_ratio(eye):

    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])

    
    C = dist.euclidean(eye[0], eye[3])

   
    ear = (A + B) / (2.0 * C)
    return ear


cap = cv2.VideoCapture(0)  

while True:
    
    ret, frame = cap.read()
    if not ret:
        break


    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    
    faces = face_detector(gray)

    for face in faces:
        
        landmarks = landmark_predictor(gray, face)

        # Extract the left and right eye coordinates
        left_eye = np.array([(landmarks.part(36).x, landmarks.part(36).y),
                             (landmarks.part(37).x, landmarks.part(37).y),
                             (landmarks.part(38).x, landmarks.part(38).y),
                             (landmarks.part(39).x, landmarks.part(39).y),
                             (landmarks.part(40).x, landmarks.part(40).y),
                             (landmarks.part(41).x, landmarks.part(41).y)], np.int32)

        right_eye = np.array([(landmarks.part(42).x, landmarks.part(42).y),
                              (landmarks.part(43).x, landmarks.part(43).y),
                              (landmarks.part(44).x, landmarks.part(44).y),
                              (landmarks.part(45).x, landmarks.part(45).y),
                              (landmarks.part(46).x, landmarks.part(46).y),
                              (landmarks.part(47).x, landmarks.part(47).y)], np.int32)

        
        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) / 2.0

       
        cv2.polylines(frame, [left_eye], isClosed=True, color=(0, 255, 0), thickness=1)
        cv2.polylines(frame, [right_eye], isClosed=True, color=(0, 255, 0), thickness=1)

        
        if ear < EAR_THRESHOLD:
            counter += 1

          
            if counter >= CONSECUTIVE_FRAMES:
                if not drowsiness_alert:  
                    playsound('alert_sound.mp3')  
                    drowsiness_alert = True

                cv2.putText(frame, "SLEEPING ALERT!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        else:
            counter = 0
            drowsiness_alert = False  

    
    cv2.imshow("Drowsiness Detection", frame)

    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
