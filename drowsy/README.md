Real-Time Drowsiness Detection System

This project detects driver drowsiness using Eye Aspect Ratio (EAR) extracted from facial landmarks. When the user’s eyes remain closed for a certain number of frames, the system triggers an alarm to prevent accidents.

🔧 Features

Real-time webcam-based eye tracking

Detects drowsiness using EAR formula

Audio alert when eyes remain closed too long

Uses Dlib's 68-face-landmark predictor

Lightweight and accurate

🧰 Requirements

Install dependencies before running:

pip install opencv-python dlib numpy scipy playsound


Also download:

shape_predictor_68_face_landmarks.dat


Place it in your project folder.

▶️ How to Run

Connect a webcam

Place all files:

drowsiness.py

shape_predictor_68_face_landmarks.dat

alert_sound.mp3

Run the code:

python drowsiness.py


Press Q to quit the window.

📌 How It Works

Captures video from webcam

Detects face → extracts eye landmarks

Calculates EAR

If EAR < threshold for 20 consecutive frames →

Plays alarm

Displays "SLEEPING ALERT!"

📂 Project Structure
|-- drowsiness.py
|-- shape_predictor_68_face_landmarks.dat
|-- alert_sound.mp3
|-- README.md

👨‍💻 Technologies Used

Python

OpenCV

Dlib

NumPy

SciPy

📈 Applications

Driver safety systems

Monitoring students/workers

Smart surveillance

Medical assistance