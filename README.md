# 🚗 Vehicle Detection and In/Out Counting using YOLO

## 📌 Project Overview

This project uses YOLO (You Only Look Once) for real-time vehicle detection and counting.
It detects vehicles from video input and tracks their movement to count how many enter and exit a defined area.

---

## 🎯 Features

* 🚘 Real-time vehicle detection using YOLOv8
* 🔄 Object tracking for accurate counting
* 📊 In/Out vehicle counting system
* 🎥 Works with recorded videos or live camera
* 📦 Easy to run and modify

---

## 🛠️ Technologies Used

* Python
* OpenCV
* Ultralytics YOLOv8
* NumPy
* Supervision (for tracking & counting)

---

## 📁 Project Structure

vehicle-detection-yolo/
│── main.py
│── tracker.py
│── requirements.txt
│── traffic.mp4
│── README.md

---

## ⚙️ Installation

1. Clone the repository:

```
git clone https://github.com/your-username/vehicle-detection-yolo.git
```

2. Navigate to project folder:

```
cd vehicle-detection-yolo
```

3. Install dependencies:

```
pip install -r requirements.txt
```

---

## ▶️ Usage

Run the project:

```
python main.py
```

---

## 📊 Output

* Displays detected vehicles with bounding boxes
* Shows real-time IN and OUT counts on screen

---

## 🚀 Future Improvements

* Add DeepSORT tracking for better accuracy
* Deploy as web application
* Train custom dataset (Indian traffic conditions)
* Store data in database/dashboard

---

## 🤝 Contributing

Feel free to fork this repo and contribute!

---

## 📬 Contact

For any queries, reach out via GitHub.
