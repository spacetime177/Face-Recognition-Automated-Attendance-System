# Face-Recognition-Automated-Attendance-System

*A Flask + OpenCV + LBPH Based Real-Time Face Recognition Application*

## 🚀 **Overview**

This project is a **real-time face recognition and automated attendance system** built using **Flask**, **OpenCV**, **Haar Cascades**, and the **LBPH** (Local Binary Patterns Histogram) face recognition algorithm.

It provides:

* Live webcam-based face detection & recognition
* Automatic dataset creation
* Model training
* Real-time recognition with confidence scores
* Automated attendance logging
* Web UI for viewing attendance records

---

## 🧠 **Features**

### ✅ **1. Real-Time Face Recognition**

* Uses **OpenCV Haar Cascade** for face detection
* Uses **LBPH Face Recognizer** for identification
* Streams webcam feed to the Flask app using **MJPEG streaming**

### ✅ **2. Automated Dataset Creation**

* Capture multiple face images for each user
* Automatically store them in a structured dataset folder

### ✅ **3. Model Training**

* Train LBPH recognizer from captured images
* Generates and saves a trained `.yml` model

### ✅ **4. Attendance Automation**

* Every time a user is recognized:

  * Their **name**
  * **Timestamp**
  * **Confidence score**
* are logged automatically into a CSV file

### ✅ **5. Web Interface**

* Start recognition from browser
* View attendance logs
* Simple, clean UI built with Flask + HTML templates

---

## 🛠️ **Tech Stack**

* **Python**
* **Flask**
* **OpenCV**
* **Haar Cascade Classifiers**
* **LBPH Face Recognizer**
* **CSV for attendance storage**
* **HTML (Jinja2 Templates)**



## ▶️ **How to Run**

### **1. Install dependencies**

```
pip install opencv-python flask numpy
```

### **2. Run the Flask app**

```
python app.py
```

### **3. Open in browser**

```
http://127.0.0.1:5000/
```

---

## 📌 **Future Improvements**

* Add database support (SQLite/MySQL)
* Add user authentication
* Add multiple camera support
* Improve UI design

---


