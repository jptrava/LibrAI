# HandTracker: Real-Time LIBRAS Translation with Edge AI 🖖

[![Python Version](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-orange.svg)](https://www.tensorflow.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.9-green.svg)](https://google.github.io/mediapipe/)

**HandTracker** is a high-performance sign language (LIBRAS) translator leveraging Deep Learning and Computer Vision. Developed with an **Edge AI** philosophy, the system is optimized for real-time execution on standard CPUs, bridging the gap between advanced AI research and practical accessibility tools.

---

## 🚀 Key Technical Features

- **Surgical Skeleton Masking:** A custom ETL pipeline that utilizes MediaPipe Hand Landmarks to isolate hand anatomy.
- **Deep Learning Backbone:** Powered by a fine-tuned **MobileNetV2** architecture, trained on a dataset of **46,000+ images**.
- **Modern Analytics Dashboard:** Built with `CustomTkinter`, featuring real-time metrics and logs.
- **Advanced Training Pipeline:** Uses `ReduceLROnPlateau` and `EarlyStopping`.

---

## 🧠 System Architecture & ETL

1. Ingestion  
2. Transformation (ETL)  
3. Modeling  
4. Inference  

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.11.x  
- Webcam  

### Setup

```bash
git clone https://github.com/jptrava/handtracker.git
cd handtracker
python -m venv venv311
```

Activate:

Windows:
```
.\venv311\Scripts\activate
```

Linux/Mac:
```
source venv311/bin/activate
```

Install dependencies:
```
pip install -r requirements.txt
```

Run:
```
python app_gui.py
```

---

## 📂 Project Structure

- app_gui.py  
- train_model.py  
- pipeline_dataset.py  
- handtracker_mobilenetv2.h5  
- class_labels.json  

---

## 👨‍💻 Author

João Pedro de Andrade Santos
