# Deep Learning-Based Cardiac Motion Classification from Echocardiogram Videos

## Overview

This project uses **deep learning** to classify cardiac motion from echocardiogram videos into **Normal** or **Abnormal** categories. By leveraging **Convolutional Neural Networks (CNNs)**, the system can automatically learn motion patterns, shapes, and structures of the heart from ultrasound frames without manual feature extraction. This approach can be valuable in early diagnosis of heart conditions and can be integrated into hospital systems or telemedicine platforms.

---

## Why CNN?

➢ CNNs are a type of deep neural network specifically designed for processing image and video data.
➢ They automatically learn important features like shapes, textures, and motion patterns from the heart without manual feature engineering.
➢ CNNs are widely used in medical imaging tasks such as detecting abnormalities in MRI, CT scans, and echocardiograms.

---

## Software Tools:

➢ **OpenCV** – For extracting frames from echocardiogram videos and resizing them for CNN input.
➢ **Python 3.x** – Programming language for building and running the project.
➢ **TensorFlow / Keras** – Deep learning frameworks used to design, train, and test CNN models.
➢ **Matplotlib** – For plotting training accuracy, loss curves, and visualizing frames.
➢ **NumPy & Pandas** – For handling and processing data efficiently.

---

## Algorithm Used:

**Convolutional Neural Networks (CNNs)**
➢ CNNs are specialized for visual data such as images and videos.
➢ They consist of multiple layers that automatically learn patterns like edges, textures, and object shapes—in this case, heart motion patterns.
➢ In this project:

* **Convolution layers** extract motion and shape details from each frame.
* **Pooling layers** reduce data size while keeping important features.
* **Dense layers** make the final classification (Normal vs Abnormal).
  ➢ CNN avoids manual feature engineering and works directly on raw frames.

---

## Loss Function: Binary Crossentropy

➢ Used for binary classification problems (Normal vs Abnormal heart motion).
➢ Measures how far predicted probabilities are from the true labels.
➢ Higher loss = more wrong predictions; lower loss = more accurate predictions.

**Example:**

* Model predicts “Normal” with 90% confidence, but actual label is “Abnormal” → Large penalty.
* Model predicts correctly with 99% confidence → Small penalty.

➢ During training, the model updates its weights to reduce this loss, improving accuracy over time.

---

## Methodology:

**Step 1: Dataset Preparation**
➢ Use echocardiogram datasets (e.g., EchoNet-Dynamic from Kaggle or Stanford).
➢ Label videos as **Normal** or **Abnormal** based on diagnosis.

**Step 2: Preprocessing**
➢ Extract frames from each video using OpenCV.
➢ Resize frames to **128×128 pixels** for uniform CNN input.
➢ Normalize pixel values to range \[0,1] for faster training.

**Step 3: Model Training**
➢ Feed processed frames into a CNN.
➢ Train using 80% of frames for training, 20% for validation.
➢ Use binary crossentropy loss and Adam optimizer.

**Step 4: Model Evaluation**
➢ Test on unseen videos to measure accuracy.
➢ Check percentage of correctly classified frames.

**Step 5: Inference & Prediction**
➢ Input: A new echocardiogram video.
➢ Extract and preprocess frames.
➢ Predict each frame, then calculate overall classification (Normal or Abnormal).

---

## Output Prediction → Two Classes:

**0 → Normal Heart Motion**
**1 → Abnormal Heart Motion**

---

## Future Scope of the Project:

➢ Extend model to predict **Ejection Fraction** for more detailed heart health assessment.
➢ Integrate with hospital imaging systems for real-time abnormality alerts.
➢ Deploy as a telemedicine tool for rural and remote diagnostics.
➢ Could be extended to other cardiac imaging modalities like MRI and CT.
➢ Future models can use **3D CNNs** to directly process full video clips instead of single frames.
➢ Integration with wearable ultrasound devices for home-based heart health monitoring.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/eureka-knight/heart-motion-classification.git
cd heart-motion-classification

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### 1. Prepare Dataset

* Place your echocardiogram videos in the `videos/` folder.
* Create two subfolders inside `frames/` named `normal/` and `abnormal/` for training images.

### 2. Extract Frames

```python
from heart_classifier import extract_frames
extract_frames('videos/sample_video.avi', 'frames/normal')
```

### 3. Train the Model

```python
from heart_classifier import train_model
train_model()
```

### 4. Test the Model

```bash
python predict_video.py
```

---

## Requirements

* Python 3.8+
* OpenCV
* TensorFlow / Keras
* NumPy
* Matplotlib
