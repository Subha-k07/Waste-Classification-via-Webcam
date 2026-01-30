# Waste Classification using Deep Learning (CNN)

This project implements a **Deep Learning–based waste classification system** using **MobileNetV2** and **Transfer Learning** to automatically classify waste images into different categories.

The goal is to improve **waste segregation efficiency** and enable **real-time classification** for smart waste management systems.

---

##  Features
- Image-based waste classification using **CNN**
- **MobileNetV2 (ImageNet pretrained)** for efficient feature extraction
- Strong **data augmentation** to improve generalization
- Handles **class imbalance** using class weights
- **Fine-tuning strategy** for improved accuracy
- Deployed using **Flask web application**
- CPU-safe training pipeline

---

##  Model Architecture
- Base Model: **MobileNetV2**
- Transfer Learning with frozen base layers
- Fine-tuning top 30% layers
- Global Average Pooling + Dropout
- Softmax output layer

---

##  Dataset
- Image dataset categorized into waste classes
- Cleaned to remove:
  - Non-image files
  - Corrupted images
- Data split:
  - 80% Training
  - 20% Validation

> Dataset not included in this repository.

---

##  Training Pipeline
1. Dataset cleaning & validation
2. Data augmentation
3. Transfer learning (MobileNetV2)
4. Class-weighted training
5. Fine-tuning with low learning rate
6. Early stopping & model checkpointing
7. Evaluation using confusion matrix & classification report

---

##  Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

---

##  Web Application
- Built using **Flask**
- Users can upload an image
- Model predicts waste category in real time

---

##  Tech Stack
- Python
- TensorFlow / Keras
- MobileNetV2
- Flask
- NumPy, Matplotlib, Scikit-learn

---


