# Helmet Detection System Using YOLOv8

End-to-end Computer Vision object detection project built for AI Internship Task 1.

## Overview
This system detects Helmet and No Helmet cases in road safety images and draws bounding boxes with confidence scores. It can support basic safety monitoring by identifying riders without helmets.

## Tools
Python, Google Colab, Google Drive, YOLOv8, Ultralytics, OpenCV, Roboflow

## Dataset
- Total images: 191
- Classes: Helmet, No Helmet
- Annotation tool: Roboflow
- Split: 70% train (134), 20% validation (38), 10% test (19)
- Image size: 640x640
- Source: Roboflow Universe public dataset, manually reviewed and corrected

## Training
- Model: YOLOv8n pretrained
- Epochs: 30
- Image size: 640
- Batch size: 8
- Platform: Google Colab T4 GPU
- Best model: models/best.pt

## Results
- Precision: 0.661
- Recall: 0.652
- mAP@0.5: 0.638
- mAP@0.5:0.95: approximately 0.33
- Best class: Helmet
- Weakest class: No Helmet

## Inference
Tested on 19 unseen images. Prediction images are in outputs/predictions/test_predictions.

## Error Analysis
The model struggled with small objects, crowded scenes, occlusion, duplicate detections and poor lighting. Improvements include more No Helmet images, better annotations, more difficult examples and training a larger model.

## Project Structure
cv_project/dataset, notebooks, outputs, models/best.pt, report/final_report.pdf, README.md, requirements.txt
