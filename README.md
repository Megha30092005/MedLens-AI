# MedLens AI

MedLens AI is a Streamlit-based medical image classification UI prototype. It is designed to demonstrate how an AI-powered medical imaging dashboard can analyze and display results for chest X-ray and skin lesion images.

This project includes simulated AI predictions, Grad-CAM-style visual explanations, validation panels, and an interactive medical image preview interface.

---

## Project Overview

MedLens AI provides a user-friendly interface for previewing medical image classification workflows. The system allows users to select sample medical studies, upload images, view prediction results, and understand model focus areas using Grad-CAM-style overlays.

This project is mainly a UI/UX preview and prototype. It uses synthetic sample images and simulated model outputs, so it is not intended for real clinical diagnosis.

---

## Features

- Medical image classification dashboard
- Chest X-ray preview mode
- Skin lesion preview mode
- Image upload option
- Study queue selector
- Transfer learning model controls
- AI prediction result cards
- Confidence score display
- Grad-CAM-style heatmap overlay
- Overlay intensity control
- Validation metrics panel
- Interpretability notes panel
- Clean and responsive Streamlit interface

---

## Technologies Used

- Python
- Streamlit
- NumPy
- Pillow

---

## Project Structure

```text
MedLens-AI/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── streamlit.out
├── deliverable/
└── __pycache__/
