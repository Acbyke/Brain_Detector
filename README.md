# 🧠 Brain Pathology AI: Diagnostic Assistant

An end-to-end medical computer vision application designed to assist in identifying brain pathologies from MRI scans. This tool utilizes a fine-tuned **EfficientNet-B0** model to classify scans into six distinct clinical categories with high confidence.

---

## 🚀 Key Features
* **6-Class Classification:** Detects Healthy Brain, Hemorrhagic Stroke, Ischemic Stroke, Glioma, Meningioma, and Pituitary tumors.
* **Dual Input Modes:** Analyze MRI scans via local file upload (JPG/PNG) or direct image URL.
* **Clinical Preprocessing:** Integrated **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to enhance MRI contrast for better feature extraction.
* **Automated Reporting:** Generates a professional, downloadable PDF clinical summary of the AI's findings.
* **Streamlit UI:** A clean, user-friendly interface designed for rapid clinical decision support.

---

## 🔬 Technical Overview
The core of this application is an **EfficientNet-B0** architecture, chosen for its balance between performance and computational efficiency in medical imaging.

### Project Structure
```text
brain-pathology-ai/
├── app.py              # Main Streamlit application logic
├── best_brain_model.pth # Trained model weights (state_dict)
├── requirements.txt    # Python dependencies with versioning
├── packages.txt        # System-level dependencies (for OpenCV)
├── .gitignore          # Files to exclude from Git (venv, pycache, etc.)
└── README.md           # Project documentation
others include > the saved onnx model, and the brain_detector ipynb - that contains the data, training codes, and evaluation metrics.
There's also a testing notebook.

**Cloning the Repo**
git clone [https://github.com/YOUR_USERNAME/brain-pathology-ai.git](https://github.com/YOUR_USERNAME/brain-pathology-ai.git)
cd brain-pathology-ai

### **video explainer**
https://youtu.be/sxP5CTpfE7s