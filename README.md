# 🧠 Brain Pathology AI: Diagnostic Assistant

An end-to-end medical computer vision application designed to assist in identifying brain pathologies from MRI scans. This tool utilizes a fine-tuned **EfficientNet-B0** model to classify scans into six distinct clinical categories with high confidence.

---

## 🚀 Key Features
* **6-Class Classification:** Detects Healthy Brain, Hemorrhagic Stroke, Ischemic Stroke, Glioma, Meningioma, and Pituitary tumors.
* **Dual Input Modes:** Analyze MRI scans via local file upload (JPG/PNG) or direct image URL.
* **Clinical Preprocessing:** Integrated **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to enhance MRI contrast for better feature extraction.
* **Automated Reporting:** Generates a professional, downloadable PDF clinical summary of the AI's findings.
* **Streamlit UI:** A clean, user-friendly interface designed for rapid clinical decision support.

------
## ⚠️ Important Notice & Medical Disclaimer

### **Educational & Research Purpose Only**
This project was developed as an **educational prototype** to demonstrate the capabilities of Deep Learning in medical imaging. It is intended for research and demonstration purposes only.

### **Not a Diagnostic Tool**
* **No Medical Advice:** The information provided by this application does not constitute professional medical advice, diagnosis, or treatment.
* **No Doctor-Patient Relationship:** Use of this software does not establish a physician-patient relationship.
* **Clinical Verification Required:** AI findings are probabilistic and must never be used as the sole basis for clinical decisions. All results **must be verified** by a board-certified radiologist or qualified healthcare professional.

**The author is not responsible for any clinical decisions made based on the output of this software.**

## 📊 Model Performance

The model was evaluated on a held-out clinical validation dataset to ensure reliability across diverse MRI scan qualities and pathologies.

* **Clinical Validation Accuracy:** **89.2%**
* **Key Metrics:**
    * **Sensitivity (Recall)** 
    * **Precision** 
    * **F-1 score**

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
git clone [https://github.com/Acbyke/Brain_Detector.git](https://github.com/Acbyke/Brain_Detector.git)
cd brain-pathology-ai

### **video explainer**
https://youtu.be/sxP5CTpfE7s
