import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import requests
from io import BytesIO
from fpdf import FPDF

# 1. Page Config
st.set_page_config(page_title="Brain Pathology AI", layout="wide")
st.title("🧠 Brain MRI Diagnostic Assistant")

# 2. Setup Class Names and Model
class_names = [
    'Healthy_brain_Frm_Sa', 'Stroke_hemorrhage', 'Stroke_ischemic', 
    'Tumor_glioma_Frm_Sa', 'Tumor_meningioma_frm_Sa', 'Tumor_pituitary_frm_Sa'
]

class ApplyCLAHE:
    def __call__(self, img):
        img_np = np.array(img)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl1 = clahe.apply(gray)
        return cv2.cvtColor(cl1, cv2.COLOR_GRAY2RGB)

@st.cache_resource
def load_model():
    model = models.efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 6))
    model.load_state_dict(torch.load('best_brain_model.pth', map_location='cpu'))
    model.eval()
    return model

model = load_model()

# 3. Input Selection
st.sidebar.header("Input Method")
option = st.sidebar.radio("Select how to provide MRI:", ("Upload Image", "Paste Image URL"))

image = None

if option == "Upload Image":
    uploaded_file = st.sidebar.file_uploader("Choose file...", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file).convert('RGB')
else:
    url = st.sidebar.text_input("Enter Image URL:")
    if url:
        try:
            response = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=10)
            image = Image.open(BytesIO(response.content)).convert('RGB')
        except Exception as e:
            st.error(f"Could not load image: {e}")

# 4. Processing and Prediction
if image:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.image(image, caption='MRI Scan for Analysis', use_container_width=True)

    # Preprocess
    transform = transforms.Compose([
        ApplyCLAHE(),
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img_t = transform(image).unsqueeze(0)

    with st.spinner('Analyzing...'):
        with torch.no_grad():
            output = model(img_t)
            probs = F.softmax(output, dim=1)[0]
            conf, pred_idx = torch.max(probs, 0)
            diagnosis = class_names[pred_idx]

    with col2:
        st.subheader("Results")
        st.metric("Top Prediction", diagnosis, f"{conf*100:.2f}% Confidence")
        st.progress(float(conf))

        with st.expander("Probability Breakdown"):
            for i, p in enumerate(probs):
                st.write(f"{class_names[i]}: {p*100:.2f}%")

        # 5. PDF Report Generation
        def create_pdf(diag, confidence):
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", 'B', 16)
            pdf.cell(200, 10, txt="Clinical AI Diagnosis Report", ln=True, align='C')
            pdf.set_font("Arial", size=12)
            pdf.ln(10)
            pdf.cell(200, 10, txt=f"Diagnosis: {diag}", ln=True)
            pdf.cell(200, 10, txt=f"Confidence: {confidence*100:.2f}%", ln=True)
            pdf.ln(10)
            pdf.multi_cell(0, 10, txt="Disclaimer: This is an AI-generated finding and must be verified by a certified radiologist.")
            return pdf.output(dest='S').encode('latin-1')

        pdf_data = create_pdf(diagnosis, conf)
        st.download_button(label="📥 Download Clinical Report", 
                           data=pdf_data, 
                           file_name="diagnosis_report.pdf", 
                           mime="application/pdf")
else:
    st.info("Please provide an MRI scan via the sidebar to begin.")