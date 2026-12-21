
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
from pathlib import Path
from io import BytesIO
import hashlib

# ================================================
# 1. PAGE CONFIGURATION
# ================================================

st.set_page_config(
    page_title="CropCare AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

# ================================================
# 2. CUSTOM CSS
# ================================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f8f5;
}

[data-testid="stSidebar"] {
    background-color: #e8f1e8;
    min-width: 250px;
}

.main-title {
    color: #176b3a;
    font-size: 34px;
    font-weight: 700;
}

.subtitle {
    color: #647568;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e1e9e1;
}

.stButton button {
    background-color: #176b3a;
    color: white;
    border-radius: 8px;
}

[data-testid="stFileUploader"] {
    background-color: white;
    border-radius: 12px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)


# ================================================
# 3. LOAD CLASS NAMES
# ================================================

with open(BASE_DIR / "class_names.txt", "r") as file:
    classes = [line.strip() for line in file]


# ================================================
# 4. LOAD TRAINED MODEL WHEN REQUIRED
# ================================================

@st.cache_resource
def load_model():

    device = torch.device("cpu")

    with open(BASE_DIR / "model_settings.txt", "r") as file:
        settings = file.readlines()

    temperature = float(settings[0].split(":")[1].strip())
    threshold = float(settings[1].split(":")[1].strip())

    model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features,
        len(classes)
    )

    state_dict = torch.load(
        BASE_DIR / "efficientnet_b0_plantdoc.pth",
        map_location=device
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model, temperature, threshold, device


# ================================================
# 5. IMAGE PREPROCESSING
# ================================================

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ================================================
# 6. PREDICTION FUNCTION
# ================================================

def predict_image(image):

    model, temperature, threshold, device = load_model()

    image_array = np.array(image)

    gray = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2GRAY
    )

    blur_score = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    if blur_score < 50:
        return None, 0, "Image is blurry"

    image_tensor = image_transform(
        image
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs / temperature,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

    confidence = confidence.item()

    predicted_class = classes[prediction.item()]

    if confidence < threshold:
        return None, confidence, "Low confidence"

    return predicted_class, confidence, "Accepted"


# ================================================
# 7. SESSION STATE
# ================================================

if "recent_scans" not in st.session_state:
    st.session_state.recent_scans = []

if "processed_uploads" not in st.session_state:
    st.session_state.processed_uploads = set()


# ================================================
# 8. SIDEBAR NAVIGATION
# ================================================

st.sidebar.markdown("# 🌿 CropCare AI")

st.sidebar.caption("Field Crop Disease Advisor")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Disease Detection",
        "About",
        "Crop Guide",
        "Disease Information",
        "Recent Scans"
    ],
    key="navigation"
)

st.sidebar.markdown("---")

st.sidebar.caption("Powered by EfficientNet-B0")


# ================================================
# 9. DASHBOARD
# ================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">CropCare AI Dashboard 🌱</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Field Crop Disease Advisor</div>',
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    col1.metric("Model Architecture", "EfficientNet-B0")
    col2.metric("Disease Classes", len(classes))
    col3.metric("Test Accuracy", "55.51%")

    st.write("")

    st.subheader("Project Overview")

    st.write(
        "CropCare AI analyzes crop leaf photographs using "
        "deep learning and can return Not Sure when an image "
        "is blurry or prediction confidence is too low."
    )

    st.info(
        "Choose Disease Detection from the sidebar to upload "
        "a crop leaf image."
    )

    st.subheader("Actual Model Evaluation")

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Accuracy", "55.51%")
    col2.metric("Macro F1 Score", "0.5362")
    col3.metric("Test Coverage", "75.00%")

    col1, col2 = st.columns(2)

    col1.metric("Accepted Images", "177")
    col2.metric("Accepted Image Accuracy", "66.67%")

    st.warning(
        "The proposed 80% accuracy target was not achieved. "
        "These values are from the model's PlantDoc test evaluation."
    )


# ================================================
# 10. DISEASE DETECTION
# ================================================

elif page == "Disease Detection":

    st.markdown(
        '<div class="main-title">Crop Disease Detection 🌱</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Upload a crop leaf photograph for analysis.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    uploaded_file = st.file_uploader(
        "Upload Crop Leaf Image",
        type=["jpg", "jpeg", "png"],
        key="leaf_upload"
    )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        image_id = hashlib.md5(image_bytes).hexdigest()

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Uploaded Image")

            st.image(
                image,
                use_container_width=True
            )

        with col2:

            st.subheader("Prediction Result")

            try:

                prediction, confidence, status = predict_image(image)

                if status == "Accepted":

                    st.success("Disease Prediction")

                    st.markdown(f"### {prediction}")

                    st.metric(
                        "Confidence",
                        f"{confidence * 100:.2f}%"
                    )

                elif status == "Image is blurry":

                    st.warning("Not Sure")

                    st.write(
                        "The image appears blurry. "
                        "Please upload a clearer crop leaf photograph."
                    )

                else:

                    st.warning("Not Sure")

                    st.write(
                        "The model confidence is below "
                        "the rejection threshold."
                    )

                if image_id not in st.session_state.processed_uploads:

                    st.session_state.recent_scans.insert(
                        0,
                        {
                            "image": image.copy(),
                            "prediction": prediction if prediction else "Not Sure",
                            "confidence": confidence,
                            "status": status,
                            "filename": uploaded_file.name
                        }
                    )

                    st.session_state.processed_uploads.add(image_id)

                    st.session_state.recent_scans = (
                        st.session_state.recent_scans[:10]
                    )

            except Exception as error:

                st.error(f"Prediction error: {error}")

    else:

        st.info(
            "Upload a crop leaf image to begin disease detection."
        )

    st.caption(
        "Educational project only. Predictions are not a substitute "
        "for professional agronomic advice."
    )


# ================================================
# 11. ABOUT
# ================================================

elif page == "About":

    st.title("About CropCare AI")

    st.write(
        "Field Crop Disease Advisor that can say Not Sure "
        "is a deep learning image classification project."
    )

    st.subheader("Project Details")

    st.write("**Dataset:** PlantDoc")
    st.write("**Architecture:** EfficientNet-B0")
    st.write("**Learning Method:** Transfer Learning")
    st.write("**Number of Classes:** 27")
    st.write("**Image Size:** 224 × 224")
    st.write("**Calibration:** Temperature Scaling")
    st.write("**Uncertainty Handling:** Confidence-based rejection")
    st.write("**Framework:** PyTorch")
    st.write("**Interface:** Streamlit")

    st.subheader("Project Pipeline")

    st.write("1. Dataset cleaning and preprocessing")
    st.write("2. EfficientNet-B0 transfer learning")
    st.write("3. Temperature scaling calibration")
    st.write("4. Confidence-based rejection")
    st.write("5. Image prediction interface")

    st.subheader("Limitations")

    st.warning(
        "The model has not achieved the proposed 80% accuracy target. "
        "PlantDoc contains variable field images and noisy labels. "
        "This project is an educational demonstration."
    )


# ================================================
# 12. CROP GUIDE
# ================================================

elif page == "Crop Guide":

    st.title("Crop Image Guide 🌱")

    st.write(
        "Follow these instructions when capturing a crop leaf "
        "photograph for disease detection."
    )

    st.subheader("How to Capture a Good Image")

    st.write("1. Keep the camera focused on the leaf.")
    st.write("2. Use sufficient natural lighting.")
    st.write("3. Keep the leaf clearly visible.")
    st.write("4. Avoid blurry photographs.")
    st.write("5. Avoid covering the affected leaf area.")
    st.write("6. Capture the leaf from a suitable distance.")

    st.subheader("Image Quality")

    col1, col2 = st.columns(2)

    with col1:

        st.success("Recommended")
        st.write("- Clear leaf photograph")
        st.write("- Good lighting")
        st.write("- Leaf in focus")

    with col2:

        st.error("Avoid")
        st.write("- Blurry images")
        st.write("- Very dark photographs")
        st.write("- Poorly focused images")

    st.info(
        "The application automatically rejects images "
        "when its blur check detects insufficient sharpness."
    )


# ================================================
# 13. DISEASE INFORMATION
# ================================================

elif page == "Disease Information":

    st.title("Disease Information")

    st.write(
        "Explore the disease and plant labels included "
        "in the trained PlantDoc classification model."
    )

    selected_class = st.selectbox(
        "Select a disease or plant class",
        classes
    )

    st.subheader(selected_class)

    st.write(
        "This label is included in the PlantDoc training dataset "
        "and is one of the model's 27 prediction classes."
    )

    st.info(
        "The current project files contain class labels but do not "
        "contain verified symptom descriptions or treatment guidance. "
        "A model prediction should not be treated as a confirmed diagnosis."
    )


# ================================================
# 14. RECENT SCANS
# ================================================

elif page == "Recent Scans":

    st.title("Recent Scans")

    st.write(
        "Images analyzed during the current application session."
    )

    if len(st.session_state.recent_scans) == 0:

        st.info(
            "No scans available yet. Upload a crop leaf image "
            "from Disease Detection."
        )

    else:

        st.write(
            f"Total scans in this session: "
            f"{len(st.session_state.recent_scans)}"
        )

        for index, scan in enumerate(st.session_state.recent_scans):

            with st.container(border=True):

                col1, col2 = st.columns([1, 2])

                with col1:

                    st.image(
                        scan["image"],
                        use_container_width=True
                    )

                with col2:

                    st.subheader(scan["prediction"])

                    st.write(f"File: {scan['filename']}")

                    if scan["status"] == "Accepted":

                        st.write(
                            f"Confidence: "
                            f"{scan['confidence'] * 100:.2f}%"
                        )

                    else:

                        st.warning(scan["status"])

        if st.button("Clear Recent Scans"):

            st.session_state.recent_scans = []
            st.session_state.processed_uploads = set()

            st.rerun()
