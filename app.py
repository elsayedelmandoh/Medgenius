"""Medgenius - the parts of the project that run without the trained models, plus an honest MRI page.

The original project (16th UGRF Competition, Nile University, Aug 2023) had two models:
  * a small CNN that classifies a brain MRI slice as positive/negative (28x28 grayscale)
  * a Detectron2 RetinaNet that draws a box around the tumour when the slice is positive
Neither set of weights (model_classification_mri.h5, model_detection_mri.pth) is part of the
repository, and the dataset the notebook trains on is not there either, so this Space does not
pretend to predict anything. What it does run for real is the rule-based lab-test analyser from
analyzes.py, which needs no model at all.
"""

import os

import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Medgenius - medical test analyzer", page_icon="🩺", layout="wide")

# ---------------------------------------------------------------------------
# Rule-based analyzer, taken from analyzes.py (ranges as the team wrote them)
# ---------------------------------------------------------------------------
TESTS = {
    'Complete Blood Count': {
        'Haemaglobin (Male)': (13, 17), 'Haemaglobin (Female)': (12, 16),
        'Red Blood Cell Count (RBC) (Male)': (4.5, 6.5), 'Red Blood Cell Count (RBC) (Female)': (3.8, 5.8),
        'Hematocrit (Male)': (40, 54), 'Hematocrit (Female)': (36, 48),
        'Mean Corpuscular Volume (MCV)': (80, 96),
        'Mean Corpuscular Hemoglobin (MCH)': (26, 32),
        'Mean Corpuscular Hemoglobin Concentration (MCHC)': (31, 37),
        'Red Cell Distribution Width (RDW-CV)': (11.5, 14.5),
        'Platelet Count': (150, 450),
        'Mean Platelet Volume (MPV)': (7.4, 12),
        'White Blood Cell Count (WBC)': (4, 11),
    },
    'Liver Functions Test': {
        'S.GPT (ALT)': (0, 40),
        'S.GOT (AST)': (0, 35),
        'Total bilirubin': (0, 1.0),
        'Direct bilirubin': (0, 0.25),
    },
    'HAEMATOLOGY': {
        'ESR (1st h.)': (0, 7),
        'ESR (2nd h.)': (0, 14),
    },
    'IMMUNOLOGY': {
        'CRP': (0, 6),
        'Thyroid Anti-Microsmal Ab': (0, 100),
    },
    'Thyroid hormones (Young)': {
        'Free T4': (0.8, 2),
        'Free T3': (2.5, 5.9),
        'TSH': (0.27, 5.2),
    },
    'Kidney Functions': {
        'Serum Uric Acid': (2.5, 5.7),
    },
    'Blood Diseases': {
        'Ferritin': (15, 120),
    },
    'CHEMISTRY': {
        'HOMA2 - IR': (0, 1.8),
    },
    'Thyroid hormones (Children)': {
        'Free T4': (0.93, 1.7),
        'Free T3': (2, 4.4),
        'TSH': (0.7, 6.4),
    },
}


def check_test_result(category, test_name, value):
    """Same rule as analyzes.py: inside the range is negative, outside is positive."""
    low, high = TESTS[category][test_name]
    in_range = high >= value >= low
    result = "negative" if in_range else "positive"
    message = "Great, your test is in range." if in_range else "Outside the reference range, please consult a doctor."
    return {"result": result, "range": (low, high), "message": message}


def asset(name):
    """Find a project image in the Space layout or in the repo's AI/mri folder."""
    for path in (os.path.join("assets", name), os.path.join("AI", "mri", name)):
        if os.path.exists(path):
            return path
    return None


def preprocess_for_model(image):
    """The exact preprocessing classification_detection_mri.py does before the CNN sees an image."""
    grayscale = image.convert("L").resize((28, 28))
    array = np.asarray(grayscale, dtype=np.float32) / 255.0
    return grayscale, array


st.title("Medgenius 🩺")
st.caption(
    "Brain MRI tumour detection and a lab-test analyzer. Built for the 16th UGRF Competition "
    "at Nile University, August 2023."
)

tab_tests, tab_mri, tab_results = st.tabs(["Lab test analyzer", "MRI page", "Results and what is missing"])

# ---------------------------------------------------------------------------
# Main page: the analyzer from analyzes.py. Runs with no model.
# ---------------------------------------------------------------------------
with tab_tests:
    st.subheader("Analyze a lab value")
    st.write(
        "`analyzes.py` compares a measured value against the reference range the team wrote for that test "
        "and reports whether it falls inside it. Everything below is that same table and that same rule."
    )
    col1, col2 = st.columns(2)
    with col1:
        category = st.selectbox("Test category", list(TESTS.keys()))
        test_name = st.selectbox("Test", list(TESTS[category].keys()))
    with col2:
        low, high = TESTS[category][test_name]
        st.metric("Reference range", f"{low} – {high}")
        value = st.number_input("Measured value", value=0.0, step=0.1, format="%.2f")
    if st.button("Analyze", type="primary"):
        outcome = check_test_result(category, test_name, value)
        st.markdown(f"**{test_name}** = {value}  (reference {low} – {high})")
        if outcome["result"] == "negative":
            st.success(f"Result: {outcome['result']}. {outcome['message']}")
        else:
            st.error(f"Result: {outcome['result']}. {outcome['message']}")
    st.caption("A demo of the rule, not medical advice.")

# ---------------------------------------------------------------------------
# MRI page: real preprocessing, no prediction.
# ---------------------------------------------------------------------------
with tab_mri:
    st.subheader("Brain MRI tumour detection")
    st.warning(
        "**The trained models are not in this repository.** `classification_detection_mri.py` loads "
        "`model_classification_mri.h5` and `model_detection_mri.pth`; neither file was published, and the "
        "dataset the notebook trains on is not published either. So this page shows the preprocessing the "
        "model would receive and does not make a prediction."
    )
    st.write(
        "`classification_detection_mri.py` converts an uploaded slice to grayscale, resizes it to 28×28 and "
        "divides by 255 before handing it to the CNN. Upload an image to run that step for real."
    )
    uploaded = st.file_uploader("MRI slice", type=["png", "jpg", "jpeg"], key="mri")
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        grayscale, array = preprocess_for_model(image)
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Original**")
            st.image(image, use_container_width=True)
        with col2:
            st.markdown("**Grayscale, 28×28**")
            st.image(grayscale.resize((224, 224), Image.NEAREST), use_container_width=True)
        with col3:
            st.markdown("**Tensor the CNN expects**")
            st.write(f"shape `{array.reshape(1, 28, 28, 1).shape}`")
            st.write(f"range `{array.min():.2f} – {array.max():.2f}`")
            st.write(f"mean `{array.mean():.3f}`")
            st.write(f"non-zero pixels `{int((array > 0).sum())} / 784`")
        st.info(
            "No prediction is shown on purpose: without the weights, any label here would be invented "
            "rather than the project's model output."
        )
    else:
        st.write(
            "Try one of the project's own slices from `AI/mri/`: `test3_positive.jpg`, `test4_positive.JPG`, "
            "`test1_nagative.jpg`, `test2_negative.jpg`."
        )

with tab_results:
    st.subheader("What the project reported")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Confusion matrix of the MRI classifier** (`AI/mri/confussion_matrix.png`)")
        path = asset("confussion_matrix.png")
        if path:
            st.image(path, use_container_width=True)
        else:
            st.write("Image not found next to this file.")
    with col2:
        st.markdown("**Sample slices used for testing** (`AI/mri/testing.png`)")
        path = asset("testing.png")
        if path:
            st.image(path, use_container_width=True)
        else:
            st.write("Image not found next to this file.")
    st.write(
        "The notebook (`classification_mri.ipynb`) trains a small CNN (Conv2D 32 → MaxPool → Dense 128 → "
        "Dense 2) for 60 epochs and reports **87% test accuracy**, on a held-out set of 7 images. The "
        "detection stage used a Detectron2 RetinaNet starting from COCO weights."
    )
    st.subheader("What is missing for the MRI part")
    st.markdown(
        "- `model_classification_mri.h5` - the trained classifier. The notebook saves it, but the file is not in the repo.\n"
        "- `model_detection_mri.pth` - the trained RetinaNet. Also not in the repo.\n"
        "- The MRI dataset the notebook reads from (`train_dir` / `test_dir`) was local to the authors' machine.\n"
        "- `app.py` - the README says `streamlit run app.py`, but the app code lives in "
        "`classification_detection_mri.py` and `AI/mri/mri.py`; this Space runs its own `app.py` built from them.\n\n"
        "Add those two weight files and the project's own prediction path works again."
    )
    st.caption(
        "Project: github.com/elsayedelmandoh/Medgenius - MRI classification and detection, UI/UX research "
        "and the surrounding app concept."
    )
