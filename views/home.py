import streamlit as st

st.title("Machine Learning for Structural Engineering")
st.write("Two small applications from the UREP project *Machine Learning for Structural Engineering: "
         "A Hands-on Approach for Undergraduate Students*. They use the trained models of the final report.")
a, b = st.columns(2)
with a.container(border=True):
    st.subheader("Strength and failure mode")
    st.write("Enter the mix of a concrete, the size of a beam or the details of a column. "
             "The app predicts the strength or the failure mode. For beams and columns it also shows an engineering equation.")
    st.page_link("views/strength.py", label="Open this app", icon=":material/arrow_forward:")
with b.container(border=True):
    st.subheader("Damage in a photo")
    st.write("Upload a photo of damaged concrete. The app names the main damage, draws boxes around it "
             "and marks the damaged area.")
    st.page_link("views/damage.py", label="Open this app", icon=":material/arrow_forward:")
st.subheader("How good are the models?")
st.table({
    "Task": ["Compressive strength of concrete", "Shear strength of beams without stirrups", "Failure mode of columns",
             "Main damage in a photo", "Damage boxes", "Damaged area"],
    "Model": ["Gradient boosting", "Gaussian process", "Gradient boosting", "ResNet50", "YOLO11s", "DeepLabV3+"],
    "Result on the test set": ["R² = 0.93", "R² = 0.93", "Accuracy = 0.87", "Accuracy = 0.87", "mAP50 = 0.67", "Mean IoU = 0.61"],
})
