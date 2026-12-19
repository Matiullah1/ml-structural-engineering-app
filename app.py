import streamlit as st

st.set_page_config(page_title="ML for Structural Engineering", page_icon=":material/foundation:", layout="wide")
pages = [
    st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/strength.py", title="Strength and failure mode", icon=":material/calculate:"),
    st.Page("views/damage.py", title="Damage in a photo", icon=":material/photo_camera:"),
]
st.navigation(pages).run()
st.divider()
st.caption("UREP 32-0220-250160, Qatar University. For teaching only. Do not use the results for design or for a safety decision.")
