import streamlit as st

import ui

st.set_page_config(page_title="ML for Structural Engineering", page_icon=":material/foundation:", layout="wide")
pages = [
    st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/strength.py", title="Concrete", icon=":material/science:"),
    st.Page("views/beam.py", title="Beam", icon=":material/straighten:"),
    st.Page("views/column.py", title="Column", icon=":material/view_column:"),
    st.Page("views/damage.py", title="Damage photo", icon=":material/photo_camera:"),
]
page = st.navigation(pages, position="top")
ui.style()
page.run()
ui.html("<div class='foot'>UREP 32-0220-250160, Qatar University. For teaching only. "
        "Do not use the results for design or for a safety decision.</div>")
