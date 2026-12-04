import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import requests

st.set_page_config(page_title="Healthcare Frontend", layout="wide")

API_URL = "http://127.0.0.1:8000/module1/readmission"
API_KEY = "AIzaSyBeK-ukstiU3oK0EpbBzEifc_NdGl-i4hI"

st.title("🏥 Module 1 - Readmission Prediction")
st.write("Streamlit frontend connected to FastAPI backend.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
target_col = st.text_input("Enter target column name", value="readmitted")

if "report_df" not in st.session_state:
    st.session_state.report_df = None
if "selected_row" not in st.session_state:
    st.session_state.selected_row = 0

def gauge_chart(value):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": "Readmission Risk %"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "darkred"},
            "steps": [
                {"range": [0, 35], "color": "#2ecc71"},
                {"range": [35, 70], "color": "#f1c40f"},
                {"range": [70, 100], "color": "#e74c3c"}
            ]
        }
    ))
    fig.update_layout(height=320)
    return fig

if st.button("Run Prediction"):
    if uploaded_file is not None:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
        data = {"target_col": target_col}
        headers = {"X-API-Key": API_KEY}

        response = requests.post(API_URL, files=files, data=data, headers=headers)

        if response.status_code == 200:
            result = response.json()
            st.session_state.report_df = pd.DataFrame(result["data"])
            st.success("Prediction completed.")
        else:
            st.error(response.text)

if st.session_state.report_df is not None:
    report = st.session_state.report_df
    st.dataframe(report.head(10))

    selected_row = st.selectbox("Select patient row", report.index.tolist(), key="row_select")
    prob = float(report.loc[selected_row, "readmission_probability"]) * 100
    label = report.loc[selected_row, "risk_label"]

    c1, c2 = st.columns([2, 1])
    with c1:
        st.plotly_chart(gauge_chart(prob), use_container_width=True)
    with c2:
        st.metric("Risk %", f"{prob:.2f}%")
        st.metric("Risk Label", label)

    csv_data = report.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Final Report",
        data=csv_data,
        file_name="module1_readmission_report.csv",
        mime="text/csv"
    )