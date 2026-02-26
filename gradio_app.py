import gradio as gr
import joblib
import pandas as pd
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.platypus import Spacer
from reportlab.lib.styles import getSampleStyleSheet
import os

model = joblib.load("heart_disease_model.pkl")

# ---------------------------
# Prediction Logic
# ---------------------------

def analyze(age, cholesterol, blood_pressure, max_heart_rate):

    input_data = pd.DataFrame(
        [[age, cholesterol, blood_pressure, max_heart_rate]],
        columns=["age", "cholesterol", "blood_pressure", "max_heart_rate"]
    )

    probability = model.predict_proba(input_data)[0][1] * 100

    if probability < 30:
        risk = "LOW RISK"
        color = "#22c55e"
        advice = "Maintain healthy lifestyle and regular exercise."
    elif probability < 60:
        risk = "MODERATE RISK"
        color = "#f59e0b"
        advice = "Consider dietary adjustments and periodic checkups."
    else:
        risk = "HIGH RISK"
        color = "#ef4444"
        advice = "Consult a cardiologist immediately."

    return probability, risk, color, advice


# ---------------------------
# Animated UI Output
# ---------------------------

def predict(age, cholesterol, blood_pressure, max_heart_rate):

    probability, risk, color, advice = analyze(age, cholesterol, blood_pressure, max_heart_rate)

    return f"""
    <div style="
        padding:40px;
        border-radius:25px;
        background:linear-gradient(145deg,#111827,#1f2937);
        box-shadow:0 20px 60px rgba(0,0,0,0.6);
        color:white;
        text-align:center;
    ">

        <h2 style="
            font-size:40px;
            font-weight:900;
            color:{color};
        ">
            {risk}
        </h2>

        <div style="
            height:20px;
            width:100%;
            background:#0f172a;
            border-radius:50px;
            overflow:hidden;
            margin-top:25px;
        ">
            <div style="
                height:100%;
                width:{probability}%;
                background:linear-gradient(90deg,#22c55e,#f59e0b,#ef4444);
                transition:width 1s ease-in-out;
            ">
            </div>
        </div>

        <h1 style="
            font-size:50px;
            margin-top:25px;
            font-weight:900;
        ">
            {probability:.1f}%
        </h1>

        <p style="font-size:18px; margin-top:10px;">
            {advice}
        </p>

        <div style="margin-top:20px; font-size:13px; color:#94a3b8;">
            🟢 0–29% Low &nbsp;&nbsp; 🟡 30–59% Moderate &nbsp;&nbsp; 🔴 60%+ High
        </div>

        <div style="
            margin-top:30px;
            font-size:28px;
            animation: pulse 1.2s infinite;
        ">
            ❤️
        </div>

        <style>
        @keyframes pulse {{
            0% {{ transform: scale(1); }}
            50% {{ transform: scale(1.2); }}
            100% {{ transform: scale(1); }}
        }}
        </style>

    </div>
    """


# ---------------------------
# PDF REPORT GENERATOR
# ---------------------------

def generate_report(age, cholesterol, blood_pressure, max_heart_rate):

    probability, risk, _, advice = analyze(age, cholesterol, blood_pressure, max_heart_rate)

    file_path = "heart_report.pdf"

    doc = SimpleDocTemplate(file_path, pagesize=A4)
    elements = []
    styles = getSampleStyleSheet()

    elements.append(Paragraph("<b>AI Heart Disease Risk Report</b>", styles["Title"]))
    elements.append(Spacer(1, 0.5 * inch))

    content = f"""
    Age: {age}<br/>
    Cholesterol: {cholesterol}<br/>
    Blood Pressure: {blood_pressure}<br/>
    Max Heart Rate: {max_heart_rate}<br/><br/>
    Risk Score: {probability:.2f}%<br/>
    Risk Level: {risk}<br/><br/>
    Recommendation: {advice}
    """

    elements.append(Paragraph(content, styles["Normal"]))
    doc.build(elements)

    return file_path


# ---------------------------
# UI
# ---------------------------

with gr.Blocks(
    css="""
    body {
        background: radial-gradient(circle at top, #0f172a, #020617);
        font-family: 'Segoe UI', sans-serif;
    }
    """
) as demo:

    gr.Markdown(
        """
        <h1 style='
            text-align:center;
            font-size:55px;
            font-weight:900;
            background:linear-gradient(90deg,#22c55e,#3b82f6,#ef4444);
            -webkit-background-clip:text;
            -webkit-text-fill-color:transparent;
        '>
            ❤️ AI Heart Health Dashboard
        </h1>
        """
    )

    with gr.Tabs():

        with gr.Tab("🔍 Risk Analyzer"):

            age = gr.Slider(20, 90, step=1, label="Age")
            cholesterol = gr.Slider(100, 350, step=1, label="Cholesterol")
            blood_pressure = gr.Slider(80, 200, step=1, label="Blood Pressure")
            max_heart_rate = gr.Slider(50, 200, step=1, label="Max Heart Rate")

            output = gr.HTML()

            # LIVE updating (no button)
            age.change(predict, [age, cholesterol, blood_pressure, max_heart_rate], output)
            cholesterol.change(predict, [age, cholesterol, blood_pressure, max_heart_rate], output)
            blood_pressure.change(predict, [age, cholesterol, blood_pressure, max_heart_rate], output)
            max_heart_rate.change(predict, [age, cholesterol, blood_pressure, max_heart_rate], output)

        with gr.Tab("📄 Download Report"):

            report_button = gr.Button("Generate PDF Report")
            file_output = gr.File()

            report_button.click(
                generate_report,
                inputs=[age, cholesterol, blood_pressure, max_heart_rate],
                outputs=file_output
            )


if __name__ == "__main__":
    demo.launch(share=True)