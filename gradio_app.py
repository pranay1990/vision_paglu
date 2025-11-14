# import gradio as gr
# import os
# import re
# import json
# import numpy as np
# import pandas as pd
# from datetime import datetime
# from typing import List, Tuple, Optional
# import tempfile
# import shutil

# # Import your existing modules
# from llm_generator.llm_models import LLmAgent
# from medgemma.med_gemma_preprocessing import load_dicom_images

# # Import MedGemma dependencies
# from transformers import AutoProcessor, AutoModelForImageTextToText
# from PIL import Image
# import torch
# import pydicom

# # ==================== Global Configuration ====================

# # Initialize models globally to avoid reloading
# device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

# # MedGemma Model
# print("Loading MedGemma model...")
# medgemma_model_id = "google/medgemma-4b-it"
# medgemma_model = AutoModelForImageTextToText.from_pretrained(
#     medgemma_model_id,
#     torch_dtype=torch.bfloat16,
#     device_map={"": device},
# )
# medgemma_processor = AutoProcessor.from_pretrained(medgemma_model_id)

# # LLM Model for comparison
# print("Loading LLM comparison model...")
# llm_agent = LLmAgent(model_name="Qwen/Qwen2.5-72B-Instruct")

# # ==================== Doctor Management ====================

# # Initialize dummy doctors data
# DOCTORS_DATA = {
#     "DR001": {
#         "name": "Dr. Sarah Johnson",
#         "specialization": "Radiology",
#         "total_cases": 100,
#         "significantly_different": 8,
#         "moderately_different": 15,
#         "cases": []
#     },
#     "DR002": {
#         "name": "Dr. Michael Chen",
#         "specialization": "Radiology",
#         "total_cases": 150,
#         "significantly_different": 25,
#         "moderately_different": 30,
#         "cases": []
#     },
#     "DR003": {
#         "name": "Dr. Emily Davis",
#         "specialization": "Radiology",
#         "total_cases": 120,
#         "significantly_different": 10,
#         "moderately_different": 20,
#         "cases": []
#     },
#     "DR004": {
#         "name": "Dr. James Wilson",
#         "specialization": "Radiology",
#         "total_cases": 80,
#         "significantly_different": 5,
#         "moderately_different": 12,
#         "cases": []
#     },
#     "DR005": {
#         "name": "Dr. Maria Garcia",
#         "specialization": "Radiology",
#         "total_cases": 200,
#         "significantly_different": 12,
#         "moderately_different": 35,
#         "cases": []
#     },
#     "DR006": {
#         "name": "Dr. Robert Brown",
#         "specialization": "Radiology",
#         "total_cases": 90,
#         "significantly_different": 18,
#         "moderately_different": 15,
#         "cases": []
#     }
# }

# # ==================== Helper Functions ====================

# def extract_level_from_output(model_output: str, tag="level") -> Optional[str]:
#     """Extract content from XML-like tags in model output."""
#     marker = "Output after this:"
#     idx = model_output.find(marker)
#     if idx == -1:
#         # Try without marker
#         match = re.search(fr"<{tag}>(.*?)</{tag}>", model_output, re.DOTALL | re.IGNORECASE)
#     else:
#         sliced_output = model_output[idx + len(marker):]
#         match = re.search(fr"<{tag}>(.*?)</{tag}>", sliced_output, re.DOTALL | re.IGNORECASE)
    
#     if match:
#         return match.group(1).strip()
#     return None


# def calculate_flag_percentage(doctor_id: str) -> float:
#     """Calculate the percentage of significantly different cases."""
#     doctor = DOCTORS_DATA[doctor_id]
#     total = doctor['total_cases']
#     flags = doctor['significantly_different']
#     return (flags / total * 100) if total > 0 else 0


# def check_warning_threshold(doctor_id: str) -> bool:
#     """Check if doctor has exceeded 15% threshold."""
#     percentage = calculate_flag_percentage(doctor_id)
#     return percentage >= 15


# def get_doctor_statistics() -> pd.DataFrame:
#     """Get statistics for all doctors as a DataFrame."""
#     data = []
#     for doctor_id, info in DOCTORS_DATA.items():
#         flag_percentage = calculate_flag_percentage(doctor_id)
#         warning = "⚠️ WARNING" if check_warning_threshold(doctor_id) else "✓ OK"
        
#         data.append({
#             "Doctor ID": doctor_id,
#             "Name": info['name'],
#             "Total Cases": info['total_cases'],
#             "Moderate Diff": info['moderately_different'],
#             "Significant Diff": info['significantly_different'],
#             "Flag %": f"{flag_percentage:.1f}%",
#             "Status": warning
#         })
    
#     return pd.DataFrame(data)


# # ==================== MedGemma Report Generation ====================

# def generate_medgemma_report(dicom_files: List[str]) -> Tuple[str, str]:
#     """
#     Generate a radiology report from DICOM files using MedGemma.
    
#     Args:
#         dicom_files: List of paths to DICOM files
        
#     Returns:
#         Tuple of (report_text, status_message)
#     """
#     try:
#         if not dicom_files or len(dicom_files) == 0:
#             return "", "❌ No DICOM files uploaded"
        
#         # Load and preprocess DICOM images
#         print(f"Processing {len(dicom_files)} DICOM files...")
#         images, spacings = load_dicom_images(dicom_files)
        
#         # MedGemma system prompt
#         system_prompt = """You are a senior consultant neuroradiologist with over 15 years of experience in emergency neuroimaging and CT brain interpretation, especially stroke and neuro-trauma.

# Your task is to analyze the CT head (non-contrast CT brain) images and generate a polished, professional radiology report.

# Critical constraints:
# 1. Describe actual radiologic findings from the CT images accurately.
# 2. Preserve all pathology types exactly (e.g., intraparenchymal hemorrhage, intraventricular hemorrhage, subdural hemorrhage, edema, midline shift).
# 3. Describe lesion locations precisely (e.g., left corona radiata, left thalamus, ganglio-capsular region, falx cerebri, tentorium cerebelli, ventricles).
# 4. Include quantifications where visible: measurements, HU values if determinable, and numeric midline shift.
# 5. Clearly identify the type of stroke if present: hemorrhagic or ischemic.
# 6. Do NOT introduce differential diagnoses like tumor, abscess, or neoplasm unless clearly indicated by imaging.
# 7. Do not contradict your findings.
# 8. Do not invent findings not visible in the images.
# 9. If uncertain about a finding, use appropriate hedging language ("likely", "suggestive of", "could represent").

# Required output format:

# Clinical Profile:
# [Summarize any clinical information provided, or state "Clinical history not provided"]

# Technique:
# [State this is a non-contrast CT head/brain with standard acquisition details]

# Findings:
# - Start with life-threatening and primary intracranial findings
# - Describe any hemorrhage with exact location, density, size, and surrounding edema
# - Describe any intraventricular extension and which ventricles are involved
# - Describe mass effect: ventricular compression, sulcal effacement, midline shift with direction and measurement
# - Describe extra-axial hemorrhage if present
# - Comment on remainder of brain parenchyma, cerebellum, and brainstem
# - Comment on calvarium/skull, orbits, mastoid air cells, and paranasal sinuses

# Impression:
# [Provide concise, numbered impression with main diagnosis first]"""

#         user_prompt = """Analyze these CT brain images and generate a detailed radiology report following the format specified in your instructions. 

# Specifically evaluate for:
# 1. Evidence of acute stroke (hemorrhagic or ischemic)
# 2. Intraparenchymal or intraventricular hemorrhage
# 3. Mass effect and midline shift
# 4. Extra-axial collections
# 5. Brain parenchyma abnormalities
# 6. Other relevant findings

# Provide measurements and precise anatomical locations for all significant findings."""

#         # Create messages with images
#         user_content = [{"type": "text", "text": user_prompt}]
#         for img in images:
#             user_content.append({"type": "image", "image": img})

#         messages = [
#             {
#                 "role": "system",
#                 "content": [{"type": "text", "text": system_prompt}]
#             },
#             {
#                 "role": "user",
#                 "content": user_content
#             }
#         ]

#         # Process inputs
#         inputs = medgemma_processor.apply_chat_template(
#             messages,
#             add_generation_prompt=True,
#             tokenize=True,
#             return_dict=True,
#             return_tensors="pt"
#         ).to(device, dtype=torch.bfloat16)

#         input_len = inputs["input_ids"].shape[-1]

#         # Generate report
#         print("Generating MedGemma report...")
#         with torch.inference_mode():
#             generation = medgemma_model.generate(
#                 **inputs, 
#                 max_new_tokens=1000,
#                 do_sample=False
#             )
#             generation = generation[0][input_len:]

#         # Decode result
#         report = medgemma_processor.decode(generation, skip_special_tokens=True)
        
#         status = f"✅ Successfully generated report from {len(dicom_files)} DICOM files"
#         return report, status
        
#     except Exception as e:
#         error_msg = f"❌ Error generating MedGemma report: {str(e)}"
#         print(error_msg)
#         return "", error_msg


# # ==================== Report Comparison ====================

# def compare_reports(medgemma_report: str, doctor_report: str, doctor_id: str) -> Tuple[str, str, str, pd.DataFrame]:
#     """
#     Compare MedGemma report with doctor's report using LLM.
    
#     Args:
#         medgemma_report: AI-generated report
#         doctor_report: Doctor's original report
#         doctor_id: Selected doctor's ID
        
#     Returns:
#         Tuple of (classification, reason, warning_message, updated_statistics)
#     """
#     try:
#         if not medgemma_report or not doctor_report:
#             return "❌ Missing Reports", "Both reports are required for comparison", "", get_doctor_statistics()
        
#         if not doctor_id or doctor_id not in DOCTORS_DATA:
#             return "❌ Invalid Doctor", "Please select a valid doctor", "", get_doctor_statistics()
        
#         # Classification prompt
#         classification_prompt = f"""
# You are a medical report comparison system with deep understanding of radiology.

# You will be given two medical reports:

# --- REPORT 1 (MedGemma AI Report) ---
# {medgemma_report}

# --- REPORT 2 (Doctor's Report) ---
# {doctor_report}

# Your task:

# 1. Identify the clinically meaningful differences between the two reports.
# 2. Classify how different are the **impressions or conclusions** of the medical reports.

# Your output must include:

# 1. A classification of the difference level wrapped in:
#    <level> ... </level>

# --------------------------------------------------
# CLASSIFICATION RULES (STRICT AND MUST BE FOLLOWED)
# --------------------------------------------------

# You must choose exactly one of the following:

# ### 1. "almost same"
# Use this ONLY when:
# - Both reports describe the SAME underlying pathology,
# - In the SAME anatomical location,
# - With similar severity and pattern,
# - Even if minor wording/measurement differences exist.

# ### 2. "moderately different"
# Use this when:
# - The **impressions or conclusions** of the reports describe related/similar types of pathology,
# - But differ in severity, size, extent, or exact distribution.
# - OR one report shows small/limited stroke while the other shows larger or more extensive stroke.

# ### 3. "significantly different"
# Use this when:
# - The **impressions or conclusions** of the reports differ fundamentally,
# - OR the type of pathology differs,
# - OR the anatomical side differs substantially,
# - OR one report shows severe pathology and the other shows no acute abnormality.

# --------------------------------------------------

# Your final output must contain ONLY:
# <level>your_level_here</level>

# Output after this:
# """

#         # Get classification
#         print("Comparing reports...")
#         classification = None
#         max_attempts = 3
#         attempts = 0
        
#         while classification is None and attempts < max_attempts:
#             generated_output = llm_agent.generate_responses(classification_prompt)
#             classification = extract_level_from_output(generated_output, tag="level")
#             attempts += 1
        
#         if classification is None:
#             return "❌ Classification Failed", "Failed to extract classification from model", "", get_doctor_statistics()
        
#         # Get reason if significantly different
#         reason = ""
#         if "significantly" in classification.lower():
#             reason_prompt = f"""
# You are a medical report comparison system with deep understanding of radiology.

# You will be given two medical reports:

# --- REPORT 1 (MedGemma AI Report) ---
# {medgemma_report}

# --- REPORT 2 (Doctor's Report) ---
# {doctor_report}

# Your task to generate an explanation of the key differences between the impressions of the medical reports wrapped in:
#     <reason> ... </reason>

# Your final output must contain ONLY:
# <reason>your explanation here</reason>

# Output after this:
# """
            
#             attempts = 0
#             while reason is None and attempts < max_attempts:
#                 generated_output = llm_agent.generate_responses(reason_prompt)
#                 reason = extract_level_from_output(generated_output, tag="reason")
#                 attempts += 1
            
#             if reason is None:
#                 reason = "Unable to extract detailed reasoning from model."
        
#         # Update doctor statistics
#         doctor = DOCTORS_DATA[doctor_id]
#         doctor['total_cases'] += 1
        
#         flag_raised = False
#         if "significantly" in classification.lower():
#             doctor['significantly_different'] += 1
#             flag_raised = True
#         elif "moderately" in classification.lower():
#             doctor['moderately_different'] += 1
        
#         # Store case record
#         case_record = {
#             "timestamp": datetime.now().isoformat(),
#             "classification": classification,
#             "flag_raised": flag_raised,
#             "reason": reason if reason else "N/A"
#         }
#         doctor['cases'].append(case_record)
        
#         # Check warning threshold
#         flag_percentage = calculate_flag_percentage(doctor_id)
#         warning_exceeded = check_warning_threshold(doctor_id)
        
#         # Format results
#         classification_display = f"**Classification:** {classification.upper()}"
#         if flag_raised:
#             classification_display += "\n\n🚩 **FLAG RAISED** - Significant difference detected"
        
#         reason_display = ""
#         if reason:
#             reason_display = f"\n\n**Clinical Differences:**\n{reason}"
        
#         warning_message = ""
#         if warning_exceeded:
#             warning_message = f"""
# ⚠️ **WARNING ALERT** ⚠️

# Dr. {doctor['name']} ({doctor_id}) has exceeded the 15% threshold!

# **Statistics:**
# - Total Cases: {doctor['total_cases']}
# - Significantly Different: {doctor['significantly_different']}
# - Flag Percentage: {flag_percentage:.1f}%

# **Action Required:** This doctor requires immediate review for quality assurance.
# """
#         else:
#             warning_message = f"""
# ✅ **Within Threshold**

# Dr. {doctor['name']} ({doctor_id})

# **Statistics:**
# - Total Cases: {doctor['total_cases']}
# - Significantly Different: {doctor['significantly_different']}
# - Flag Percentage: {flag_percentage:.1f}%
# """
        
#         # Get updated statistics
#         updated_stats = get_doctor_statistics()
        
#         return classification_display, reason_display, warning_message, updated_stats
        
#     except Exception as e:
#         error_msg = f"❌ Error during comparison: {str(e)}"
#         print(error_msg)
#         return error_msg, "", "", get_doctor_statistics()


# # ==================== Gradio Interface ====================

# def create_gradio_interface():
#     """Create the Gradio interface for the medical report analysis system."""
    
#     with gr.Blocks(title="Medical Report Analysis System", theme=gr.themes.Soft()) as app:
#         gr.Markdown("""
#         # 🏥 Medical Report Analysis System
#         ### AI-Powered Diagnostic Quality Monitoring with MedGemma & LLM
        
#         Upload DICOM files to generate AI reports, compare with doctor's reports, and monitor diagnostic accuracy.
#         """)
        
#         with gr.Tabs():
#             # ==================== Tab 1: Generate MedGemma Report ====================
#             with gr.Tab("📁 Step 1: Generate AI Report"):
#                 gr.Markdown("""
#                 ### Upload DICOM Files
#                 Upload CT brain DICOM files to generate an AI-powered radiology report using MedGemma.
#                 """)
                
#                 with gr.Row():
#                     with gr.Column(scale=2):
#                         dicom_upload = gr.File(
#                             label="Upload DICOM Files",
#                             file_count="multiple",
#                             file_types=[".dcm"],
#                             type="filepath"
#                         )
#                         generate_btn = gr.Button("🔬 Generate MedGemma Report", variant="primary", size="lg")
                    
#                     with gr.Column(scale=3):
#                         medgemma_status = gr.Textbox(
#                             label="Status",
#                             interactive=False,
#                             placeholder="Upload DICOM files and click generate..."
#                         )
#                         medgemma_report_output = gr.Textbox(
#                             label="Generated MedGemma Report",
#                             lines=20,
#                             interactive=True,
#                             placeholder="AI-generated report will appear here..."
#                         )
                
#                 # Connect generate button
#                 generate_btn.click(
#                     fn=generate_medgemma_report,
#                     inputs=[dicom_upload],
#                     outputs=[medgemma_report_output, medgemma_status]
#                 )
            
#             # ==================== Tab 2: Compare Reports ====================
#             with gr.Tab("⚖️ Step 2: Compare Reports"):
#                 gr.Markdown("""
#                 ### Compare AI Report with Doctor's Report
#                 Enter the doctor's original report and compare it with the MedGemma AI report.
#                 """)
                
#                 with gr.Row():
#                     with gr.Column():
#                         doctor_selector = gr.Dropdown(
#                             choices=[f"{did} - {info['name']}" for did, info in DOCTORS_DATA.items()],
#                             label="Select Doctor",
#                             value=None
#                         )
                        
#                         doctor_report_input = gr.Textbox(
#                             label="Doctor's Original Report",
#                             lines=15,
#                             placeholder="Paste doctor's report here..."
#                         )
                        
#                         medgemma_report_compare = gr.Textbox(
#                             label="MedGemma AI Report (from Step 1)",
#                             lines=15,
#                             placeholder="Copy report from Step 1 or paste here..."
#                         )
                        
#                         compare_btn = gr.Button("🔍 Compare Reports", variant="primary", size="lg")
                    
#                     with gr.Column():
#                         classification_output = gr.Markdown(label="Classification Result")
#                         reason_output = gr.Markdown(label="Clinical Differences")
#                         warning_output = gr.Markdown(label="Doctor Status")
                
#                 # Connect compare button
#                 compare_btn.click(
#                     fn=lambda doc_selector, *args: compare_reports(
#                         args[0], args[1], 
#                         doc_selector.split(" - ")[0] if doc_selector else ""
#                     ),
#                     inputs=[doctor_selector, medgemma_report_compare, doctor_report_input],
#                     outputs=[classification_output, reason_output, warning_output, gr.State()]
#                 )
            
#             # ==================== Tab 3: Doctor Dashboard ====================
#             with gr.Tab("📊 Step 3: Doctor Dashboard"):
#                 gr.Markdown("""
#                 ### Doctor Performance Monitoring
#                 View statistics for all doctors and identify those exceeding the 15% threshold.
#                 """)
                
#                 refresh_btn = gr.Button("🔄 Refresh Statistics", variant="secondary")
                
#                 doctor_stats_table = gr.Dataframe(
#                     value=get_doctor_statistics(),
#                     label="Doctor Statistics",
#                     interactive=False,
#                     wrap=True
#                 )
                
#                 gr.Markdown("""
#                 ### Legend
#                 - **✓ OK**: Doctor is within acceptable threshold (<15% significantly different)
#                 - **⚠️ WARNING**: Doctor has exceeded 15% threshold and requires review
                
#                 ### Interpretation
#                 - **Moderate Diff**: Minor variations in reporting, non-critical differences
#                 - **Significant Diff**: Major discrepancies requiring investigation
#                 - **Flag %**: Percentage of cases with significant differences
#                 """)
                
#                 # Connect refresh button
#                 refresh_btn.click(
#                     fn=get_doctor_statistics,
#                     inputs=[],
#                     outputs=[doctor_stats_table]
#                 )
        
#         # Add footer
#         gr.Markdown("""
#         ---
#         **System Information:**
#         - MedGemma Model: google/medgemma-4b-it
#         - Comparison Model: Qwen/Qwen2.5-72B-Instruct
#         - Warning Threshold: 15% significantly different cases
        
#         *Note: This system uses dummy doctor data for demonstration. In production, connect to actual database.*
#         """)
    
#     return app


# # ==================== Main ====================

# if __name__ == "__main__":
#     print("Initializing Gradio Medical Report Analysis System...")
    
#     # Create and launch the interface
#     app = create_gradio_interface()
    
#     app.launch(
#         server_name="0.0.0.0",
#         server_port=7860,
#         share=False,
#         debug=True
#     )

######################################################################################################################################################################################

# medgemma_gradio_app.py
# (Full file: gradio_app.py)
import gradio as gr
import os
import re
import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Tuple, Optional
import tempfile
import shutil
from io import BytesIO

# File parsing libs
import PyPDF2
from docx import Document

# Import your existing modules (keep as-is)
from llm_generator.llm_models import LLmAgent
from medgemma.med_gemma_preprocessing import load_dicom_images

# MedGemma dependencies
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import torch
import pydicom

# ==================== Global Configuration ====================
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

# MedGemma Model (unchanged from original - keep your path/model id)
print("Loading MedGemma model...")
medgemma_model_id = "google/medgemma-4b-it"
medgemma_model = AutoModelForImageTextToText.from_pretrained(
    medgemma_model_id,
    torch_dtype=torch.bfloat16,
    device_map={"": device},
)
medgemma_processor = AutoProcessor.from_pretrained(medgemma_model_id)

# LLM Model for comparison
print("Loading LLM comparison model...")
llm_agent = LLmAgent(model_name="Qwen/Qwen2.5-72B-Instruct")

# ==================== Doctor Management (unchanged) ====================
DOCTORS_DATA = {
    "DR001": {
        "name": "Dr. Sarah Johnson",
        "specialization": "Radiology",
        "total_cases": 100,
        "significantly_different": 8,
        "moderately_different": 15,
        "cases": []
    },
    "DR002": {
        "name": "Dr. Michael Chen",
        "specialization": "Radiology",
        "total_cases": 150,
        "significantly_different": 25,
        "moderately_different": 30,
        "cases": []
    },
    "DR003": {
        "name": "Dr. Emily Davis",
        "specialization": "Radiology",
        "total_cases": 120,
        "significantly_different": 10,
        "moderately_different": 20,
        "cases": []
    },
    "DR004": {
        "name": "Dr. James Wilson",
        "specialization": "Radiology",
        "total_cases": 80,
        "significantly_different": 5,
        "moderately_different": 12,
        "cases": []
    },
    "DR005": {
        "name": "Dr. Maria Garcia",
        "specialization": "Radiology",
        "total_cases": 200,
        "significantly_different": 12,
        "moderately_different": 35,
        "cases": []
    },
    "DR006": {
        "name": "Dr. Robert Brown",
        "specialization": "Radiology",
        "total_cases": 90,
        "significantly_different": 18,
        "moderately_different": 15,
        "cases": []
    }
}

# ==================== Helper Functions ====================

def extract_level_from_output(model_output: str, tag="level") -> Optional[str]:
    """Extract content from XML-like tags in model output."""
    if not model_output:
        return None
    marker = "Output after this:"
    idx = model_output.find(marker)
    if idx == -1:
        match = re.search(fr"<{tag}>(.*?)</{tag}>", model_output, re.DOTALL | re.IGNORECASE)
    else:
        sliced_output = model_output[idx + len(marker):]
        match = re.search(fr"<{tag}>(.*?)</{tag}>", sliced_output, re.DOTALL | re.IGNORECASE)
    
    if match:
        return match.group(1).strip()
    return None


def calculate_flag_percentage(doctor_id: str) -> float:
    doctor = DOCTORS_DATA[doctor_id]
    total = doctor['total_cases']
    flags = doctor['significantly_different']
    return (flags / total * 100) if total > 0 else 0


def check_warning_threshold(doctor_id: str) -> bool:
    percentage = calculate_flag_percentage(doctor_id)
    return percentage >= 15


def get_doctor_statistics() -> pd.DataFrame:
    data = []
    for doctor_id, info in DOCTORS_DATA.items():
        flag_percentage = calculate_flag_percentage(doctor_id)
        warning = "⚠️ WARNING" if check_warning_threshold(doctor_id) else "✓ OK"
        
        data.append({
            "Doctor ID": doctor_id,
            "Name": info['name'],
            "Total Cases": info['total_cases'],
            "Moderate Diff": info['moderately_different'],
            "Significant Diff": info['significantly_different'],
            "Flag %": f"{flag_percentage:.1f}%",
            "Status": warning
        })
    
    return pd.DataFrame(data)

# ==================== File Parsing for Doctor's Report ====================

def extract_text_from_file(uploaded_file) -> str:
    """
    Accepts either:
    - a filepath string
    - a file-like object with .name attribute (gr.File returns temp file)
    Returns the extracted text (str).
    Supports .txt, .pdf, .docx
    """
    if uploaded_file is None:
        return ""
    
    # Determine path
    if isinstance(uploaded_file, str):
        path = uploaded_file
    else:
        # gradio usually provides a tmp file object with .name or an object with 'file' key depending on type
        if hasattr(uploaded_file, "name"):
            path = uploaded_file.name
        elif isinstance(uploaded_file, dict) and "name" in uploaded_file:
            path = uploaded_file["name"]
        else:
            # Attempt to save bytes to temporary file
            try:
                tmp = tempfile.NamedTemporaryFile(delete=False)
                tmp.write(uploaded_file.read())
                tmp.close()
                path = tmp.name
            except Exception:
                return ""
    
    _, ext = os.path.splitext(path.lower())
    try:
        if ext == ".txt" or ext == ".text":
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        elif ext == ".pdf":
            text_pages = []
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    try:
                        text_pages.append(page.extract_text() or "")
                    except Exception:
                        # fallback
                        text_pages.append("")
            return "\n".join(text_pages).strip()
        elif ext == ".docx":
            doc = Document(path)
            paragraphs = [p.text for p in doc.paragraphs]
            return "\n".join(paragraphs).strip()
        else:
            # Try to read as text fallback
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
    except Exception as e:
        # If something failed, return an informative string
        return f"[Error extracting text from file: {str(e)}]"

# ==================== MedGemma Report Generation (unchanged) ====================
def generate_medgemma_report(dicom_files: List[str]) -> Tuple[str, str]:
    """Generate a radiology report from DICOM files using MedGemma (deterministic: temperature=0)."""
    try:
        if not dicom_files:
            return "", "❌ No DICOM files uploaded"

        print(f"Processing {len(dicom_files)} DICOM files...")
        images, _ = load_dicom_images(dicom_files)



# #def generate_medgemma_report(dicom_files: List[str]) -> Tuple[str, str]:
# #    """
# #    Generate a radiology report from DICOM files using MedGemma.
#     Returns (report_text, status_message)
#     """
#     try:
#         if not dicom_files or len(dicom_files) == 0:
#             return "", "❌ No DICOM files uploaded"
        
#         # Load and preprocess DICOM images
#         print(f"Processing {len(dicom_files)} DICOM files...")
        
        # system & user prompts (kept same as original)
        system_prompt = """You are a senior consultant neuroradiologist with over 15 years of experience in emergency neuroimaging and CT brain interpretation, especially stroke and neuro-trauma.

Your task is to analyze the CT head (non-contrast CT brain) images and generate a polished, professional radiology report.

Critical constraints:
1. Describe actual radiologic findings from the CT images accurately.
2. Preserve all pathology types exactly (e.g., intraparenchymal hemorrhage, intraventricular hemorrhage, subdural hemorrhage, edema, midline shift).
3. Describe lesion locations precisely (e.g., left corona radiata, left thalamus, ganglio-capsular region, falx cerebri, tentorium cerebelli, ventricles).
4. Include quantifications where visible: measurements, HU values if determinable, and numeric midline shift.
5. Clearly identify the type of stroke if present: hemorrhagic or ischemic.
6. Do NOT introduce differential diagnoses like tumor, abscess, or neoplasm unless clearly indicated by imaging.
7. Do not contradict your findings.
8. Do not invent findings not visible in the images.
9. If uncertain about a finding, use appropriate hedging language ("likely", "suggestive of", "could represent").

Required output format:

Clinical Profile:
[Summarize any clinical information provided, or state "Clinical history not provided"]

Technique:
[State this is a non-contrast CT head/brain with standard acquisition details]

Findings:
- Start with life-threatening and primary intracranial findings
- Describe any hemorrhage with exact location, density, size, and surrounding edema
- Describe any intraventricular extension and which ventricles are involved
- Describe mass effect: ventricular compression, sulcal effacement, midline shift with direction and measurement
- Describe extra-axial hemorrhage if present
- Comment on remainder of brain parenchyma, cerebellum, and brainstem
- Comment on calvarium/skull, orbits, mastoid air cells, and paranasal sinuses

Impression:
[Provide concise, numbered impression with main diagnosis first]"""

        user_prompt = """Analyze these CT brain images and generate a detailed radiology report following the format specified in your instructions. 

Specifically evaluate for:
1. Evidence of acute stroke (hemorrhagic or ischemic)
2. Intraparenchymal or intraventricular hemorrhage
3. Mass effect and midline shift
4. Extra-axial collections
5. Brain parenchyma abnormalities
6. Other relevant findings

Provide measurements and precise anatomical locations for all significant findings."""

        # Create messages with images
        user_content = [{"type": "text", "text": user_prompt}]
        for img in images:
            user_content.append({"type": "image", "image": img})

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}]
            },
            {
                "role": "user",
                "content": user_content
            }
        ]


        #Process and move to device
        inputs = medgemma_processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(device, dtype=torch.bfloat16)

        input_len = inputs["input_ids"].shape[-1]


        # Generate report
        print("Generating MedGemma report...")
        with torch.inference_mode():
            generation = medgemma_model.generate(
                **inputs, 
                max_new_tokens=1000,
                temperature=0.0,        # << 🔥 KEY CHANGE FOR STABILITY
                do_sample=False
            )
            generation = generation[0][input_len:]

        # Decode result
        report = medgemma_processor.decode(generation, skip_special_tokens=True)
        
        status = f"✅ Successfully generated report from {len(dicom_files)} DICOM files"
        return report, status
        
    except Exception as e:
        error_msg = f"❌ Error generating MedGemma report: {str(e)}"
        print(error_msg)
        return "", error_msg

# ==================== Report Comparison (unchanged logic) ====================

def compare_reports(medgemma_report: str, doctor_report: str, doctor_id: str) -> Tuple[str, str, str, pd.DataFrame]:
    """
    Compare MedGemma report with doctor's report using LLM.
    Returns classification_display, reason_display, warning_message, updated_stats
    """
    try:
        if not medgemma_report or not doctor_report:
            return "❌ Missing Reports", "Both reports are required for comparison", "", get_doctor_statistics()
        
        if not doctor_id or doctor_id not in DOCTORS_DATA:
            return "❌ Invalid Doctor", "Please select a valid doctor", "", get_doctor_statistics()
        
        classification_prompt = f"""
You are a medical report comparison system with deep understanding of radiology.

You will be given two medical reports:

--- REPORT 1 (MedGemma AI Report) ---
{medgemma_report}

--- REPORT 2 (Doctor's Report) ---
{doctor_report}

Your task:

1. Identify the clinically meaningful differences between the two reports.
2. Classify how different are the impressions or conclusions of the medical reports.

Your output must include:

1. A classification of the difference level wrapped in:
   <level> ... </level>

--------------------------------------------------
CLASSIFICATION RULES (STRICT AND MUST BE FOLLOWED)
--------------------------------------------------

You must choose exactly one of the following:

### 1. "almost same"
Use this ONLY when:
- Both reports describe the SAME underlying pathology,
- In the SAME anatomical location,
- With similar severity and pattern,
- Even if minor wording/measurement differences exist.

### 2. "moderately different"
Use this when:
- The impressions or conclusions of the reports describe related/similar types of pathology,
- But differ in severity, size, extent, or exact distribution.
- OR one report shows small/limited stroke while the other shows larger or more extensive stroke.

### 3. "significantly different"
Use this when:
- The impressions or conclusions of the reports differ fundamentally,
- OR the type of pathology differs,
- OR the anatomical side differs substantially,
- OR one report shows severe pathology and the other shows no acute abnormality.

--------------------------------------------------

Your final output must contain ONLY:
<level>your_level_here</level>

Output after this:
"""

        print("Comparing reports...")
        classification = None
        max_attempts = 3
        attempts = 0
        
        while classification is None and attempts < max_attempts:
            generated_output = llm_agent.generate_responses(classification_prompt)
            classification = extract_level_from_output(generated_output, tag="level")
            attempts += 1
        
        if classification is None:
            return "❌ Classification Failed", "Failed to extract classification from model", "", get_doctor_statistics()
        
        reason = ""
        if "significantly" in classification.lower():
            reason_prompt = f"""
You are a medical report comparison system with deep understanding of radiology.

You will be given two medical reports:

--- REPORT 1 (MedGemma AI Report) ---
{medgemma_report}

--- REPORT 2 (Doctor's Report) ---
{doctor_report}

Your task to generate an explanation of the key differences between the impressions of the medical reports wrapped in:
    <reason> ... </reason>

Your final output must contain ONLY:
<reason>your explanation here</reason>

Output after this:
"""
            attempts = 0
            while reason is None and attempts < max_attempts:
                generated_output = llm_agent.generate_responses(reason_prompt)
                reason = extract_level_from_output(generated_output, tag="reason")
                attempts += 1
            
            if reason is None:
                reason = "Unable to extract detailed reasoning from model."
        
        # Update doctor statistics
        doctor = DOCTORS_DATA[doctor_id]
        doctor['total_cases'] += 1
        
        flag_raised = False
        if "significantly" in classification.lower():
            doctor['significantly_different'] += 1
            flag_raised = True
        elif "moderately" in classification.lower():
            doctor['moderately_different'] += 1
        
        case_record = {
            "timestamp": datetime.now().isoformat(),
            "classification": classification,
            "flag_raised": flag_raised,
            "reason": reason if reason else "N/A"
        }
        doctor['cases'].append(case_record)
        
        flag_percentage = calculate_flag_percentage(doctor_id)
        warning_exceeded = check_warning_threshold(doctor_id)
        
        classification_display = f"**Classification:** {classification.upper()}"
        if flag_raised:
            classification_display += "\n\n🚩 **FLAG RAISED** - Significant difference detected"
        
        reason_display = ""
        if reason:
            reason_display = f"\n\n**Clinical Differences:**\n{reason}"
        
        warning_message = ""
        if warning_exceeded:
            warning_message = f"""
⚠️ **WARNING ALERT** ⚠️

Dr. {doctor['name']} ({doctor_id}) has exceeded the 15% threshold!

**Statistics:**
- Total Cases: {doctor['total_cases']}
- Significantly Different: {doctor['significantly_different']}
- Flag Percentage: {flag_percentage:.1f}%

**Action Required:** This doctor requires immediate review for quality assurance.
"""
        else:
            warning_message = f"""
✅ **Within Threshold**

Dr. {doctor['name']} ({doctor_id})

**Statistics:**
- Total Cases: {doctor['total_cases']}
- Significantly Different: {doctor['significantly_different']}
- Flag Percentage: {flag_percentage:.1f}%
"""
        
        updated_stats = get_doctor_statistics()
        
        return classification_display, reason_display, warning_message, updated_stats
        
    except Exception as e:
        error_msg = f"❌ Error during comparison: {str(e)}"
        print(error_msg)
        return error_msg, "", "", get_doctor_statistics()

# ==================== Gradio Interface ====================

def create_gradio_interface():
    """Create the Gradio interface for the medical report analysis system."""
    
    with gr.Blocks(title="Medical Report Analysis System", theme=gr.themes.Soft()) as app:
        gr.Markdown("""
        # 🏥 Medical Report Analysis System
        ### AI-Powered Diagnostic Quality Monitoring with MedGemma & LLM
        
        Upload DICOM files to generate AI reports, compare with doctor's reports, and monitor diagnostic accuracy.
        """)
        
        # Hidden state to hold latest medgemma report text (declare before wiring)
        medgemma_report_state = gr.State(value="")

        with gr.Tabs():
            # ==================== Tab 1: Generate MedGemma Report ====================
            with gr.Tab("📁 Step 1: Generate AI Report"):
                gr.Markdown("""
                ### Upload DICOM Files
                Upload CT brain DICOM files to generate an AI-powered radiology report using MedGemma.
                """)
                
                with gr.Row():
                    with gr.Column(scale=2):
                        dicom_upload = gr.File(
                            label="Upload DICOM Files",
                            file_count="multiple",
                            file_types=[".dcm"],
                            type="filepath"
                        )
                        generate_btn = gr.Button("🔬 Generate MedGemma Report", variant="primary", size="lg")
                    
                    with gr.Column(scale=3):
                        medgemma_status = gr.Textbox(
                            label="Status",
                            interactive=False,
                            placeholder="Upload DICOM files and click generate..."
                        )
                        medgemma_report_output = gr.Textbox(
                            label="Generated MedGemma Report",
                            lines=20,
                            interactive=True,
                            placeholder="AI-generated report will appear here..."
                        )
                
                # define the generate handler (returns step1_text, status, step2_text, state_value)
                def _generate_and_sync(dicom_files):
                    report, status = generate_medgemma_report(dicom_files)
                    # returns in order: step1 box content, status, step2 box content, hidden state
                    return report, status, report, report

                # Do NOT register the click yet; we'll register after Step2 textbox is created
                # generate_btn.click(fn=_generate_and_sync, inputs=[dicom_upload], outputs=[...])  # will be added later

            # ==================== Tab 2: Compare Reports ====================
            with gr.Tab("⚖️ Step 2: Compare Reports"):
                gr.Markdown("""
                ### Compare AI Report with Doctor's Report
                Upload the doctor's original report (.txt / .pdf / .docx) and compare it with the MedGemma AI report generated in Step 1.
                """)
                
                with gr.Row():
                    with gr.Column():
                        doctor_selector = gr.Dropdown(
                            choices=[f"{did} - {info['name']}" for did, info in DOCTORS_DATA.items()],
                            label="Select Doctor",
                            value=None
                        )
                        
                        # New file uploader for doctor's report (accepts txt/pdf/docx)
                        doctor_report_file = gr.File(
                            label="Doctor's Original Report (upload .txt / .pdf / .docx)",
                            file_count="single",
                            file_types=[".txt", ".pdf", ".docx"],
                            type="filepath"
                        )
                        
                        medgemma_report_compare = gr.Textbox(
                            label="MedGemma AI Report (from Step 1)",
                            lines=15,
                            interactive=False,   # read-only here
                            placeholder="Auto-filled from Step 1 after generating the MedGemma report..."
                        )
                        
                        compare_btn = gr.Button("🔍 Compare Reports", variant="primary", size="lg")
                    
                    with gr.Column():
                        classification_output = gr.Markdown(label="Classification Result")
                        reason_output = gr.Markdown(label="Clinical Differences")
                        warning_output = gr.Markdown(label="Doctor Status")
                
                # Now register the generate_btn click to update both Step1 and Step2 textboxes
                generate_btn.click(
                    fn=_generate_and_sync,
                    inputs=[dicom_upload],
                    outputs=[medgemma_report_output, medgemma_status, medgemma_report_compare, medgemma_report_state],
                    queue=False
                )

                # When user clicks compare: parse uploaded doctor file, get medgemma_report_state, and call compare_reports
                def compare_reports_ui(doctor_selector_value, medgemma_report_text, doctor_file):
                    # doctor id parse
                    doctor_id = ""
                    if doctor_selector_value:
                        doctor_id = doctor_selector_value.split(" - ")[0].strip()
                    
                    # extract doctor report text from uploaded file
                    doctor_report_text = extract_text_from_file(doctor_file)
                    
                    if not medgemma_report_text:
                        return "❌ Missing AI Report", "Please generate the MedGemma report in Step 1 first.", "", get_doctor_statistics()
                    
                    if not doctor_report_text:
                        return "❌ Missing Doctor Report", "Please upload the doctor's report (.txt/.pdf/.docx).", "", get_doctor_statistics()
                    
                    # Call existing compare function
                    return compare_reports(medgemma_report_text, doctor_report_text, doctor_id)
                
                compare_btn.click(
                    fn=compare_reports_ui,
                    inputs=[doctor_selector, medgemma_report_state, doctor_report_file],
                    outputs=[classification_output, reason_output, warning_output, gr.Dataframe(value=get_doctor_statistics())]
                )
            
            # ==================== Tab 3: Doctor Dashboard ====================
            with gr.Tab("📊 Step 3: Doctor Dashboard"):
                gr.Markdown("""
                ### Doctor Performance Monitoring
                View statistics for all doctors and identify those exceeding the 15% threshold.
                """)
                
                refresh_btn = gr.Button("🔄 Refresh Statistics", variant="secondary")
                
                doctor_stats_table = gr.Dataframe(
                    value=get_doctor_statistics(),
                    label="Doctor Statistics",
                    interactive=False,
                    wrap=True
                )
                
                gr.Markdown("""
                ### Legend
                - **✓ OK**: Doctor is within acceptable threshold (<15% significantly different)
                - **⚠️ WARNING**: Doctor has exceeded 15% threshold and requires review
                
                ### Interpretation
                - **Moderate Diff**: Minor variations in reporting, non-critical differences
                - **Significant Diff**: Major discrepancies requiring investigation
                - **Flag %**: Percentage of cases with significant differences
                """)
                
                # Connect refresh button
                refresh_btn.click(
                    fn=get_doctor_statistics,
                    inputs=[],
                    outputs=[doctor_stats_table]
                )
        
        # Add footer
        gr.Markdown("""
        ---
        **System Information:**
        - MedGemma Model: google/medgemma-4b-it
        - Comparison Model: Qwen/Qwen2.5-72B-Instruct
        - Warning Threshold: 15% significantly different cases
        
        *Note: This system uses dummy doctor data for demonstration. In production, connect to actual database.*
        """)
    
    return app

# ==================== Main ====================

if __name__ == "__main__":
    print("Initializing Gradio Medical Report Analysis System...")
    app = create_gradio_interface()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=True
    )


