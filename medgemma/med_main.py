# pip install accelerate transformers
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import torch
import os
import pydicom
import os
from med_gemma_preprocessing import load_dicom_images
import time

# Load model and processor
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
model_id = "google/medgemma-4b-it"
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map={"": device},
)
processor = AutoProcessor.from_pretrained(model_id)

# Path to DICOM files
#dicom_dir = "/mnt/workspace/Dataset_Validation/stroke_hemmoraghic/10/Series3"
#dicom_dir = "/home/merai_bengaluru/workspace/mt95129/medgemma/Hackathon_data_samples/hemmohragic/patient_1/Series2"
dicom_dir = "/app/Hackathon_data_samples/hemmohragic/patient_1/Series2"
#dicom_dir = "/app/Hackathon_data_samples/ischemic/patient_1/4"
#dicom_dir = "/app/Hackathon_data_samples/ischemic/patient_2/2"
#dicom_dir = "/app/Hackathon_data_samples/hemmohragic/patient_2/Series2"
#dicom_dir = "/app/Hackathon_data_samples/Normal/Patient_1/2"
dicom_dir = "/app/Hackathon_data_samples/Normal/Patient_2/2"
dicom_paths = [
    os.path.join(dicom_dir, f) 
    for f in os.listdir(dicom_dir) 
    if f.lower().endswith(".dcm")]

# Load all images and convert to RGB
images, spacings = load_dicom_images(dicom_paths)
# Create a single message with multiple images

# Enhanced system prompt for neuroradiologist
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

#user_content = [{"type": "text", "text": "Generate a detailed medical report for the images, and also provide the information whether stroke is present or not."}]
#for img in images:
#    user_content.append({"type": "image", "image": img})

#messages = [
#    {
#        "role": "system",
#        "content": [{"type": "text", "text": "You are an expert radiologist."}]
#    },
#    {
#        "role": "user",
#        "content": user_content
#    }
#]

# User prompt requesting detailed analysis
user_prompt = """Analyze these CT brain images and generate a detailed radiology report following the format specified in your instructions. 

Specifically evaluate for:
1. Evidence of acute stroke (hemorrhagic or ischemic)
2. Intraparenchymal or intraventricular hemorrhage
3. Mass effect and midline shift
4. Extra-axial collections
5. Brain parenchyma abnormalities
6. Other relevant findings

Provide measurements and precise anatomical locations for all significant findings."""

# Create a single message with multiple images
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


# Process and move to device
print(f"Processing {len(images)} DICOM images...")
print("Preparing inputs for model...")




# Process and move to device
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
).to(device, dtype=torch.bfloat16)

input_len = inputs["input_ids"].shape[-1]

# --- Measure inference speed and GPU memory ---
if torch.cuda.is_available():
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

print("Running inference... This may take a few minutes.")

# Inference
##with torch.inference_mode():
##    generation = model.generate(**inputs, max_new_tokens=500, do_sample=False)
##    generation = generation[0][input_len:]

# Inference with increased token limit for detailed report
with torch.inference_mode():
    generation = model.generate(
        **inputs, 
        max_new_tokens=1000,  # Increased for detailed report
        do_sample=False
    )
    generation = generation[0][input_len:]

# Decode result
decoded = processor.decode(generation, skip_special_tokens=True)

end_time = time.time()

##print("Combined Report:\n", decoded)
print("\n" + "="*80)
print("RADIOLOGY REPORT")
print("="*80)
print(decoded)
print("="*80)


# Print metrics
if torch.cuda.is_available():
    total_time = end_time - start_time
    max_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)  # in MB
    print(f"Inference time: {total_time:.2f} seconds")
    print(f"Peak GPU memory usage: {max_memory:.2f} MB")
