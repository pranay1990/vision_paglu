import re
import numpy as np
import pandas as pd
import os
from llm_models import LLmAgent


def extract_reason_and_level(model_output: str, tag="level"):
    """
    Extracts <reason>...</reason> and <level>...</level> AFTER the first 'EXAMPLE OUTPUT'.
    Returns (reason, level) or (None, None) if not found.
    """
    # Find the position after first EXAMPLE OUTPUT
    marker = "Output after this:"
    idx = model_output.find(marker)
    if idx == -1:
        return None, None
    
    # Slice output only AFTER EXAMPLE OUTPUT
    sliced_output = model_output[idx + len(marker):]

    # Regex to extract content inside the tags (DOTALL = allow multiline)
    # reason_match = re.search(r"<reason>(.*?)</reason>", sliced_output, re.DOTALL | re.IGNORECASE)
    level_match = re.search(fr"<{tag}>(.*?)</{tag}>", sliced_output, re.DOTALL | re.IGNORECASE)

    if not level_match:
        return None, None

    # reason = reason_match.group(1).strip()
    level = level_match.group(1).strip()

    return level



REPORT_1= """
Clinical Profile:
Clinical history not provided.
 
Technique:
Non-contrast CT head with standard acquisition details.
 
Findings:
 
*   **Intracranial Hemorrhage:** There is a large intraparenchymal hemorrhage located in the left thalamus. The hemorrhage appears to be a deep hemorrhage with surrounding edema. The density is approximately 30-40 Hounsfield Units (HU).
 
*   **Intraventricular Hemorrhage:** There is a small amount of intraventricular hemorrhage, likely in the left lateral ventricle.
 
*   **Mass Effect:** There is mild midline shift to the right.
 
*   **Brain Parenchyma:** The remainder of the brain parenchyma appears relatively normal.
 
*   **Cerebellum:** The cerebellum appears normal.
 
*   **Brainstem:** The brainstem appears normal.
 
*   **Calvarium/Skull:** The calvarium/skull appears intact.
 
*   **Orbit:** The orbits appear normal.
 
*   **Mastoid Air Cells:** The mastoid air cells appear normal.
 
*   **Paranasal Sinuses:** The paranasal sinuses appear normal.
 
Impression:
 
1.  Large intraparenchymal hemorrhage in the left thalamus with surrounding edema.
2.  Small amount of intraventricular hemorrhage.
3.  Mild midline shift to the right.
"""


REPORT_2 = """
Clinical Profile:
Alleged h/o trauma today
h/o unconsciousness since then
h/o vomiting
h/o HTNx 6yrs
No H/o DM/TB/ Allergy/BA/relevant surgeries
h/o alcohol and tobacco chewing x 30yrs

Technique:
Axial sections of brain were taken from posterior fossa to high parietal region without IV contrast.

Findings:
ET tube and NG tube noted in situ.
A mild ill-defined hypodense area is noted in the left corona radiata with attenuation value of +20 to +25 HU, measuring roughly 18 x 20 x 15 mm (CC x AP x TR). No definite evidence of acute hemorrhage is seen. The surrounding parenchyma shows minimal indistinct hypoattenuation, likely representing chronic small vessel ischemic changes.
No intraventricular extension is visualized. No significant mass effect or midline shift noted.
Mild prominence of ventricles noted—likely age-related cerebral atrophy.
No subdural hemorrhage visualized along falx cerebri or tentorium cerebelli.
Rest of the brain parenchyma reveals normal appearance.
The cerebellum and brainstem are normal.
Cortical sulci and sylvian fissures appear mildly prominent—likely age-related.
Calvarium is normal. No bony fracture noted.
Both mastoid and both orbits are normal.
Mild mucosal thickening noted in the bilateral maxillary sinuses.
Mucosal polypoidal thickening is seen at the anterior wall of the right maxillary sinus – likely polyp.
Hypodense collection noted in the bilateral nasal cavity – ? retained nasal secretions.
Rest of the paranasal sinuses are normal.

IMPRESSION:
• No evidence of acute intra-parenchymal hemorrhage. Mild hypodense area in the left corona radiata likely represents chronic ischemic change.
• No subdural hemorrhage visualized.
• Mild age-related cerebral atrophy.
"""


llm_model = LLmAgent()

sys_prompt = f"""
You are a medical report comparison system with deep understanding of radiology.

You will be given two medical reports:

--- REPORT 1 ---
{REPORT_1}

--- REPORT 2 ---
{REPORT_2}

Your task:

1. Identify the clinically meaningful differences between the two reports.
2. Classify how different are the **impressions or conclusions** of the medical reports.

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
- The **impressions or conclusions** of the reports describe related/similar types of pathology,
- But differ in severity, size, extent, or exact distribution.
- OR one report shows small/limited stroke while the other shows larger or more extensive stroke.


### 3. "significantly different"
Use this when:
- The **impressions or conclusions** of the reports differ fundamentally,
- OR the type of pathology differs,
- OR the anatomical side differs substantially,
- OR one report shows severe pathology and the other shows no acute abnormality.

--------------------------------------------------

Your final output must contain ONLY:
<level>your_level_here</level>

Output after this:
"""



level_statement = None

while level_statement is None:
    generated_output = llm_model.generate_responses(sys_prompt)
    # print(generated_output)

    level_statement = extract_reason_and_level(generated_output)

print(f"------ Processed output ---------\n\n The level is '{level_statement}")

if "significantly" in level_statement:
    sys_prompt2 = f"""
        You are a medical report comparison system with deep understanding of radiology.

        You will be given two medical reports:

        --- REPORT 1 ---
        {REPORT_1}

        --- REPORT 2 ---
        {REPORT_2}

        Your task to generate an explanation of the key differences between the impressions of the medical reports wrapped in:
            <reason> ... </reason>

        Your final output must contain ONLY:
        <reason>your explanation here</reason>

        Output after this:
    """

    reason_statment = None

    while reason_statment is None:

        generated_output = llm_model.generate_responses(sys_prompt2)

        reason_statment = extract_reason_and_level(generated_output, tag="reason")


    print(f"------ Processed output ---------\n\n The reason is '{reason_statment}")
    

