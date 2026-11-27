from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

doc = Document()

for section in doc.sections:
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)


def set_run_font(run, size=12, bold=False, name="Times New Roman"):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    r = run._element
    rPr = r.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn("w:eastAsia"), name)


def add_centered(text, size=12, bold=False, space_after=6, space_before=0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold)
    return p


def add_heading_left(text, size=14, bold=True, space_before=14, space_after=8):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold)
    return p


def add_body(text, size=12, first_line_indent=0.3, space_after=8, justify=True):
    p = doc.add_paragraph()
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(space_after)
    if first_line_indent:
        p.paragraph_format.first_line_indent = Inches(first_line_indent)
    run = p.add_run(text)
    set_run_font(run, size=size)
    return p


def add_bullet(text, size=12):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_run_font(r, size=size)
    return p


def add_lettered(letter, text, size=12):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(f"{letter}.  {text}")
    set_run_font(run, size=size)
    return p


# ========== COVER PAGE ==========
add_centered(
    "Bangladesh University of Business and Technology",
    size=16,
    bold=True,
    space_after=4,
)
add_centered(
    "Department of Computer Science and Engineering",
    size=13,
    bold=True,
    space_after=18,
)
add_centered("CSE 498A: Capstone Project/Thesis", size=14, bold=True, space_after=24)
add_centered("PROPOSAL", size=18, bold=True, space_after=18)
add_centered("Semester: Fall 2025", size=12, bold=False, space_after=12)
add_centered("Title:", size=12, bold=True, space_after=4)
add_centered(
    "Multi-Object Waste Detection and Explainable Classification Using YOLO and Grad-CAM",
    size=13,
    bold=True,
    space_after=18,
)
add_centered("Submission Date: ________________", size=12, bold=False, space_after=20)

add_centered("TEAM MEMBERS", size=12, bold=True, space_after=8)

table = doc.add_table(rows=6, cols=3)
table.style = "Table Grid"
hdr = table.rows[0].cells
hdr[0].text = "Full ID"
hdr[1].text = "Full Name"
hdr[2].text = "Intake/Section"
for i in range(1, 6):
    for j in range(3):
        table.rows[i].cells[j].text = ""
for row in table.rows:
    for cell in row.cells:
        for p in cell.paragraphs:
            for run in p.runs:
                set_run_font(run, size=11, bold=(row == table.rows[0]))

doc.add_paragraph()
add_centered("SUPERVISOR & COURSE TEACHER APPROVAL", size=12, bold=True, space_after=14)

p = doc.add_paragraph()
run = p.add_run("SUPERVISOR'S SIGNATURE WITH DATE")
set_run_font(run, size=11, bold=True)
p = doc.add_paragraph()
run = p.add_run("________________________________")
set_run_font(run, size=11)
p = doc.add_paragraph()
run = p.add_run("[Supervisor Name]\nAssistant Professor\nDepartment of CSE, BUBT")
set_run_font(run, size=11)

doc.add_paragraph()
p = doc.add_paragraph()
run = p.add_run("COURSE TEACHER'S SIGNATURE WITH DATE")
set_run_font(run, size=11, bold=True)
p = doc.add_paragraph()
run = p.add_run("________________________________")
set_run_font(run, size=11)
p = doc.add_paragraph()
run = p.add_run("[Course Teacher Name]\nAssistant Professor\nDepartment of CSE, BUBT")
set_run_font(run, size=11)

doc.add_page_break()

# ========== 1. PROBLEM STATEMENT ==========
add_heading_left("1. Problem Statement", size=14)

add_body(
    "In real life, a single photo rarely contains only one piece of waste. A bin, a street "
    "corner, or a recycling belt usually shows several items at once—plastic bottles next to "
    "paper, metal cans next to cardboard. Manual counting and sorting of those items is slow, "
    "costly, and hard to scale. Existing deep learning waste systems often classify a whole "
    "image as one class. That approach cannot answer a practical question: how many waste "
    "objects are in this image, and what is each one?"
)

add_body(
    "Object detection models such as YOLO can locate multiple items with bounding boxes, "
    "so the system can count detections and classify each crop. At the same time, black-box "
    "predictions reduce trust. Without Explainable AI (XAI), users cannot see why an object "
    "was labeled plastic instead of glass, or whether the model looked at the object or the "
    "background."
)

add_body(
    "Therefore, this project proposes a multi-object waste analysis system. A user uploads "
    "one image. The system detects every waste item, reports the total count, classifies each "
    "item (cardboard, glass, metal, paper, plastic, trash), and shows Grad-CAM explanations "
    "so decisions are visually understandable. Evaluation will include detection mAP, "
    "counting MAE/exact accuracy, explanation scores, and a RealWaste cross-dataset check. "
    "A web demo will present boxes, labels, counts, and heatmaps on the uploaded photo."
)

# ========== 2. OBJECTIVES ==========
add_heading_left("2. Objectives", size=14)

add_lettered(
    "a",
    "To develop a multi-object waste detection model (YOLO family) that finds each waste "
    "item in an uploaded image using bounding boxes.",
)
add_lettered(
    "b",
    "To count the detected waste objects and report the total number of items in the image.",
)
add_lettered(
    "c",
    "To classify each detected object into waste categories (cardboard, glass, metal, "
    "paper, plastic, trash) using detection labels and/or a CNN classifier on cropped regions.",
)
add_lettered(
    "d",
    "To apply Explainable AI (Grad-CAM) on selected detected objects so users can see which "
    "image regions support each classification, and to score explanations with pointing / "
    "energy-style measures where possible.",
)
add_lettered(
    "e",
    "To evaluate detection (mAP, precision, recall), counting (MAE and exact-count accuracy), "
    "and classification (accuracy, macro-F1, confusion matrix), including a confidence-"
    "threshold ablation for counting.",
)
add_lettered(
    "f",
    "To test cross-dataset generalization on overlapping RealWaste classes (zero-shot / "
    "transfer check) and report the domain-shift gap honestly.",
)
add_lettered(
    "g",
    "To deploy a web interface where a user uploads one waste image and receives: annotated "
    "boxes, waste count, per-object class labels with confidence, and Grad-CAM overlays.",
)

# ========== 3. METHODOLOGY ==========
add_heading_left("3. Methodology", size=14)

add_body(
    "The project will follow a structured Machine Learning Project Workflow, aligned with SDLC:",
    first_line_indent=0,
)

p = doc.add_paragraph()
run = p.add_run("1. Requirement Analysis:")
set_run_font(run, bold=True)
add_bullet(
    "Define requirements: multi-object detection + waste counting + per-object classification + Grad-CAM explanation."
)
add_bullet(
    "Identify metrics: mAP, Precision, Recall (detection); MAE and exact-count accuracy "
    "(counting); Accuracy, Macro-F1, Confusion Matrix (classification); Grad-CAM visuals plus "
    "pointing/energy scores (XAI); optional RealWaste cross-dataset accuracy."
)
add_bullet(
    "Define output contract: boxes on image, total count, class per object, confidence, optional heatmap."
)

p = doc.add_paragraph()
run = p.add_run("2. Dataset Collection:")
set_run_font(run, bold=True)
add_bullet(
    "Use public waste datasets suitable for detection/classification (e.g., TrashNet for classification crops; detection-ready sets such as WaRP/TACO/annotated waste images where available)."
)
add_bullet(
    "If needed, convert or annotate images with bounding boxes for six classes: cardboard, glass, metal, paper, plastic, trash."
)
add_bullet(
    "Split data into train / validation / test with a fixed, documented protocol."
)
add_bullet(
    "Apply resizing, normalization, and augmentation (mosaic/mixup/flip/rotation as supported by the detector)."
)

p = doc.add_paragraph()
run = p.add_run("3. System Design:")
set_run_font(run, bold=True)
add_bullet(
    "Detection module: YOLOv8/YOLOv11 (or similar) to locate all waste objects in one image."
)
add_bullet(
    "Counting module: number of waste items = number of valid detections above a confidence threshold."
)
add_bullet(
    "Classification module: use YOLO class labels directly, or refine each crop with a CNN (MobileNetV2 / EfficientNet-B0 / ResNet50)."
)
add_bullet(
    "Explainable AI module: Grad-CAM on the classifier (or on cropped detections) for selected objects."
)
add_bullet(
    "End-to-end workflow: Upload Image -> Detect Objects -> Count -> Classify Each -> Grad-CAM -> Show Result."
)

p = doc.add_paragraph()
run = p.add_run("4. Development:")
set_run_font(run, bold=True)
add_bullet("Implement in Python with PyTorch / Ultralytics YOLO and torchvision.")
add_bullet("Use pytorch-grad-cam (or equivalent) for heatmap generation on crops.")
add_bullet("Train on GPU (Google Colab, Kaggle, or local CUDA).")
add_bullet("Build a Streamlit/Gradio app for upload-and-analyze interaction.")

p = doc.add_paragraph()
run = p.add_run("5. Testing & Evaluation:")
set_run_font(run, bold=True)
add_bullet("Test detection quality (mAP, missed objects, false boxes) on held-out images.")
add_bullet("Test classification quality per detected object and overall class confusion.")
add_bullet(
    "Verify counting with MAE and exact-count accuracy; ablate confidence threshold "
    "(e.g., 0.15 / 0.25 / 0.35 / 0.50)."
)
add_bullet(
    "Inspect Grad-CAM maps and compute pointing/energy-style explanation scores on detected crops."
)
add_bullet(
    "Run a RealWaste overlapping-class check to measure domain shift beyond TrashNet-style data."
)

p = doc.add_paragraph()
run = p.add_run("6. Deployment & Maintenance:")
set_run_font(run, bold=True)
add_bullet(
    "Deploy a demo page: user uploads an image and sees boxes, count, labels, confidence, and Grad-CAM."
)
add_bullet("Tune confidence threshold and NMS to reduce duplicate counts.")
add_bullet("Document limitations (overlap, tiny objects, poor lighting) and maintenance notes.")

# Embed figures
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(12)
run = p.add_run()
run.add_picture(
    r"d:\Paper\Assets\Figure1_Workflow_Diagram.png",
    width=Inches(6.3),
)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(10)
run = p.add_run(
    "Figure 1: Workflow Diagram — Multi-Object Waste Detection & Explainable Classification"
)
set_run_font(run, size=11, bold=True)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(8)
run = p.add_run()
run.add_picture(
    r"d:\Paper\Assets\Figure2_SDLC_Diagram.png",
    width=Inches(4.6),
)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(10)
run = p.add_run("Figure 2: SDLC Process Diagram")
set_run_font(run, size=11, bold=True)

p = doc.add_paragraph()
run = p.add_run("How the system works (user view): ")
set_run_font(run, bold=True)
run = p.add_run(
    "The user uploads one photo. YOLO draws a box around every waste item it finds. "
    "The system counts those boxes and shows the total. Each box gets a class label "
    "(for example Plastic or Paper) with a confidence score. For selected objects, "
    "Grad-CAM shows a heatmap explaining the decision. The final screen shows the "
    "annotated image plus the count and class list."
)
set_run_font(run)

p = doc.add_paragraph()
run = p.add_run("Scope note: ")
set_run_font(run, bold=True)
run = p.add_run(
    "The main focus is multi-object detection, counting, classification, scored Grad-CAM, "
    "and a web demo, plus a RealWaste overlapping-class generalization check. Full industrial "
    "conveyor deployment, mobile quantization, and federated learning remain optional future work."
)
set_run_font(run)

# ========== 4. EXPECTED OUTCOMES ==========
add_heading_left("4. Expected Outcomes", size=14)

p = doc.add_paragraph()
run = p.add_run("1. Detection & Counting Outcome")
set_run_font(run, bold=True, size=12)

add_bullet(
    "A trained detector that finds multiple waste items in one image using bounding boxes."
)
add_bullet(
    "Automatic waste count = number of detected objects above the confidence threshold."
)
add_bullet(
    "Counting metrics reported: MAE and exact-count accuracy, with threshold ablation."
)
add_bullet(
    "Annotated output image with boxes around each detected waste item."
)

p = doc.add_paragraph()
run = p.add_run("2. Classification Outcome")
set_run_font(run, bold=True, size=12)

add_bullet(
    "Each detected object labeled as cardboard, glass, metal, paper, plastic, or trash."
)
add_bullet(
    "Per-object confidence scores and a summary list of classes present in the image."
)
add_bullet(
    "Reported accuracy / macro-F1 and confusion analysis for classification quality."
)
add_bullet(
    "Cross-dataset result on overlapping RealWaste classes to show real-world difficulty."
)

p = doc.add_paragraph()
run = p.add_run("3. Explainable AI & Demo Outcome")
set_run_font(run, bold=True, size=12)

add_bullet(
    "Grad-CAM heatmaps for selected detections to show why a class was predicted."
)
add_bullet(
    "Scored explanations (pointing / energy-style metrics) in addition to visual heatmaps."
)
add_bullet(
    "A web demo where upload → detect → count → classify → explain happens in one flow."
)
add_bullet(
    "A project report with method, metrics, screenshots, limitations, and future work."
)

# ========== 5. COMPLEX ENGINEERING PROBLEM MAPPING ==========
add_heading_left("5. Complex Engineering Problem Mapping", size=14)

p = doc.add_paragraph()
run = p.add_run("Mapping with Knowledge Profile (WK):")
set_run_font(run, bold=True, size=12)

add_bullet(
    "WK1 (Natural Sciences): Environmental context of waste management and recycling."
)
add_bullet(
    "WK2 (Mathematics): Loss functions, IoU/mAP, optimization, and evaluation formulas."
)
add_bullet(
    "WK3 (Engineering Fundamentals): GPU computing, efficient inference pipelines, system performance."
)
add_bullet(
    "WK4 (Specialist Knowledge): Object detection (YOLO), CNNs, transfer learning, Grad-CAM / XAI."
)
add_bullet(
    "WK5 (Engineering Design): End-to-end pipeline design from upload to annotated multi-object output."
)
add_bullet(
    "WK6 (Engineering Practice): Training protocol, threshold tuning, NMS, validation, and reporting."
)
add_bullet(
    "WK7 (Comprehension): Societal impact—trustworthy AI for sorting support and reduced manual burden."
)
add_bullet(
    "WK8 (Research Literature): Prior waste detection/classification and explainability studies guide design."
)

p = doc.add_paragraph()
run = p.add_run("Mapping with Complex Engineering Problems (WP):")
set_run_font(run, bold=True, size=12)

add_bullet(
    "WP1 (Depth of knowledge required): Needs deep knowledge of detection, classification, and XAI."
)
add_bullet(
    "WP2 (Range of conflicting requirements): Balance detection recall vs false counts, speed vs accuracy, and explanation clarity."
)
add_bullet(
    "WP3 (Depth of analysis required): Analyze missed objects, duplicate boxes, class confusions, and heatmap quality."
)
add_bullet(
    "WP4 (Familiarity of issues): Single-object waste classification is common; multi-object count + XAI in one demo is less standard."
)
add_bullet(
    "WP5 (Extent of applicable codes): Ethical AI use, honest metrics, and responsible dataset handling."
)
add_bullet(
    "WP6 (Extent of stakeholder involvement): End users, recyclers, and researchers need count + class + trust."
)
add_bullet(
    "WP7 (Interdependence): Detection quality directly affects counting, classification, and explanation usefulness."
)

p = doc.add_paragraph()
run = p.add_run("Mapping with Complex Engineering Activities (EA):")
set_run_font(run, bold=True, size=12)

add_bullet(
    "EA1 (Range of resources): GPUs/Colab, annotated waste datasets, YOLO/PyTorch, Grad-CAM tools, web UI."
)
add_bullet(
    "EA2 (Level of interactions): Detector, counter, classifier, XAI module, and UI must stay consistent."
)
add_bullet(
    "EA3 (Innovation): Integrates multi-object detection, automatic counting, classification, and Grad-CAM in one usable system."
)
add_bullet(
    "EA4 (Consequences to society and the environment): Supports smarter sorting awareness and more transparent AI decisions."
)
add_bullet(
    "EA5 (Familiarity of issues): Extends image classification into practical multi-item scene analysis with explanations."
)

# ========== REFERENCES ==========
add_heading_left("References", size=14)

refs = [
    "G. Thung and M. Yang, TrashNet, 2016. [Online]. Available: https://github.com/garythung/trashnet",
    'S. Single, S. Iranmanesh, and R. Raad, "RealWaste: A novel real-life data set for landfill waste classification using deep learning," Information, vol. 14, no. 12, Art. 633, 2023.',
    'D. A. Yudin et al., "Hierarchical waste detection with weakly supervised segmentation in images from recycling plants," Engineering Applications of Artificial Intelligence, vol. 128, 107542, 2024.',
    'B. Kunwar, "DWaste: Greener AI for Waste Sorting using Mobile and Edge Devices," arXiv:2510.18513, 2025.',
    'R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in Proc. IEEE ICCV, 2017.',
    'M. N. Akhtar, J. Ahmad, and M. Rizwan, "Explainable deep transfer learning for automated waste classification: A comparative study using Grad-CAM," Annual Methodological Archive Research Review, vol. 4, no. 6, pp. 308-326, 2026.',
    'F. Y. Manik et al., "Explainable CNN-based multiclass household waste classification using Grad-CAM for smart waste management," IJACSA, vol. 17, no. 1, 2026.',
    'F. Fotovvatikhah et al., "A systematic review of AI-based techniques for automated waste classification," Sensors, vol. 25, no. 10, Art. 3181, 2025.',
    "Ultralytics, YOLOv8/YOLO11 Documentation. [Online]. Available: https://docs.ultralytics.com",
    'M. Echchidmi and A. Bouayad, "Compact waste image classification with multi-student CNNs and edge-oriented model selection," Frontiers in Artificial Intelligence, vol. 9, Art. 1804734, 2026.',
]

for i, ref in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.first_line_indent = Inches(-0.25)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(f"{i}. {ref}")
    set_run_font(run, size=11)

out = r"d:\Paper\CSE498_Project_Proposal_Explainable_AI_Waste_Classification.docx"
doc.save(out)
print("Saved:", out)
