"""Build SRM Project Review-0 Presentation from Major_Zeroth_Review.pptx template.

Adheres strictly to:
- SRM template design: SRM logo, red footer bar, slide numbers, fonts and colours.
- Exactly 10 slides following the 'Flow of Presentation'.
- Native vector tables and flow diagrams.
- Speaker notes on every content slide with presenter allocation (~40-60s each).
- 6 panel Q&As in the Slide 10 speaker notes.
"""
from pathlib import Path
import os
import pptx
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

# Core SRM Brand Palette
SRM_BLUE = RGBColor(0x00, 0x70, 0xC0)    # Title and student names
SRM_RED = RGBColor(0xC0, 0x00, 0x00)     # Main title highlight & supervisor
DARK_GRAY = RGBColor(0x33, 0x33, 0x33)   # Body text
MUTED_GRAY = RGBColor(0x66, 0x66, 0x66)  # Footnotes & subtitles
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_BG = RGBColor(0xF4, 0xF6, 0xF9)
BORDER_GRAY = RGBColor(0xCB, 0xD5, 0xE1)

TEMPLATE_PATH = "Major_Zeroth_Review.pptx"
OUTPUT_PATH = "Project_Review_0_NeuroVox.pptx"


def set_slide_number(slide, num_str: str):
    """Add or update white slide number in red footer bar at bottom right."""
    # Check if a slide number shape already exists
    for s in slide.shapes:
        if "Slide Number" in s.name or (s.left > Inches(8.5) and s.top > Inches(6.8)):
            s.text_frame.text = num_str
            for p in s.text_frame.paragraphs:
                p.alignment = PP_ALIGN.RIGHT
                for r in p.runs:
                    r.font.size = Pt(12)
                    r.font.bold = True
                    r.font.color.rgb = WHITE
            return s

    # Otherwise create slide number text box
    tb = slide.shapes.add_textbox(Inches(9.20), Inches(7.13), Inches(0.60), Inches(0.32))
    tf = tb.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.text = num_str
    p.alignment = PP_ALIGN.RIGHT
    if p.runs:
        p.runs[0].font.size = Pt(12)
        p.runs[0].font.bold = True
        p.runs[0].font.color.rgb = WHITE
    return tb


def add_slide_header(slide, title_text: str, subtitle_text: str = None):
    """Add standard section header to a content slide."""
    tb = slide.shapes.add_textbox(Inches(0.40), Inches(0.28), Inches(6.80), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p_title = tf.paragraphs[0]
    p_title.text = title_text
    p_title.font.size = Pt(26)
    p_title.font.bold = True
    p_title.font.color.rgb = SRM_BLUE

    if subtitle_text:
        p_sub = tf.add_paragraph()
        p_sub.text = subtitle_text
        p_sub.font.size = Pt(13)
        p_sub.font.bold = True
        p_sub.font.color.rgb = DARK_GRAY


def add_footnote(slide, text: str):
    """Add small citation footnote at bottom left of content area."""
    tb = slide.shapes.add_textbox(Inches(0.45), Inches(6.82), Inches(8.50), Inches(0.25))
    tf = tb.text_frame
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(9.5)
    p.font.italic = True
    p.font.color.rgb = MUTED_GRAY


def build_presentation():
    prs = pptx.Presentation(TEMPLATE_PATH)
    layout8 = prs.slide_layouts[8]

    # Ensure presentation has exactly 10 slides
    while len(prs.slides) < 10:
        prs.slides.add_slide(layout8)
    while len(prs.slides) > 10:
        rId = prs.slides._sldIdLst[-1].rId
        prs.part.drop_rel(rId)
        del prs.slides._sldIdLst[-1]

    # =========================================================================
    # SLIDE 1: Title Slide
    # =========================================================================
    slide1 = prs.slides[0]
    # Keep TextBox 3 from template
    tb1 = slide1.shapes[0]
    tf1 = tb1.text_frame
    tf1.clear()

    p0 = tf1.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    r0 = p0.add_run()
    r0.text = "Project Review-0"
    r0.font.size = Pt(28)
    r0.font.bold = True
    r0.font.color.rgb = SRM_BLUE

    p1 = tf1.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    p1.text = ""

    p2 = tf1.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = "On"
    r2.font.size = Pt(18)
    r2.font.bold = True
    r2.font.italic = True
    r2.font.color.rgb = DARK_GRAY

    p3 = tf1.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    p3.text = ""

    p4 = tf1.add_paragraph()
    p4.alignment = PP_ALIGN.CENTER
    r4 = p4.add_run()
    r4.text = "Time-Aware Explainable Machine Learning for Predicting Motor Symptom Progression in Early Parkinson's Disease Using Voice Biomarkers"
    r4.font.size = Pt(20)
    r4.font.bold = True
    r4.font.color.rgb = SRM_RED

    p5 = tf1.add_paragraph()
    p5.alignment = PP_ALIGN.CENTER
    p5.text = ""

    p6 = tf1.add_paragraph()
    p6.alignment = PP_ALIGN.CENTER
    r6 = p6.add_run()
    r6.text = "by"
    r6.font.size = Pt(14)
    r6.font.italic = True
    r6.font.color.rgb = DARK_GRAY

    # Students on clean lines
    p7 = tf1.add_paragraph()
    p7.alignment = PP_ALIGN.CENTER
    r7_1 = p7.add_run()
    r7_1.text = "GVS Keerthana "
    r7_1.font.size = Pt(14)
    r7_1.font.bold = True
    r7_1.font.color.rgb = SRM_BLUE
    r7_2 = p7.add_run()
    r7_2.text = "(RA2311004010373)      "
    r7_2.font.size = Pt(14)
    r7_2.font.bold = True
    r7_2.font.color.rgb = DARK_GRAY
    r7_3 = p7.add_run()
    r7_3.text = "K Yash Karthik "
    r7_3.font.size = Pt(14)
    r7_3.font.bold = True
    r7_3.font.color.rgb = SRM_BLUE
    r7_4 = p7.add_run()
    r7_4.text = "(RA2311004010386)"
    r7_4.font.size = Pt(14)
    r7_4.font.bold = True
    r7_4.font.color.rgb = DARK_GRAY

    p8 = tf1.add_paragraph()
    p8.alignment = PP_ALIGN.CENTER
    r8_1 = p8.add_run()
    r8_1.text = "P Bala Pramod "
    r8_1.font.size = Pt(14)
    r8_1.font.bold = True
    r8_1.font.color.rgb = SRM_BLUE
    r8_2 = p8.add_run()
    r8_2.text = "(RA2311004010403)"
    r8_2.font.size = Pt(14)
    r8_2.font.bold = True
    r8_2.font.color.rgb = DARK_GRAY

    p9 = tf1.add_paragraph()
    p9.alignment = PP_ALIGN.CENTER
    p9.text = ""

    p10 = tf1.add_paragraph()
    p10.alignment = PP_ALIGN.CENTER
    r10 = p10.add_run()
    r10.text = "Supervisor Name & Designation"
    r10.font.size = Pt(13)
    r10.font.italic = True
    r10.font.color.rgb = DARK_GRAY

    p11 = tf1.add_paragraph()
    p11.alignment = PP_ALIGN.CENTER
    r11 = p11.add_run()
    r11.text = "Dr. R. Srinath"
    r11.font.size = Pt(17)
    r11.font.bold = True
    r11.font.color.rgb = SRM_RED

    p12 = tf1.add_paragraph()
    p12.alignment = PP_ALIGN.CENTER
    r12 = p12.add_run()
    r12.text = "Assistant Professor, Department of ECE"
    r12.font.size = Pt(13.5)
    r12.font.color.rgb = DARK_GRAY

    slide1.notes_slide.notes_text_frame.text = (
        "Presenter: GVS Keerthana. Good morning respected committee members, panel chair, and faculty. "
        "We are here to present our Major Project Review-0 on the project titled: "
        "'Time-Aware Explainable Machine Learning for Predicting Motor Symptom Progression in Early Parkinson's Disease Using Voice Biomarkers'. "
        "The project team consists of GVS Keerthana, K Yash Karthik, and P Bala Pramod from the Department of Electronics and Communication Engineering, "
        "under the guidance of our supervisor, Dr. R. Srinath, Assistant Professor in the Department of ECE."
    )

    # =========================================================================
    # SLIDE 2: Flow of Presentation
    # =========================================================================
    slide2 = prs.slides[1]
    set_slide_number(slide2, "2")
    slide2.notes_slide.notes_text_frame.text = (
        "Presenter: GVS Keerthana. The structure of our presentation strictly follows the Department Review-0 guidelines. "
        "We will cover six key topics: First, an Introduction to Parkinson's disease and voice impairment; second, Domain Background and Motivation; "
        "third, the formal Problem Statement; fourth, the Project Objectives; fifth, Novelty and comparison with prior work; "
        "and finally, Technical Feasibility and Justification of the Title. I will now present the Introduction."
    )

    # =========================================================================
    # =========================================================================
    # SLIDE 3: Introduction
    # =========================================================================
    slide3 = prs.slides[2]
    for s in list(slide3.shapes):
        sp_elem = s._element
        sp_elem.getparent().remove(sp_elem)

    set_slide_number(slide3, "3")
    add_slide_header(slide3, "Introduction")

    # Content bullets
    tb3 = slide3.shapes.add_textbox(Inches(0.45), Inches(1.18), Inches(9.10), Inches(1.95))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    tf3.margin_left = tf3.margin_top = tf3.margin_right = tf3.margin_bottom = 0

    bullets_s3 = [
        ("Parkinson's Disease (PD): ", "Progressive neurodegenerative movement disorder (rest tremor, rigidity, bradykinesia); clinically tracked via the MDS-UPDRS Part III motor score (0–108) requiring infrequent hospital visits [1]."),
        ("Early Acoustic Manifestations: ", "Subclinical laryngeal rigidity and hypophonia impair vocal fold vibration in over 90% of early-stage patients, producing non-invasively detectable vocal perturbation biomarkers."),
        ("Time-Aware ML & Explainability: ", "Machine learning maps longitudinal voice patterns to continuous motor progression; transparent feature attributions are essential for clinical trust and verification."),
    ]
    for idx, (b_bold, b_text) in enumerate(bullets_s3):
        p = tf3.paragraphs[0] if idx == 0 else tf3.add_paragraph()
        p.space_after = Pt(4)
        p.level = 0
        r_bullet = p.add_run()
        r_bullet.text = "• "
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = SRM_BLUE
        r_bold = p.add_run()
        r_bold.text = b_bold
        r_bold.font.bold = True
        r_bold.font.size = Pt(13)
        r_bold.font.color.rgb = DARK_GRAY
        r_norm = p.add_run()
        r_norm.text = b_text
        r_norm.font.size = Pt(13)
        r_norm.font.color.rgb = DARK_GRAY

    # Illustrative Graphic: Vocal Tract -> Microphone/IoT -> Waveform/Spectrogram -> AI Progression Curve
    img3_path = "assets/intro_illustration.jpg"
    if os.path.exists(img3_path):
        slide3.shapes.add_picture(img3_path, Inches(0.45), Inches(3.20), width=Inches(9.10), height=Inches(3.55))

    add_footnote(slide3, "[1] Postuma et al., 'MDS clinical diagnostic criteria for Parkinson's disease', Movement Disorders, 2015.")
    slide3.notes_slide.notes_text_frame.text = (
        "Presenter: GVS Keerthana. (~50s) Parkinson's disease is the second most common neurodegenerative disorder globally, "
        "characterized by tremor, muscle rigidity, and bradykinesia. In clinical practice, disease progression is tracked using the motor part "
        "of the Movement Disorder Society Unified Parkinson's Disease Rating Scale. However, clinical examinations are infrequent, require physical hospital travel, "
        "and suffer from inter-rater subjectivity. Interestingly, vocal impairment emerges very early: laryngeal muscle rigidity impairs vocal fold vibration "
        "in over 90% of early-stage patients. By extracting acoustic perturbation biomarkers from sustained phonations, machine learning can remotely monitor motor severity, "
        "provided that predictions are paired with transparent explainability. As illustrated in the bottom diagram, our framework captures sustained vocal /a/ phonations, "
        "extracts canonical perturbation biomarkers, models progression continuously across time, and presents neurologists with explainable SHAP drivers."
    )

    # =========================================================================
    # SLIDE 4: Domain Background and Motivation (Slide A: Background)
    # =========================================================================
    slide4 = prs.slides[3]
    for s in list(slide4.shapes):
        sp_elem = s._element
        sp_elem.getparent().remove(sp_elem)

    set_slide_number(slide4, "4")
    add_slide_header(slide4, "Domain Background and Motivation", "Domain Background: Pathology, Acoustic Biomarkers & Public Cohorts")

    # Top bullets
    tb4_top = slide4.shapes.add_textbox(Inches(0.45), Inches(1.10), Inches(9.10), Inches(1.30))
    tf4_top = tb4_top.text_frame
    tf4_top.word_wrap = True
    tf4_top.margin_left = tf4_top.margin_top = tf4_top.margin_right = tf4_top.margin_bottom = 0

    bullets_s4 = [
        ("Pathophysiology of Parkinsonian Dysarthria: ", "Basal ganglia degeneration impairs vocal fold adduction velocity and respiratory drive, causing incomplete glottic closure, pitch instability (jitter), loudness variations (shimmer), and turbulent air leakage (reduced HNR)."),
        ("Public Benchmark Datasets: ", "UCI Telemonitoring (#189; 42 early-PD patients, 5,875 phonations, 6-month trial) with longitudinal motor_UPDRS [2]; UCI Screening (#174; 195 recordings, 32 parsed subjects) [3]."),
    ]
    for idx, (b_bold, b_text) in enumerate(bullets_s4):
        p = tf4_top.paragraphs[0] if idx == 0 else tf4_top.add_paragraph()
        p.space_after = Pt(3)
        p.level = 0
        r_bullet = p.add_run()
        r_bullet.text = "• "
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = SRM_BLUE
        r_bold = p.add_run()
        r_bold.text = b_bold
        r_bold.font.bold = True
        r_bold.font.size = Pt(11.5)
        r_bold.font.color.rgb = DARK_GRAY
        r_norm = p.add_run()
        r_norm.text = b_text
        r_norm.font.size = Pt(11.5)
        r_norm.font.color.rgb = DARK_GRAY

    # Illustrative Graphic: Comparative Laryngoscopic Diagrams + Waveforms of Jitter, Shimmer, HNR
    img4_path = "assets/slide4_biomarker_mechanics.jpg"
    if os.path.exists(img4_path):
        slide4.shapes.add_picture(img4_path, Inches(0.45), Inches(2.48), width=Inches(9.10), height=Inches(4.30))

    add_footnote(slide4, "[2] Tsanas et al., IEEE Trans. Biomed. Eng., 2010. [3] Little et al., IEEE Trans. Biomed. Eng., 2009.")
    slide4.notes_slide.notes_text_frame.text = (
        "Presenter: GVS Keerthana. (~50s) Delving deeper into domain background, Parkinsonian dysarthria stems from impaired vocal cord adduction velocity "
        "and subglottic pressure control. As illustrated in the clinical comparison diagram below, healthy phonation exhibits firm, symmetrical vocal fold closure. "
        "In contrast, Parkinsonian patients suffer from vocal fold bowing and rigidity, creating an incomplete glottic gap through which turbulent air escapes. "
        "This physical pathology translates directly into the three acoustic metrics shown on the right: Jitter, measuring cycle-to-cycle frequency variations (T1, T2, T3); "
        "Shimmer, capturing amplitude variations (A1, A2, A3); and reduced Harmonics-to-Noise Ratio due to turbulent noise floor elevation. "
        "In our research, we benchmark against canonical literature cohorts: the longitudinal UCI Parkinsons Telemonitoring dataset containing nearly six thousand phonations across forty-two early-stage patients, and the UCI cross-sectional screening dataset."
    )

    # =========================================================================
    # SLIDE 5: Domain Background and Motivation (Slide B: Motivation)
    # =========================================================================
    slide5 = prs.slides[4]
    for s in list(slide5.shapes):
        sp_elem = s._element
        sp_elem.getparent().remove(sp_elem)

    set_slide_number(slide5, "5")
    add_slide_header(slide5, "Domain Background and Motivation", "Motivation: Remote Telemonitoring, Literature Gaps & ECE Dimension")

    # Top bullets
    tb5_top = slide5.shapes.add_textbox(Inches(0.45), Inches(1.18), Inches(9.10), Inches(1.75))
    tf5_top = tb5_top.text_frame
    tf5_top.word_wrap = True
    tf5_top.margin_left = tf5_top.margin_top = tf5_top.margin_right = tf5_top.margin_bottom = 0

    bullets_s5 = [
        ("Infrequent In-Person Monitoring: ", "Hospital clinic visits occur only every 3–6 months. Daily motor fluctuations, medication wear-off, and rapid symptom deterioration between visits go completely unmonitored."),
        ("ECE & Embedded Telehealth Dimension: ", "Bridges acoustic digital signal processing (glottal cycle tracking, Praat algorithms) with edge hardware (Raspberry Pi 4/5, USB condenser mic) for ambient remote telemonitoring."),
        ("Critical Literature Gap (Subject-Leakage Flaw): ", "Many published voice AI papers randomly split recordings, placing the same speaker in both train and test sets (memorizing vocal anatomy; inflating accuracy >93%). Under strict subject-wise validation, static models drop toward chance (~56% balanced accuracy)."),
    ]
    for idx, (b_bold, b_text) in enumerate(bullets_s5):
        p = tf5_top.paragraphs[0] if idx == 0 else tf5_top.add_paragraph()
        p.space_after = Pt(4)
        p.level = 0
        r_bullet = p.add_run()
        r_bullet.text = "• "
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = SRM_BLUE
        r_bold = p.add_run()
        r_bold.text = b_bold
        r_bold.font.bold = True
        r_bold.font.size = Pt(11.5)
        r_bold.font.color.rgb = DARK_GRAY
        r_norm = p.add_run()
        r_norm.text = b_text
        r_norm.font.size = Pt(11.5)
        r_norm.font.color.rgb = DARK_GRAY

    # Illustrative Graphic: Random Split Data Leakage Flaw vs Proposed Subject-Wise GroupKFold
    img5_path = "assets/subject_leakage_concept.png"
    if os.path.exists(img5_path):
        slide5.shapes.add_picture(img5_path, Inches(0.45), Inches(3.00), width=Inches(9.10), height=Inches(3.75))

    slide5.notes_slide.notes_text_frame.text = (
        "Presenter: K Yash Karthik. (~55s) Thank you, Keerthana. The clinical motivation for our work is the infrequency of in-person clinic visits: "
        "routine exams occur only every three to six months, leaving rapid motor fluctuations completely unmonitored. "
        "From an ECE perspective, this bridges digital acoustic signal processing with low-power embedded computing on devices like the Raspberry Pi. "
        "Crucially, our literature review of over 30 post-2022 papers revealed a widespread flaw in published voice AI literature—recently audited by Kapoor & Narayanan (Cell Patterns, 2023) and Arroyo-Gálvez (2023)—illustrated in the diagram below. "
        "In Panel A, conventional random splits scatter multiple recordings of the same patient across both training and test sets. "
        "The machine learning model easily memorizes the speaker's vocal tract geometry and fundamental frequency, yielding artificially inflated accuracies exceeding ninety-three percent. "
        "In Panel B, we demonstrate our proposed 5-fold Subject-Wise GroupKFold protocol: test patients are completely held out from training. "
        "When static screening models are evaluated with zero leakage on unseen speakers, performance drops sharply toward chance level (56.1%), "
        "proving that static voice models cannot generalize without longitudinal baseline calibration."
    )

    # =========================================================================
    # SLIDE 6: Problem Statement
    # =========================================================================
    slide6 = prs.slides[5]
    for s in list(slide6.shapes):
        sp_elem = s._element
        sp_elem.getparent().remove(sp_elem)

    set_slide_number(slide6, "6")
    add_slide_header(slide6, "Problem Statement", "Formal Mathematical Formulation, Methodological Gaps & System Architecture")

    # Formal statement text box
    tb_stmt = slide6.shapes.add_textbox(Inches(0.45), Inches(1.10), Inches(9.10), Inches(0.90))
    tf_stmt = tb_stmt.text_frame
    tf_stmt.word_wrap = True
    tf_stmt.margin_left = tf_stmt.margin_top = tf_stmt.margin_right = tf_stmt.margin_bottom = 0

    p_s1 = tf_stmt.paragraphs[0]
    r_s1_b = p_s1.add_run()
    r_s1_b.text = "Formal Problem Statement: "
    r_s1_b.font.bold = True
    r_s1_b.font.size = Pt(12)
    r_s1_b.font.color.rgb = SRM_BLUE
    r_s1_t = p_s1.add_run()
    r_s1_t.text = "Given an unseen patient's historical sustained phonations up to continuous time t (H_t = {(τ_j, x_j)}), accurately estimate current motor symptom severity (motor_UPDRS_t) and forecast future progression over horizon H (t + 28 days), accompanied by distribution-free prediction uncertainty and local biomarker explainability."
    r_s1_t.font.size = Pt(11)
    r_s1_t.font.color.rgb = DARK_GRAY

    # 4 Gaps text
    tb6_gaps = slide6.shapes.add_textbox(Inches(0.45), Inches(2.05), Inches(9.10), Inches(0.95))
    tf6_gaps = tb6_gaps.text_frame
    tf6_gaps.word_wrap = True
    tf6_gaps.margin_left = tf6_gaps.margin_top = tf6_gaps.margin_right = tf6_gaps.margin_bottom = 0

    gaps = [
        ("1. Static Models Ignore Time: ", "Single phonations fail to model patient baseline offsets and progression rates.   "),
        ("2. Random Split Leakage: ", "Naive splits cause optimistic reporting; true clinical utility requires leave-subjects-out CV. "),
        ("3. Uncalibrated Black-Box: ", "Lack of distribution-free prediction intervals and transparent local SHAP attributions.   "),
        ("4. Hardware Domain Shift: ", "Microphone response and ambient noise alter perturbation metrics, confounding predictions."),
    ]
    p_g1 = tf6_gaps.paragraphs[0]
    for idx, (g_bold, g_text) in enumerate(gaps):
        if idx == 2:
            p_g1 = tf6_gaps.add_paragraph()
        r_bullet = p_g1.add_run()
        r_bullet.text = "• "
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = SRM_RED
        r_b = p_g1.add_run()
        r_b.text = g_bold
        r_b.font.bold = True
        r_b.font.size = Pt(10.5)
        r_b.font.color.rgb = DARK_GRAY
        r_t = p_g1.add_run()
        r_t.text = g_text
        r_t.font.size = Pt(10.5)
        r_t.font.color.rgb = DARK_GRAY

    # Illustrative Graphic: Longitudinal Patient Phonation Trajectory + 28d Forecast Conformal Cone + SHAP Waterfall
    img6_path = "assets/longitudinal_progression_concept.png"
    if os.path.exists(img6_path):
        slide6.shapes.add_picture(img6_path, Inches(0.45), Inches(3.18), width=Inches(9.10), height=Inches(3.58))

    slide6.notes_slide.notes_text_frame.text = (
        "Presenter: K Yash Karthik. (~50s) Our formal problem statement is defined as follows: given a series of historical sustained phonations from an unseen patient up to time t, "
        "accurately estimate current motor UPDRS severity and forecast progression over a 28-day horizon, accompanied by distribution-free uncertainty intervals and local biomarker attributions. "
        "We address four core gaps: static models that ignore temporal baseline trends; data leakage from random train-test splits; black-box predictions lacking clinical interpretability; "
        "and acoustic distortion caused by commodity microphone hardware. As illustrated in the figure below, Panel A displays a patient's six-month monitoring trajectory. "
        "We establish a baseline reference window during the first seven days, compute strictly causal online rate-of-change slopes and rolling averages, "
        "and generate nowcasts alongside a 28-day forward forecast surrounded by a ninety-percent conformal prediction cone. "
        "Panel B decomposes the prediction using Tree SHAP, showing the exact physiological vocal drivers behind the output."
    )

    # SLIDE 7: Objective
    # =========================================================================
    slide7 = prs.slides[6]
    for s in list(slide7.shapes):
        sp_elem = s._element
        sp_elem.getparent().remove(sp_elem)

    set_slide_number(slide7, "7")
    add_slide_header(slide7, "Objective", "Primary Project Aim and Specific Measurable Engineering Deliverables")

    tb7 = slide7.shapes.add_textbox(Inches(0.45), Inches(1.25), Inches(9.10), Inches(5.50))
    tf7 = tb7.text_frame
    tf7.word_wrap = True
    tf7.margin_left = tf7.margin_top = tf7.margin_right = tf7.margin_bottom = 0

    # Main Aim
    p_main = tf7.paragraphs[0]
    p_main.space_after = Pt(12)
    r_mb = p_main.add_run()
    r_mb.text = "Primary Objective: "
    r_mb.font.bold = True
    r_mb.font.size = Pt(14)
    r_mb.font.color.rgb = SRM_BLUE
    r_mt = p_main.add_run()
    r_mt.text = "To design, validate, and interpret a strictly causal, time-aware machine learning framework for predicting longitudinal motor symptom progression in early Parkinson's disease from non-invasive voice biomarkers, evaluated strictly on unseen subjects."
    r_mt.font.size = Pt(13.5)
    r_mt.font.color.rgb = DARK_GRAY

    # 5 Specific Objectives framed as targets
    spec_objs = [
        ("1. Leak-Free Causal Feature Engine: ", "Construct a strictly causal time-aware feature processing pipeline extracting lag-k values, rolling 7-day and 14-day statistics, intra-subject baseline deviations (Δ_base), and cumulative rate-of-change slopes (β_sofar) with zero future look-ahead."),
        ("2. Multi-Model Clinical Benchmarking: ", "Benchmark machine learning regressors (Quantile LightGBM, Random Forest, Ridge) against clinical baselines (training mean, persistence ceiling, per-subject linear trend, and linear mixed-effects) under 5-fold Subject-Wise and Temporal Forward-Chaining CV."),
        ("3. Dual-Perspective Clinical Explainability: ", "Explain model predictions by decomposing Tree SHAP attributions across both physiological acoustic biomarker families (glottal turbulence, pitch period entropy) and temporal representation types (slopes, baselines, lags)."),
        ("4. Calibrated Uncertainty Intervals: ", "Construct distribution-free, subject-grouped conformal prediction intervals targeting nominal 90% empirical coverage on held-out subject cohorts to quantify prediction reliability."),
        ("5. Prototype Edge Telemonitoring Application: ", "Implement an interactive Streamlit research application featuring automated pre-inference audio quality gating, longitudinal CUSUM changepoint surveillance, and edge compilation support for a Raspberry Pi 4/5 single-board computer."),
    ]
    for b_bold, b_text in spec_objs:
        p = tf7.add_paragraph()
        p.space_after = Pt(10)
        p.level = 0
        r_bullet = p.add_run()
        r_bullet.text = "• "
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = SRM_RED
        r_bold = p.add_run()
        r_bold.text = b_bold
        r_bold.font.bold = True
        r_bold.font.size = Pt(13)
        r_bold.font.color.rgb = DARK_GRAY
        r_norm = p.add_run()
        r_norm.text = b_text
        r_norm.font.size = Pt(13)
        r_norm.font.color.rgb = DARK_GRAY

    slide7.notes_slide.notes_text_frame.text = (
        "Presenter: K Yash Karthik. (~50s) Our overarching objective is to develop a robust, explainable, time-aware machine learning framework "
        "that accurately tracks motor symptom progression from voice biomarkers in unseen patients. "
        "To accomplish this, we have set five specific, measurable engineering targets: "
        "first, to construct an online causal feature extraction pipeline that computes rolling windows, baseline deltas, and online slopes without future leakage; "
        "second, to benchmark machine learning models against clinical baselines—including persistence, linear extrapolation, and mixed-effects models—under strict subject-wise cross-validation; "
        "third, to explain predictions using Tree SHAP aggregated across both physiological biomarkers and temporal representation types; "
        "fourth, to deliver finite-sample calibrated 90% conformal prediction intervals; "
        "and fifth, to implement a deployable research prototype on a Raspberry Pi featuring automated audio quality screening. "
        "I will now hand over to Bala Pramod to present our project novelty and feasibility."
    )

    # =========================================================================
    # SLIDE 8: Novelty
    # =========================================================================
    slide8 = prs.slides[7]
    for s in list(slide8.shapes):
        sp_elem = s._element
        sp_elem.getparent().remove(sp_elem)

    set_slide_number(slide8, "8")
    add_slide_header(slide8, "Novelty", "Methodological Innovations & Comparison with Typical Existing Literature")

    # Comparison Table
    table8_shape = slide8.shapes.add_table(7, 3, Inches(0.45), Inches(1.25), Inches(9.10), Inches(3.90))
    table8 = table8_shape.table
    table8.columns[0].width = Inches(2.20)
    table8.columns[1].width = Inches(3.40)
    table8.columns[2].width = Inches(3.50)

    headers8 = ["Evaluation Dimension", "Typical Existing Literature", "Proposed Project Framework"]
    for col_idx, h in enumerate(headers8):
        cell = table8.cell(0, col_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = SRM_BLUE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.bold = True
        r.font.size = Pt(11.5)
        r.font.color.rgb = WHITE

    table8_rows = [
        ("Validation Strategy", "Random row-wise train/test splits (causes severe subject leakage)", "Strict 5-fold Subject-Wise GroupKFold & Temporal Forward-Chaining (zero leakage)"),
        ("Temporal Dynamics", "Static, independent phonations; observation time completely ignored", "Strictly causal baseline deviations, online rate-of-change slopes & rolling windows"),
        ("Model Explainability", "Black-box classification scores or global unaggregated feature ranks", "Dual-aggregation Tree SHAP: grouped by physiological biomarker & temporal type"),
        ("Uncertainty Bounds", "Uncalibrated point estimates; no clinical confidence intervals", "Subject-grouped conformal prediction intervals targeting nominal 90% coverage"),
        ("Signal Quality Audit", "Assumes ideal sound-booth recording without hardware auditing", "Pre-inference automated quality gate (SNR, clipping), mic tests & harmonisation"),
        ("Target Deployment", "Non-reproducible scripts or isolated Jupyter notebooks", "Interactive Streamlit app, SQLite audit store & ONNX edge runtime for Raspberry Pi"),
    ]
    for row_idx, r_data in enumerate(table8_rows):
        for col_idx, val in enumerate(r_data):
            cell = table8.cell(row_idx + 1, col_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT_BG if row_idx % 2 == 0 else WHITE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.size = Pt(10)
            if col_idx == 0:
                r.font.bold = True
                r.font.color.rgb = SRM_BLUE
            elif col_idx == 2:
                r.font.bold = True
                r.font.color.rgb = DARK_GRAY
            else:
                r.font.color.rgb = DARK_GRAY

    # Bottom highlights
    tb8_bot = slide8.shapes.add_textbox(Inches(0.45), Inches(5.25), Inches(9.10), Inches(1.40))
    tf8_bot = tb8_bot.text_frame
    tf8_bot.word_wrap = True
    tf8_bot.margin_left = tf8_bot.margin_top = tf8_bot.margin_right = tf8_bot.margin_bottom = 0

    highlights = [
        ("Automated 'No Future Leakage' Unit Tests: ", "Unit testing pipeline mathematically verifying zero look-ahead bias across all lag, rolling, and slope feature computations."),
        ("Acoustic 'Signal View' Cycle Tracking: ", "Real-time cycle-by-cycle glottal pulse tracking (period track T_k, amplitude track A_k) linked directly to MDVP feature extraction."),
        ("Microphone Confounder Audit: ", "Empirically isolating and mitigating hardware domain shift between sound-booth and telehealth mobile microphones."),
    ]
    for idx, (h_bold, h_text) in enumerate(highlights):
        p = tf8_bot.paragraphs[0] if idx == 0 else tf8_bot.add_paragraph()
        p.space_after = Pt(4)
        p.level = 0
        r_bullet = p.add_run()
        r_bullet.text = "• "
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = SRM_RED
        r_bold = p.add_run()
        r_bold.text = h_bold
        r_bold.font.bold = True
        r_bold.font.size = Pt(11.5)
        r_bold.font.color.rgb = DARK_GRAY
        r_norm = p.add_run()
        r_norm.text = h_text
        r_norm.font.size = Pt(11.5)
        r_norm.font.color.rgb = DARK_GRAY

    add_footnote(slide8, "*Synthesized from a systematic review of 33 peer-reviewed studies (2022–2025; IEEE, Elsevier, Nature, Cell Patterns).")
    slide8.notes_slide.notes_text_frame.text = (
        "Presenter: P Bala Pramod. (~50s) Thank you, Yash. To establish genuine novelty, we conducted a systematic review of 33 recent papers "
        "published between 2022 and 2025 across IEEE, Elsevier, Springer, and Nature. As detailed in our comparison table, our project introduces "
        "several core methodological novelties. First, while most studies suffer from the subject-leakage flaw highlighted by Kapoor & Narayanan (2023) and Arroyo-Gálvez (2023), "
        "we enforce strict 5-fold Subject-Wise GroupKFold and temporal forward-chaining validation, ensuring models are evaluated purely on unseen patients. "
        "Second, instead of treating voice recordings as static independent snapshots, we engineer strictly causal temporal features—including rolling averages, "
        "baseline deviations, and online rate-of-change slopes—verified with automated no-future-leakage unit tests. "
        "Third, we introduce dual-perspective SHAP explainability, allowing clinicians to see whether a prediction was driven by pitch instability, glottal turbulence, or recent deterioration. "
        "Fourth, we evaluate subject-grouped four-fold CV+ intervals, a grouped cross-validation variant rather than classical Jackknife+. Observed mean coverage is 98.53%, with 39.99-point mean width; this is empirical cohort coverage, not a guarantee, and is clinically uninformative. "
        "Fifth, we incorporate pre-inference audio quality screening and evaluate microphone robustness. "
        "And finally, we target edge deployment by compiling models to ONNX for embedded execution on single-board computers like the Raspberry Pi."
    )

    # =========================================================================
    # SLIDE 9: Feasibility and Justification of the Title (Slide A: Title Justification)
    # =========================================================================
    slide9 = prs.slides[8]
    for s in list(slide9.shapes):
        sp_elem = s._element
        sp_elem.getparent().remove(sp_elem)

    set_slide_number(slide9, "9")
    add_slide_header(slide9, "Feasibility and Justification of the Title", "Title Justification: Phrase-by-Phrase Methodological Delivery")

    # Mapping Table
    table9_shape = slide9.shapes.add_table(7, 2, Inches(0.45), Inches(1.30), Inches(9.10), Inches(5.40))
    table9 = table9_shape.table
    table9.columns[0].width = Inches(2.60)
    table9.columns[1].width = Inches(6.50)

    headers9 = ["Title Phrase", "Methodological Delivery & Concrete Implementation in Project"]
    for col_idx, h in enumerate(headers9):
        cell = table9.cell(0, col_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = SRM_BLUE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.bold = True
        r.font.size = Pt(12)
        r.font.color.rgb = WHITE

    title_mapping = [
        ("Time-Aware", "Strictly causal temporal representations: lag-k operators, rolling 7d/14d means, intra-subject baseline deviations (Δ_base), and cumulative rate-of-change slopes (β_sofar) computed exclusively from historical phonations without look-ahead bias."),
        ("Explainable", "Local Tree SHAP attributions aggregated into physiological voice drivers (glottal turbulence, pitch period entropy) and temporal representations across patient trajectories, providing transparent clinical verification."),
        ("Machine Learning", "Quantile LightGBM, Random Forest, and regularized linear ensembles rigorously benchmarked against clinical baselines (persistence ceiling, linear extrapolation, linear mixed-effects) under subject-grouped cross-validation."),
        ("Motor Symptom Progression", "Nowcasting continuous motor_UPDRS (0–108 scale) and forecasting 28-day future progression (ΔUPDRS_t+28), addressing continuous longitudinal disease trajectory rather than one-shot binary screening."),
        ("Early Parkinson's Disease", "Validated on the UCI Telemonitoring cohort: patients diagnosed with early-stage idiopathic Parkinson's disease within 5 years of baseline with mild-to-moderate motor impairment (mean motor_UPDRS = 21.3)."),
        ("Voice Biomarkers", "Standardized Parselmouth/Praat extraction of 16 canonical MDVP acoustic perturbation metrics: Jitter (5 variants), Shimmer (6 variants), HNR, NHR, DFA, RPDE, and Pitch Period Entropy (PPE)."),
    ]
    for row_idx, (phrase, delivery) in enumerate(title_mapping):
        cell_p = table9.cell(row_idx + 1, 0)
        cell_p.fill.solid()
        cell_p.fill.fore_color.rgb = LIGHT_BG if row_idx % 2 == 0 else WHITE
        p = cell_p.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = phrase
        r.font.bold = True
        r.font.size = Pt(11.5)
        r.font.color.rgb = SRM_RED

        cell_d = table9.cell(row_idx + 1, 1)
        cell_d.fill.solid()
        cell_d.fill.fore_color.rgb = LIGHT_BG if row_idx % 2 == 0 else WHITE
        p = cell_d.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = delivery
        r.font.size = Pt(10.5)
        r.font.color.rgb = DARK_GRAY

    slide9.notes_slide.notes_text_frame.text = (
        "Presenter: P Bala Pramod. (~50s) Moving to the justification of our project title, this table demonstrates how every single phrase in the title "
        "maps directly to a concrete technical deliverable. 'Time-Aware' refers to our causal feature engineering pipeline that computes rolling statistics, baseline deltas, and online regression slopes without look-ahead bias. "
        "'Explainable' represents our dual-aggregation Tree SHAP framework that translates raw algorithmic outputs into clinical vocal perturbation drivers. "
        "'Machine Learning' denotes our gradient-boosted ensembles evaluated strictly against clinical baselines under leave-subjects-out validation. "
        "'Motor Symptom Progression' reflects our dual target formulation: nowcasting continuous motor UPDRS and forecasting 28-day progression rather than binary classification. "
        "'Early Parkinson's Disease' denotes our validation on early-stage patients from the UCI telemonitoring trial within five years of diagnosis. "
        "And finally, 'Voice Biomarkers' denotes the standardized Parselmouth extraction of canonical MDVP jitter, shimmer, HNR, and nonlinear entropy metrics."
    )

    # =========================================================================
        # =========================================================================
    # SLIDE 10: Feasibility and Justification of the Title (Slide B: Feasibility)
    # =========================================================================
    slide10 = prs.slides[9]
    for s in list(slide10.shapes):
        sp_elem = s._element
        sp_elem.getparent().remove(sp_elem)

    set_slide_number(slide10, "10")
    add_slide_header(slide10, "Feasibility and Justification of the Title", "Technical Feasibility, Risk Mitigation & Governance")

    # Left Box: Feasibility & Risks
    tb_l = slide10.shapes.add_textbox(Inches(0.45), Inches(1.15), Inches(4.65), Inches(4.50))
    tf_l = tb_l.text_frame
    tf_l.word_wrap = True
    tf_l.margin_left = tf_l.margin_top = tf_l.margin_right = tf_l.margin_bottom = 0

    p = tf_l.paragraphs[0]
    r = p.add_run()
    r.text = "Resources & Technical Feasibility"
    r.font.bold = True
    r.font.size = Pt(12)
    r.font.color.rgb = SRM_BLUE

    feas_points = [
        ("Public Benchmark Datasets: ", "UCI Telemonitoring (5,875 records, 42 subjects) & UCI Parkinsons (195 records, 32 subjects) cached locally."),
        ("Software & Signal Stack: ", "Python 3.12, Praat / Parselmouth, Scikit-Learn, LightGBM, SHAP, Streamlit, ONNX Runtime."),
        ("Operational Prototype: ", "End-to-end data pipeline, causal feature extraction, baseline comparisons, and web app operational."),
    ]
    for b_bold, b_text in feas_points:
        p = tf_l.add_paragraph()
        p.space_before = Pt(3)
        r_bullet = p.add_run()
        r_bullet.text = "• "
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = SRM_BLUE
        r_b = p.add_run()
        r_b.text = b_bold
        r_b.font.bold = True
        r_b.font.size = Pt(10)
        r_b.font.color.rgb = DARK_GRAY
        r_t = p.add_run()
        r_t.text = b_text
        r_t.font.size = Pt(9.5)
        r_t.font.color.rgb = DARK_GRAY

    # Documented Risks heading
    p_risk = tf_l.add_paragraph()
    p_risk.space_before = Pt(8)
    r_r = p_risk.add_run()
    r_r.text = "Documented Technical Risks & Mitigations"
    r_r.font.bold = True
    r_r.font.size = Pt(12)
    r_r.font.color.rgb = SRM_RED

    risk_points = [
        ("Interpolated UPDRS Labels: ", "Daily UPDRS was linearly interpolated. -> Mitigation: Documented limitation; persistence treated as ceiling, not competitor."),
        ("Microphone & Domain Shift: ", "Hardware variations alter metrics. -> Mitigation: 70 dB intensity norm, SNR > 15 dB gate, non-linear harmonisation."),
        ("Cohort Size (N = 42 Subjects): ", "High variance. -> Mitigation: 5-fold Subject-Wise GroupKFold, bootstrap CIs, conformal intervals."),
    ]
    for b_bold, b_text in risk_points:
        p = tf_l.add_paragraph()
        p.space_before = Pt(3)
        r_bullet = p.add_run()
        r_bullet.text = "• "
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = SRM_RED
        r_b = p.add_run()
        r_b.text = b_bold
        r_b.font.bold = True
        r_b.font.size = Pt(10)
        r_b.font.color.rgb = DARK_GRAY
        r_t = p.add_run()
        r_t.text = b_text
        r_t.font.size = Pt(9.5)
        r_t.font.color.rgb = DARK_GRAY

    # Right Box: Studio Render of Edge Hardware Setup (width = 4.35", height = 4.35")
    img10_path = "assets/slide10_edge_hardware.jpg"
    if os.path.exists(img10_path):
        slide10.shapes.add_picture(img10_path, Inches(5.20), Inches(1.25), width=Inches(4.35), height=Inches(4.35))

    # Regulatory Disclaimer Box
    disc_shape = slide10.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(5.80), Inches(9.10), Inches(0.45))
    disc_shape.fill.solid()
    disc_shape.fill.fore_color.rgb = SRM_RED
    disc_shape.line.fill.background()
    tf_disc = disc_shape.text_frame
    p_disc = tf_disc.paragraphs[0]
    p_disc.alignment = PP_ALIGN.CENTER
    r_disc = p_disc.add_run()
    r_disc.text = "ACADEMIC RESEARCH PROTOTYPE ONLY — NOT A CLINICAL MEDICAL DEVICE FOR DIAGNOSIS OR MONITORING"
    r_disc.font.bold = True
    r_disc.font.size = Pt(10)
    r_disc.font.color.rgb = WHITE

    slide10.notes_slide.notes_text_frame.text = (
        "Presenter: P Bala Pramod. (~60s) Finally, addressing feasibility and risk management: our project is fully supported by curated public data, "
        "an established open-source signal processing and machine learning stack in Python, and low-cost hardware including a Raspberry Pi and USB microphone. "
        "As shown in the hardware render on the right, our prototype setup connects a desktop USB condenser microphone to an embedded Raspberry Pi unit "
        "running the local NeuroVox telehealth interface on a touch display, with automated SNR quality checks and secure cloud synchronization to the physician's tablet. "
        "We have proactively identified and mitigated key technical risks: first, addressing interpolated UPDRS labels by framing persistence as an information-advantaged ceiling; "
        "second, counteracting microphone domain shift using 70 dB intensity normalization and quantile harmonisation; "
        "and third, handling small cohort size through strict subject-wise cross-validation and conformal uncertainty intervals. "
        "We conclude by reiterating that NeuroVox is an academic research prototype, not a medical device. Thank you. We welcome your questions.\n\n"
        "==========================================================\n"
        "EXPECTED PANEL QUESTIONS & ANSWERS (FOR REVIEW-0):\n"
        "==========================================================\n"
        "Q1: Why use voice biomarkers instead of wearables or video gait analysis?\n"
        "A1: Voice capture is completely contactless, takes under 10 seconds of sustained vowel phonation, requires zero specialized body-worn sensors, "
        "and leverages standard microphones. Furthermore, subclinical vocal dysarthria and vocal fold stiffness emerge very early in Parkinson's disease, "
        "often preceding gross limb tremor or postural instability.\n\n"
        "Q2: Why is 'time-aware' modeling necessary if we already have static acoustic features?\n"
        "A2: Parkinson's disease is an intrinsically progressive neurodegenerative disorder. A single static phonation cannot tell whether a high perturbation value "
        "is a patient's natural lifelong vocal baseline or an acute pathological deterioration. By computing strictly causal baseline deviations and online OLS slopes, "
        "we capture the patient's individual rate of change.\n\n"
        "Q3: Why did legacy studies report >90% accuracy, and why is subject-wise validation mandatory?\n"
        "A3: Legacy studies randomly split multiple audio recordings per patient across training and test sets. Because each patient provided 6 phonations, "
        "the machine learning model memorized individual vocal tract anatomy and fundamental frequency rather than disease pathology. "
        "Subject-wise GroupKFold ensures zero patient overlap, reflecting true clinical performance on unseen patients.\n\n"
        "Q4: What is the limitation of the UCI Telemonitoring UPDRS labels, and why does persistence achieve 0.11 MAE?\n"
        "A4: In the original clinical trial, physical in-clinic examinations occurred only at months 0, 3, and 6; daily intermediate UPDRS values were generated by linear interpolation. "
        "The persistence baseline achieves 0.11 MAE because it assumes knowledge of recent clinic exams—an information-advantaged ceiling, not a deployable telemonitoring competitor. "
        "An autonomous home system must predict severity from voice alone without prior clinic visits.\n\n"
        "Q5: Why is explainability critical in this system?\n"
        "A5: Black-box numerical predictions cannot be audited or trusted by clinicians. By decomposing Tree SHAP attributions into physiological voice families "
        "(such as glottal turbulence vs. pitch period entropy) and temporal representations (baseline shift vs. recent slope), neurologists can verify whether the model's decisions "
        "align with clinical dysarthric pathophysiology.\n\n"
        "Q6: Is this system intended to diagnose Parkinson's disease autonomously?\n"
        "A6: No. It is strictly an academic research prototype designed for remote motor symptom telemonitoring and progression tracking. "
        "It does not diagnose Parkinson's disease and must never replace formal clinical neurological evaluation."
    )

    prs.save(OUTPUT_PATH)
    print(f"Successfully generated {OUTPUT_PATH} with {len(prs.slides)} slides.")


if __name__ == "__main__":
    build_presentation()
