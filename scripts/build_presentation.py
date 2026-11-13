"""Build SRM Project Review-0 Presentation from Major_Zeroth_Review.pptx template.

Adheres strictly to:
- SRM template design: SRM logo, red footer bar, slide numbers, fonts and colours.
- Exactly 10 slides following the 'Flow of Presentation'.
- Native vector tables and flow diagrams.
- Speaker notes on every content slide with presenter allocation (~40-60s each).
- 6 panel Q&As in the Slide 10 speaker notes.
"""
from pathlib import Path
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
    # SLIDE 3: Introduction
    # =========================================================================
    slide3 = prs.slides[2]
    # Clear existing shapes on slide3
    for s in list(slide3.shapes):
        sp_elem = s._element
        sp_elem.getparent().remove(sp_elem)

    set_slide_number(slide3, "3")
    add_slide_header(slide3, "Introduction")

    # Content bullets
    tb3 = slide3.shapes.add_textbox(Inches(0.45), Inches(1.20), Inches(9.10), Inches(3.60))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    tf3.margin_left = tf3.margin_top = tf3.margin_right = tf3.margin_bottom = 0

    bullets_s3 = [
        ("Parkinson's Disease (PD): ", "Progressive neurodegenerative movement disorder characterized by cardinal motor symptoms: rest tremor, rigidity, bradykinesia, and postural instability [1]."),
        ("Clinical Progression Tracking: ", "Monitored via the MDS-UPDRS Part III (motor score 0–108); requires infrequent in-person clinic visits, subjective clinical scoring, and travel burden for mobility-impaired patients."),
        ("Early Acoustic Manifestations: ", "Laryngeal muscle rigidity and hypophonia impair vocal fold vibration in over 90% of patients; vocal perturbation biomarkers can be captured non-invasively using consumer microphones."),
        ("Role of Machine Learning & Explainability: ", "ML models can map longitudinal vocal patterns to continuous motor severity; transparent feature attributions are essential for clinical trust and verification."),
    ]
    for idx, (b_bold, b_text) in enumerate(bullets_s3):
        p = tf3.paragraphs[0] if idx == 0 else tf3.add_paragraph()
        p.space_after = Pt(10)
        p.level = 0
        r_bullet = p.add_run()
        r_bullet.text = "• "
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = SRM_BLUE
        r_bold = p.add_run()
        r_bold.text = b_bold
        r_bold.font.bold = True
        r_bold.font.size = Pt(14)
        r_bold.font.color.rgb = DARK_GRAY
        r_norm = p.add_run()
        r_norm.text = b_text
        r_norm.font.size = Pt(14)
        r_norm.font.color.rgb = DARK_GRAY

    # Visual Pipeline Diagram: 4 horizontal boxes with connecting arrows
    box_w = Inches(1.95)
    box_h = Inches(1.20)
    box_y = Inches(5.15)
    arrow_w = Inches(0.35)

    stages = [
        ("Sustained Phonation", "Acoustic /a/ Audio\n(44.1 kHz, 3–5s)"),
        ("Acoustic Biomarkers", "Jitter, Shimmer, HNR\nRPDE, PPE (16 MDVP)"),
        ("Time-Aware Causal ML", "Lag-k, Rolling 7d/14d\nBaseline Deltas & Slopes"),
        ("Progression & Explain", "Nowcast / Forecast\nConformal CI & SHAP"),
    ]

    curr_x = Inches(0.45)
    for idx, (title, desc) in enumerate(stages):
        shape = slide3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, curr_x, box_y, box_w, box_h)
        shape.fill.solid()
        shape.fill.fore_color.rgb = LIGHT_BG
        shape.line.color.rgb = SRM_BLUE
        shape.line.width = Pt(1.5)

        tf = shape.text_frame
        tf.word_wrap = True
        tf.margin_top = Inches(0.08)
        p1 = tf.paragraphs[0]
        p1.alignment = PP_ALIGN.CENTER
        r1 = p1.add_run()
        r1.text = title
        r1.font.bold = True
        r1.font.size = Pt(12)
        r1.font.color.rgb = SRM_BLUE

        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run()
        r2.text = desc
        r2.font.size = Pt(10)
        r2.font.color.rgb = DARK_GRAY

        curr_x += box_w

        if idx < len(stages) - 1:
            arrow = slide3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, curr_x + Inches(0.05), box_y + Inches(0.40), arrow_w, Inches(0.35))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = SRM_RED
            arrow.line.color.rgb = SRM_RED
            curr_x += arrow_w + Inches(0.10)

    add_footnote(slide3, "[1] Postuma et al., 'MDS clinical diagnostic criteria for Parkinson's disease', Movement Disorders, 2015.")
    slide3.notes_slide.notes_text_frame.text = (
        "Presenter: GVS Keerthana. (~50s) Parkinson's disease is the second most common neurodegenerative disorder, "
        "primarily characterized by motor deficits including tremor, muscular rigidity, and bradykinesia. In clinical neurology, "
        "disease progression is monitored using the motor examination of the Movement Disorder Society UPDRS scale, which scores severity from 0 to 108. "
        "However, physical clinic visits are infrequent—typically occurring only every three to six months—and impose a substantial travel burden on elderly, mobility-impaired patients. "
        "Importantly, vocal impairment, termed hypophonia, emerges early in the disease course due to laryngeal rigidity. "
        "By capturing sustained phonations on standard microphones, we extract classical acoustic perturbation biomarkers. "
        "As shown in our pipeline diagram, our framework maps these voice biomarkers through a time-aware machine learning pipeline "
        "to continuously predict motor symptom progression while providing explainable feature attributions."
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

    # Top bullet
    tb4_top = slide4.shapes.add_textbox(Inches(0.45), Inches(1.25), Inches(9.10), Inches(0.70))
    tf4_top = tb4_top.text_frame
    tf4_top.word_wrap = True
    tf4_top.margin_left = tf4_top.margin_top = tf4_top.margin_right = tf4_top.margin_bottom = 0
    p = tf4_top.paragraphs[0]
    p.level = 0
    r_bullet = p.add_run()
    r_bullet.text = "• "
    r_bullet.font.bold = True
    r_bullet.font.color.rgb = SRM_BLUE
    r_bold = p.add_run()
    r_bold.text = "Pathophysiology of Parkinsonian Dysarthria: "
    r_bold.font.bold = True
    r_bold.font.size = Pt(13.5)
    r_bold.font.color.rgb = DARK_GRAY
    r_norm = p.add_run()
    r_norm.text = "Degeneration of basal ganglia circuits impairs vocal fold adduction velocity and respiratory drive, causing pitch instability, loudness perturbations, and turbulent air leakage."
    r_norm.font.size = Pt(13.5)
    r_norm.font.color.rgb = DARK_GRAY

    # Biomarker Table
    table_shape = slide4.shapes.add_table(5, 3, Inches(0.45), Inches(2.05), Inches(9.10), Inches(2.70))
    table = table_shape.table
    table.columns[0].width = Inches(2.30)
    table.columns[1].width = Inches(3.20)
    table.columns[2].width = Inches(3.60)

    headers = ["Biomarker Family", "Clinical Acoustic Metrics", "Physiological Deficit Indicated"]
    for col_idx, h in enumerate(headers):
        cell = table.cell(0, col_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = SRM_BLUE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.bold = True
        r.font.size = Pt(12)
        r.font.color.rgb = WHITE

    rows_data = [
        ("Frequency Perturbation", "Jitter (local, RAP, PPQ5, DDP)", "Pitch cycle-to-cycle irregularity; vocal fold tension control deficit"),
        ("Amplitude Perturbation", "Shimmer (local, APQ3, APQ11, DDA)", "Loudness cycle-to-cycle variation; incomplete vocal fold adduction"),
        ("Turbulence / Noise", "HNR (Harmonics-to-Noise), NHR", "Glottal air leakage, hoarseness, and elevated turbulent breathiness"),
        ("Nonlinear Dynamics", "PPE (Pitch Period Entropy), RPDE, DFA", "Inability to maintain steady fundamental frequency; vocal chaos"),
    ]
    for row_idx, r_data in enumerate(rows_data):
        for col_idx, val in enumerate(r_data):
            cell = table.cell(row_idx + 1, col_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT_BG if row_idx % 2 == 0 else WHITE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.size = Pt(11)
            if col_idx == 0:
                r.font.bold = True
                r.font.color.rgb = SRM_BLUE
            else:
                r.font.color.rgb = DARK_GRAY

    # Bottom bullet: Public Cohorts
    tb4_bot = slide4.shapes.add_textbox(Inches(0.45), Inches(4.90), Inches(9.10), Inches(1.80))
    tf4_bot = tb4_bot.text_frame
    tf4_bot.word_wrap = True
    tf4_bot.margin_left = tf4_bot.margin_top = tf4_bot.margin_right = tf4_bot.margin_bottom = 0

    p_c = tf4_bot.paragraphs[0]
    r_b = p_c.add_run()
    r_b.text = "• "
    r_b.font.bold = True
    r_b.font.color.rgb = SRM_BLUE
    r_t = p_c.add_run()
    r_t.text = "Public Benchmark Datasets in Literature:"
    r_t.font.bold = True
    r_t.font.size = Pt(13.5)
    r_t.font.color.rgb = DARK_GRAY

    p_d1 = tf4_bot.add_paragraph()
    p_d1.level = 1
    p_d1.space_before = Pt(3)
    r_sub1 = p_d1.add_run()
    r_sub1.text = "– UCI Parkinsons Telemonitoring (Dataset #189): "
    r_sub1.font.bold = True
    r_sub1.font.size = Pt(12.5)
    r_sub1.font.color.rgb = SRM_RED
    r_sub1_t = p_d1.add_run()
    r_sub1_t.text = "42 early-PD patients, 5,875 at-home phonations over a 6-month clinical trial with longitudinal motor_UPDRS (mean age: 64.8 yrs; 28 Male, 14 Female) [2]."
    r_sub1_t.font.size = Pt(12)
    r_sub1_t.font.color.rgb = DARK_GRAY

    p_d2 = tf4_bot.add_paragraph()
    p_d2.level = 1
    p_d2.space_before = Pt(3)
    r_sub2 = p_d2.add_run()
    r_sub2.text = "– UCI Parkinsons Screening (Dataset #174): "
    r_sub2.font.bold = True
    r_sub2.font.size = Pt(12.5)
    r_sub2.font.color.rgb = SRM_RED
    r_sub2_t = p_d2.add_run()
    r_sub2_t.text = "195 sound-booth recordings across 32 parsed individuals (24 PD, 8 Healthy Controls) used for baseline cross-sectional screening [3]."
    r_sub2_t.font.size = Pt(12)
    r_sub2_t.font.color.rgb = DARK_GRAY

    add_footnote(slide4, "[2] Tsanas et al., IEEE Trans. Biomed. Eng., 2010. [3] Little et al., IEEE Trans. Biomed. Eng., 2009.")
    slide4.notes_slide.notes_text_frame.text = (
        "Presenter: GVS Keerthana. (~50s) Delving deeper into domain background, Parkinsonian dysarthria stems from impaired motor control of the larynx. "
        "As detailed in our table, vocal impairment is measured through four classical feature categories: frequency perturbation, or jitter, which captures pitch cycle-to-cycle instability; "
        "amplitude perturbation, or shimmer, which reflects loudness irregularities and incomplete glottal closure; harmonics-to-noise ratio, or HNR, which quantifies turbulent air leakage; "
        "and nonlinear dynamical metrics such as Pitch Period Entropy (PPE) and recurrence period density entropy (RPDE), which quantify vocal chaos. "
        "In our research, we leverage two canonical public benchmarks: the UCI Telemonitoring cohort comprising 5,875 recordings from 42 patients over six months, "
        "and the UCI 174 screening dataset recorded in a controlled sound booth. I now hand over to Yash Karthik to discuss our project motivation."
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

    tb5 = slide5.shapes.add_textbox(Inches(0.45), Inches(1.30), Inches(9.10), Inches(5.40))
    tf5 = tb5.text_frame
    tf5.word_wrap = True
    tf5.margin_left = tf5.margin_top = tf5.margin_right = tf5.margin_bottom = 0

    bullets_s5 = [
        ("Infrequent In-Person Clinical Monitoring: ", "Routine neurological exams occur only every 3–6 months. Daily motor fluctuations, diurnal symptom cycles, and rapid deterioration between visits go completely unmonitored."),
        ("Need for Low-Cost Remote Telemonitoring: ", "Autonomous at-home voice testing enables continuous symptom tracking without hospital travel, reducing clinical workload and patient physical fatigue."),
        ("ECE & Embedded Engineering Dimension: ", "Bridges acoustic digital signal processing (glottal closure tracking, Praat algorithms, cepstral features) with low-power embedded computing (Raspberry Pi 4/5) for ambient in-home telehealth."),
        ("Critical Literature Gap — The Subject-Leakage Flaw: ", "Numerous published voice AI studies randomly split recordings across train and test sets. Multiple recordings from the same individual appear in both splits, memorizing vocal tract anatomy and inflating accuracy (>93%)."),
        ("Generalization Drop on Unseen Patients: ", "When evaluated with strict zero-leakage Subject-Wise GroupKFold, cross-sectional screening accuracy drops sharply to ~56% balanced accuracy, proving that static voice models fail on unseen speakers without baseline calibration."),
    ]
    for idx, (b_bold, b_text) in enumerate(bullets_s5):
        p = tf5.paragraphs[0] if idx == 0 else tf5.add_paragraph()
        p.space_after = Pt(14)
        p.level = 0
        r_bullet = p.add_run()
        r_bullet.text = "• "
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = SRM_BLUE
        r_bold = p.add_run()
        r_bold.text = b_bold
        r_bold.font.bold = True
        r_bold.font.size = Pt(14)
        r_bold.font.color.rgb = DARK_GRAY
        r_norm = p.add_run()
        r_norm.text = b_text
        r_norm.font.size = Pt(14)
        r_norm.font.color.rgb = DARK_GRAY

    slide5.notes_slide.notes_text_frame.text = (
        "Presenter: K Yash Karthik. (~55s) Thank you, Keerthana. The clinical motivation for our work is the massive information gap between clinic visits. "
        "A neurologist typically assesses a patient only two to four times a year. In between, day-to-day motor fluctuations and subtle progression occur completely unrecorded. "
        "From an ECE perspective, this presents an exciting multidisciplinary challenge: combining acoustic digital signal processing and machine learning "
        "with low-cost embedded hardware like the Raspberry Pi to enable contactless in-home monitoring. "
        "Crucially, our literature review revealed a major flaw in published work: many studies report over 93% accuracy simply because they split recordings randomly. "
        "Because each patient provides multiple phonations, the algorithm memorizes speaker vocal tract identity rather than Parkinson's pathology. "
        "In our preliminary experiments, when we enforce strict subject-wise cross-validation with zero patient overlap, accuracy drops to around 56%. "
        "Furthermore, existing work largely treats voice as a one-shot diagnostic tool rather than modeling longitudinal progression over time. "
        "This brings us directly to our formal problem statement."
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

    # Formal statement box
    stmt_shape = slide6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(1.25), Inches(9.10), Inches(1.15))
    stmt_shape.fill.solid()
    stmt_shape.fill.fore_color.rgb = LIGHT_BG
    stmt_shape.line.color.rgb = SRM_BLUE
    stmt_shape.line.width = Pt(1.5)
    tf_stmt = stmt_shape.text_frame
    tf_stmt.word_wrap = True
    tf_stmt.margin_left = tf_stmt.margin_top = tf_stmt.margin_right = tf_stmt.margin_bottom = Inches(0.10)

    p_s1 = tf_stmt.paragraphs[0]
    r_s1_b = p_s1.add_run()
    r_s1_b.text = "Formal Problem Statement:\n"
    r_s1_b.font.bold = True
    r_s1_b.font.size = Pt(13)
    r_s1_b.font.color.rgb = SRM_BLUE
    r_s1_t = p_s1.add_run()
    r_s1_t.text = "Given an unseen patient's historical sustained phonations up to continuous time t (H_t = {(τ_j, x_j)}), accurately estimate current motor symptom severity (motor_UPDRS_t) and forecast future progression over horizon H (t + H, default H = 28 days), accompanied by distribution-free prediction uncertainty and local biomarker explainability."
    r_s1_t.font.size = Pt(12)
    r_s1_t.font.color.rgb = DARK_GRAY

    # Gaps bullets
    tb6_gaps = slide6.shapes.add_textbox(Inches(0.45), Inches(2.50), Inches(9.10), Inches(2.50))
    tf6_gaps = tb6_gaps.text_frame
    tf6_gaps.word_wrap = True
    tf6_gaps.margin_left = tf6_gaps.margin_top = tf6_gaps.margin_right = tf6_gaps.margin_bottom = 0

    gaps = [
        ("Static Models Ignore Time: ", "Conventional models evaluate single phonations in isolation, failing to model intra-subject baseline offsets and continuous rates of progression."),
        ("Evaluation Data Leakage: ", "Naive random splits cause optimistic reporting; true clinical utility requires strict leave-subjects-out validation on unseen patients."),
        ("Uncalibrated Black-Box Predictions: ", "Lack of distribution-free uncertainty intervals and transparent attributions prevents verification by clinical neurologists."),
        ("Acoustic Hardware Domain Shift: ", "Microphone frequency response and ambient background noise alter perturbation metrics, confounding clinical predictions."),
    ]
    for idx, (g_bold, g_text) in enumerate(gaps):
        p = tf6_gaps.paragraphs[0] if idx == 0 else tf6_gaps.add_paragraph()
        p.space_after = Pt(8)
        p.level = 0
        r_bullet = p.add_run()
        r_bullet.text = "• "
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = SRM_RED
        r_bold = p.add_run()
        r_bold.text = g_bold
        r_bold.font.bold = True
        r_bold.font.size = Pt(13)
        r_bold.font.color.rgb = DARK_GRAY
        r_norm = p.add_run()
        r_norm.text = g_text
        r_norm.font.size = Pt(13)
        r_norm.font.color.rgb = DARK_GRAY

    # Visual Architecture: Input -> Model -> Output Diagram
    ipo_y = Inches(5.25)
    w_box = Inches(2.65)
    h_box = Inches(1.40)

    # Input Block
    b_in = slide6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), ipo_y, w_box, h_box)
    b_in.fill.solid()
    b_in.fill.fore_color.rgb = LIGHT_BG
    b_in.line.color.rgb = SRM_BLUE
    b_in.line.width = Pt(1.5)
    tf_in = b_in.text_frame
    tf_in.word_wrap = True
    p = tf_in.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "INPUTS\n"
    r.font.bold = True
    r.font.size = Pt(12)
    r.font.color.rgb = SRM_BLUE
    r2 = p.add_run()
    r2.text = "• Historical /a/ Phonation Series\n• Observation timestamps (t_1..t_k)\n• 16 Acoustic Biomarkers\n• Patient Baseline Week Record"
    r2.font.size = Pt(10)
    r2.font.color.rgb = DARK_GRAY

    # Arrow 1
    a1 = slide6.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(3.20), ipo_y + Inches(0.55), Inches(0.40), Inches(0.35))
    a1.fill.solid()
    a1.fill.fore_color.rgb = SRM_BLUE
    a1.line.color.rgb = SRM_BLUE

    # Model Block
    b_mod = slide6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(3.70), ipo_y, w_box, h_box)
    b_mod.fill.solid()
    b_mod.fill.fore_color.rgb = LIGHT_BG
    b_mod.line.color.rgb = SRM_BLUE
    b_mod.line.width = Pt(1.5)
    tf_mod = b_mod.text_frame
    tf_mod.word_wrap = True
    p = tf_mod.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "PROCESSING & MODEL\n"
    r.font.bold = True
    r.font.size = Pt(12)
    r.font.color.rgb = SRM_BLUE
    r2 = p.add_run()
    r2.text = "• Strictly Causal Feature Engine\n• Rolling 7d/14d & Online Slopes\n• Quantile LightGBM Ensemble\n• Subject-Grouped Conformal Calib."
    r2.font.size = Pt(10)
    r2.font.color.rgb = DARK_GRAY

    # Arrow 2
    a2 = slide6.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(6.45), ipo_y + Inches(0.55), Inches(0.40), Inches(0.35))
    a2.fill.solid()
    a2.fill.fore_color.rgb = SRM_BLUE
    a2.line.color.rgb = SRM_BLUE

    # Output Block
    b_out = slide6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.95), ipo_y, Inches(2.60), h_box)
    b_out.fill.solid()
    b_out.fill.fore_color.rgb = LIGHT_BG
    b_out.line.color.rgb = SRM_RED
    b_out.line.width = Pt(1.5)
    tf_out = b_out.text_frame
    tf_out.word_wrap = True
    p = tf_out.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "OUTPUTS\n"
    r.font.bold = True
    r.font.size = Pt(12)
    r.font.color.rgb = SRM_RED
    r2 = p.add_run()
    r2.text = "1. Nowcast motor_UPDRS(t)\n2. 28-day Forecast (ΔUPDRS)\n3. 90% Conformal Interval [L, U]\n4. Local SHAP Biomarker Drivers"
    r2.font.size = Pt(10)
    r2.font.color.rgb = DARK_GRAY

    slide6.notes_slide.notes_text_frame.text = (
        "Presenter: K Yash Karthik. (~50s) Our formal problem statement is defined as follows: given a series of sustained phonations from an unseen patient up to continuous observation time t, "
        "we aim to estimate their current motor severity score, forecast the change in motor severity over a 28-day future horizon, and provide finite-sample calibrated uncertainty intervals and local SHAP explanations. "
        "We systematically target four core gaps in the literature: first, static models fail to capture rates of progression; second, naive evaluation leaks subjects; "
        "third, uncalibrated black-box models lack clinical confidence; and fourth, acoustic hardware shifts confound predictions. "
        "As outlined in our architecture diagram, the framework takes historical phonations, applies strictly causal feature processing, "
        "and delivers four concrete outputs: nowcast severity, 28-day forecast, 90% conformal intervals, and local SHAP drivers."
    )

    # =========================================================================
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
        r_bold.font.size = Pt(12)
        r_bold.font.color.rgb = DARK_GRAY
        r_norm = p.add_run()
        r_norm.text = h_text
        r_norm.font.size = Pt(12)
        r_norm.font.color.rgb = DARK_GRAY

    add_footnote(slide8, "*To our knowledge, based on literature review of UCI Telemonitoring studies (2010–2025).")
    slide8.notes_slide.notes_text_frame.text = (
        "Presenter: P Bala Pramod. (~50s) Thank you, Yash. As detailed in our comparison table, our project introduces several core methodological novelties "
        "compared to typical existing literature. First, while most studies use random splits that leak patient identities, we enforce strict 5-fold subject-wise and temporal forward-chaining validation, "
        "ensuring that models are evaluated purely on unseen patients. Second, instead of treating voice recordings as static independent snapshots, "
        "we engineer strictly causal temporal features—including rolling averages, baseline deviations, and online rate-of-change slopes—verified with automated no-future-leakage unit tests. "
        "Third, we introduce dual-perspective SHAP explainability, allowing clinicians to see whether a prediction was driven by pitch instability, glottal turbulence, or recent deterioration. "
        "Fourth, we implement subject-grouped conformal prediction to produce guaranteed distribution-free uncertainty intervals. "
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
    # SLIDE 10: Feasibility and Justification of the Title (Slide B: Feasibility)
    # =========================================================================
    slide10 = prs.slides[9]
    for s in list(slide10.shapes):
        sp_elem = s._element
        sp_elem.getparent().remove(sp_elem)

    set_slide_number(slide10, "10")
    add_slide_header(slide10, "Feasibility and Justification of the Title", "Technical Feasibility, Risk Mitigation & Governance")

    # Left Box: Feasibility Resources
    box_w10 = Inches(4.45)
    box_h10 = Inches(4.40)
    top10 = Inches(1.25)

    left_box = slide10.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), top10, box_w10, box_h10)
    left_box.fill.solid()
    left_box.fill.fore_color.rgb = LIGHT_BG
    left_box.line.color.rgb = SRM_BLUE
    left_box.line.width = Pt(2.0)
    tf_l = left_box.text_frame
    tf_l.word_wrap = True
    tf_l.margin_left = tf_l.margin_top = tf_l.margin_right = tf_l.margin_bottom = Inches(0.12)

    p = tf_l.paragraphs[0]
    r = p.add_run()
    r.text = "Resources & Technical Feasibility\n"
    r.font.bold = True
    r.font.size = Pt(13)
    r.font.color.rgb = SRM_BLUE

    feas_points = [
        ("Public Benchmark Datasets: ", "UCI Telemonitoring (5,875 records, 42 subjects, 6-month trial) & UCI Parkinsons (195 records, 32 subjects) verified and cached locally."),
        ("Software & Signal Processing Stack: ", "Python 3.12, Praat / Parselmouth (acoustic extraction), Scikit-Learn & LightGBM (machine learning), SHAP (explainability), Streamlit (interface), ONNX Runtime."),
        ("Hardware & Edge Setup: ", "Commodity development PC + Raspberry Pi 4/5 single-board computer with class-compliant USB condenser microphone for edge deployment."),
        ("Operational Preliminary Prototype: ", "End-to-end data pipeline, causal feature extraction, baseline comparisons, and web application components operational and tested."),
    ]
    for b_bold, b_text in feas_points:
        p = tf_l.add_paragraph()
        p.space_before = Pt(6)
        r_bullet = p.add_run()
        r_bullet.text = "• "
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = SRM_BLUE
        r_b = p.add_run()
        r_b.text = b_bold
        r_b.font.bold = True
        r_b.font.size = Pt(11)
        r_b.font.color.rgb = DARK_GRAY
        r_t = p.add_run()
        r_t.text = b_text
        r_t.font.size = Pt(10.5)
        r_t.font.color.rgb = DARK_GRAY

    # Right Box: Risks & Mitigations
    right_box = slide10.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(5.10), top10, box_w10, box_h10)
    right_box.fill.solid()
    right_box.fill.fore_color.rgb = LIGHT_BG
    right_box.line.color.rgb = SRM_RED
    right_box.line.width = Pt(2.0)
    tf_r = right_box.text_frame
    tf_r.word_wrap = True
    tf_r.margin_left = tf_r.margin_top = tf_r.margin_right = tf_r.margin_bottom = Inches(0.12)

    p = tf_r.paragraphs[0]
    r = p.add_run()
    r.text = "Documented Technical Risks & Mitigations\n"
    r.font.bold = True
    r.font.size = Pt(13)
    r.font.color.rgb = SRM_RED

    risk_points = [
        ("Interpolated UPDRS Labels: ", "Daily UPDRS in telemonitoring was linearly interpolated between 3-month clinic visits.\n-> Mitigation: Documented as explicit limitation; persistence treated as information ceiling, not deployable competitor."),
        ("Acoustic Hardware & Microphone Shifts: ", "Microphone variations alter perturbation metrics.\n-> Mitigation: 70 dB intensity normalization, pre-inference SNR audits (>15 dB), and non-linear quantile harmonisation."),
        ("Small Cohort Size (N = 42 Subjects): ", "Limited demographic diversity and high inter-subject variance.\n-> Mitigation: Strict 5-fold Subject-Wise GroupKFold, bootstrap confidence intervals, and conformal uncertainty bands."),
        ("Non-Clinical Validation Status: ", "Academic research prototype, not validated in prospective clinical trials.\n-> Mitigation: Prominently stated academic disclaimer across all UI tabs, reports, and documentation."),
    ]
    for b_bold, b_text in risk_points:
        p = tf_r.add_paragraph()
        p.space_before = Pt(6)
        r_bullet = p.add_run()
        r_bullet.text = "• "
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = SRM_RED
        r_b = p.add_run()
        r_b.text = b_bold
        r_b.font.bold = True
        r_b.font.size = Pt(11)
        r_b.font.color.rgb = DARK_GRAY
        r_t = p.add_run()
        r_t.text = b_text
        r_t.font.size = Pt(10.5)
        r_t.font.color.rgb = DARK_GRAY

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
        "A baseline prototype is already operational. We have also proactively identified and mitigated key technical risks: "
        "first, addressing interpolated UPDRS labels by framing persistence as an information-advantaged ceiling rather than a competitor; "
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
