import sys
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

from report_builder.preliminary_pages import build_preliminary_pages
from report_builder.chapter1_intro import build_chapter1
from report_builder.chapter2_survey import build_chapter2
from report_builder.chapter3_analysis import build_chapter3
from report_builder.chapter4_dataset import build_chapter4
from report_builder.chapter5_methodology import build_chapter5
from report_builder.chapter6_setup import build_chapter6
from report_builder.chapter7_results import build_chapter7
from report_builder.chapter8_implementation import build_chapter8
from report_builder.chapter9_testing import build_chapter9
from report_builder.chapter10_conclusion import build_chapter10
from report_builder.references_appendices import build_references_and_appendices

def setup_vtu_styles(doc):
    """Set standard VTU thesis margins, default font, and paragraph formatting."""
    # Set Margins (Left 1.25 for binding, Top/Bottom/Right 1.0)
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1.0)

        # Configure Header
        header = section.header
        p_hdr = header.paragraphs[0]
        p_hdr.text = "AutoTriage AI: Automated Bug Triaging & Component Routing System"
        p_hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        for run in p_hdr.runs:
            run.font.name = "Times New Roman"
            run.font.size = Pt(8.5)
            run.font.italic = True
            run.font.color.rgb = RGBColor(120, 120, 120)

    # Base Normal Style
    style_normal = doc.styles['Normal']
    font = style_normal.font
    font.name = 'Times New Roman'
    font.size = Pt(12)
    font.color.rgb = RGBColor(30, 41, 59)
    style_normal.paragraph_format.line_spacing = 1.5
    style_normal.paragraph_format.space_after = Pt(6)

def main():
    print("=" * 70)
    print("Generating VTU MCA Major Project Thesis Document...")
    print("=" * 70)

    doc = docx.Document()
    setup_vtu_styles(doc)

    print("Building Preliminary Pages...")
    build_preliminary_pages(doc)

    print("Building Chapter 1: Introduction...")
    build_chapter1(doc)

    print("Building Chapter 2: Literature Survey...")
    build_chapter2(doc)

    print("Building Chapter 3: Problem Formulation and System Analysis...")
    build_chapter3(doc)

    print("Building Chapter 4: Dataset Description and Data Preprocessing...")
    build_chapter4(doc)

    print("Building Chapter 5: Proposed Methodology and Model Development...")
    build_chapter5(doc)

    print("Building Chapter 6: Experimental Setup and Performance Evaluation...")
    build_chapter6(doc)

    print("Building Chapter 7: Results, Comparative Analysis and Discussion...")
    build_chapter7(doc)

    print("Building Chapter 8: System Implementation and Demonstration...")
    build_chapter8(doc)

    print("Building Chapter 9: Testing and Validation...")
    build_chapter9(doc)

    print("Building Chapter 10: Conclusion and Future Scope...")
    build_chapter10(doc)

    print("Building References and Appendices...")
    build_references_and_appendices(doc)

    out_path = BASE_DIR / "VTU_MCA_Major_Project_Report_Bug_Triage.docx"
    doc.save(str(out_path))
    print(f"\nSuccessfully generated and saved complete thesis to:\n{out_path}")
    print("=" * 70)

if __name__ == "__main__":
    main()
