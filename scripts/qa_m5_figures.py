"""Python PDF/SVG structural QA and PDF rendering for visual inspection."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import pymupdf
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/"report/figures/m5_local_gating"


def main():
    records=[]
    for pdf in sorted(FIG.glob("*.pdf")):
        svg=pdf.with_suffix(".svg")
        root=ET.parse(svg).getroot()
        texts=root.findall(".//{http://www.w3.org/2000/svg}text")
        assert len(texts)>10
        doc=pymupdf.open(pdf)
        assert len(doc)==1
        page=doc[0]
        fonts=page.get_fonts()
        assert fonts and all(len(doc.extract_font(f[0])[3])>0 for f in fonts)
        spans=[s for b in page.get_text("dict")["blocks"] if "lines" in b for line in b["lines"] for s in line["spans"]]
        assert spans and all(page.rect.contains(pymupdf.Rect(s["bbox"])) for s in spans)
        sizes=[s["size"] for s in spans]
        assert min(sizes)>=6.9
        preview=pdf.with_name(pdf.stem+"_PDF_QA.png")
        page.get_pixmap(matrix=pymupdf.Matrix(2,2)).save(preview)
        records.append({"figure":pdf.stem,"status":"PASS","embedded_font_count":len(fonts),"editable_svg_text_elements":len(texts),
            "minimum_pdf_text_size_pt":min(sizes),"pdf_text_inside_page":True,"pdf_render":str(preview.relative_to(ROOT)).replace("\\","/")})
        doc.close()
    assert len(records)==2
    (ROOT/"audit/M5_FIGURE_QA.json").write_text(json.dumps({"status":"PASS","backend":"Python","records":records,
        "visual_inspection_required":True,"does_not_validate_scientific_claims":True},indent=2)+"\n")
    print(json.dumps(records,indent=2))


if __name__=="__main__":
    main()
