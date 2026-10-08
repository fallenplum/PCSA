"""Python-only PDF render and SVG editable-text checks for M1 exports."""
import argparse
import xml.etree.ElementTree as ET
import pymupdf
from verify_m1_delivery import ROOT,read,write,sha
FIG=ROOT/'report/figures/m1_selective_state_audit'
NAMES=('p0_state_necessity','p1_degradation_information','p0_time_memory','p0_horizon')
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--approve-visual-review',action='store_true'); args=parser.parse_args()
    records=[]
    for name in NAMES:
        svg=ET.parse(FIG/f'{name}.svg'); texts=svg.findall('.//{http://www.w3.org/2000/svg}text'); assert len(texts)>10
        with pymupdf.open(FIG/f'{name}.pdf') as doc:
            assert len(doc)==1 and len(doc[0].get_text())>100
            page=doc[0]; boxes=page.get_text('blocks'); width,height=page.rect.width,page.rect.height
            assert all(b[0]>=-1 and b[1]>=-1 and b[2]<=width+1 and b[3]<=height+1 for b in boxes)
            page.get_pixmap(matrix=pymupdf.Matrix(2,2),alpha=False).save(FIG/f'{name}_pdf_preview.png')
        records.append(dict(name=name,editable_svg_text_nodes=len(texts),pdf_selectable_text=True,pdf_text_within_page=True,
            export_sha256={ext:sha(FIG/f'{name}.{ext}') for ext in ('svg','pdf','png')}))
    qa=read(FIG/'QA.json'); qa.update(status='VERIFIED_AFTER_VISUAL_REVIEW' if args.approve_visual_review else 'RENDERED_PENDING_VISUAL_REVIEW',
        records=records,backend='Python/matplotlib + Python/PyMuPDF QA',
        visual_review='assistant inspected all PNG and PDF previews for clipping, overlap, legends and labels' if args.approve_visual_review else 'PENDING')
    write(FIG/'QA.json',qa); print(qa['status'])
if __name__=='__main__': main()
