"""Python-only rendering and structural QA of exported M2 figures."""
import xml.etree.ElementTree as ET
from PIL import Image
import pymupdf
from verify_m2_delivery import ROOT,read,write,sha
FIG=ROOT/'report/figures/m2_trend_horizon_transfer'
def main():
    quality=[]
    for pdf in sorted(FIG.glob('*.pdf')):
        svg=pdf.with_suffix('.svg');png=pdf.with_suffix('.png');xml=ET.parse(svg)
        text_nodes=sum(e.tag.endswith('}text') for e in xml.iter());assert text_nodes>=20
        im=Image.open(png);assert min(im.info['dpi'])>=299 and im.width>1500
        doc=pymupdf.open(pdf);assert len(doc)==1;page=doc[0];texts=page.get_text('dict')['blocks'];spans=[]
        for block in texts:
            for line in block.get('lines',[]): spans.extend(line['spans'])
        assert len(spans)>=20 and len(page.get_fonts())>=1
        for s in spans:
            x0,y0,x1,y1=s['bbox'];assert x0>=-.1 and y0>=-.1 and x1<=page.rect.width+.1 and y1<=page.rect.height+.1,(pdf.name,s['text'],s['bbox'],page.rect)
        preview=FIG/(pdf.stem+'_pdf_render.png');page.get_pixmap(matrix=pymupdf.Matrix(2,2),alpha=False).save(preview)
        quality.append({'figure':pdf.stem,'SVG_text_nodes':text_nodes,'PDF_text_spans':len(spans),'embedded_font_count':len(page.get_fonts()),
            'PNG_dimensions':list(im.size),'PNG_dpi':list(im.info['dpi']),'PDF_render_sha256':sha(preview),'text_clipped_at_page_boundary':False})
        doc.close()
    qa=read(FIG/'QA.json');qa.update(status='STRUCTURAL_PASS_PENDING_VISUAL_REVIEW',backend='Python/PyMuPDF',figures=quality)
    write(FIG/'QA.json',qa);print('PDF rendered and editable-text/DPI/boundary checks PASS for',len(quality),'figures')
if __name__=='__main__':main()
