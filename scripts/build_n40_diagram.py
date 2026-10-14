"""Editable draw.io XML; Markdown companion uses Mermaid without a CLI."""
from pathlib import Path
import xml.etree.ElementTree as E
ROOT=Path(__file__).resolve().parents[1]


def main():
    mx=E.Element('mxfile',host='drawio',version='26.0.0')
    diagram=E.SubElement(mx,'diagram',name='N40 prefix adaptive refinement')
    graph=E.SubElement(diagram,'mxGraphModel',dx='1800',dy='720',grid='1',gridSize='10',page='1',pageWidth='1800',pageHeight='720')
    root=E.SubElement(graph,'root');E.SubElement(root,'mxCell',id='0');E.SubElement(root,'mxCell',id='1',parent='0')
    nodes=[('2','RAW + SOH\n100 cycles',40,240,150,80,False),
        ('3','Original GlobalConv\n4 history Transformer blocks',230,240,200,80,False),
        ('4','History mean p\n[B,128]',470,240,130,80,False),
        ('5','Original D0 coarse\n[B,128]',650,100,190,80,False),
        ('6','Fixed time coordinates\n[128,3]',470,20,170,70,False),
        ('7','Prefix + time router\n[B,128,2]',650,440,190,80,True),
        ('8','Implicit + coarse preview\n[B,128,96]',890,100,230,80,True),
        ('9','Joint FiLM\nFuture interaction\nZero readout',1160,90,170,100,True),
        ('10','Coarse-conditioned MLP\nPre-GELU [B,243]',890,250,230,80,True),
        ('11','MLP FiLM + GELU\nZero readout',1160,250,170,80,True),
        ('12','Coarse + weighted corrections\n+ observed SOH100',1380,190,240,120,False),
        ('13','Full future SOH\nOriginal interpolation',1660,210,160,80,False),
        ('14','Observed anchor\nSOH100',1380,420,190,80,False)]
    for identifier,label,x,y,w,h,new in nodes:
        color,stroke=('#dae8fc','#6c8ebf') if new else ('#f5f5f5','#666666')
        cell=E.SubElement(root,'mxCell',id=identifier,value=label,
            style=f'rounded=1;whiteSpace=wrap;html=1;fillColor={color};strokeColor={stroke};fontSize=14;',vertex='1',parent='1')
        E.SubElement(cell,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
    edges=[('2','3',[]),('3','4',[]),('4','5',[(620,200)]),('4','7',[(620,480)]),
        ('4','10',[]),('5','8',[]),('5','10',[(860,180),(860,290)]),
        ('6','7',[(650,55),(650,420)]),('6','8',[(860,55),(1005,55)]),
        ('8','9',[]),('10','11',[]),('7','9',[(860,480),(860,20),(1245,20)]),
        ('7','11',[(1140,480),(1140,290)]),('9','12',[]),('11','12',[]),
        ('5','12',[(850,70),(1500,70)]),('7','12',[(840,550),(1640,550),(1640,350),(1500,350)]),
        ('14','12',[]),('12','13',[])]
    for number,(source,target,points) in enumerate(edges,20):
        cell=E.SubElement(root,'mxCell',id=str(number),value='',source=source,target=target,edge='1',parent='1',
            style='edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;html=1;endArrow=block;')
        geometry=E.SubElement(cell,'mxGeometry',relative='1',attrib={'as':'geometry'})
        if points:
            array=E.SubElement(geometry,'Array',attrib={'as':'points'})
            for x,y in points:E.SubElement(array,'mxPoint',x=str(x),y=str(y))
    E.indent(mx)
    E.ElementTree(mx).write(ROOT/'report/n40/architecture.drawio',encoding='utf-8',xml_declaration=True)


if __name__=='__main__':main()
