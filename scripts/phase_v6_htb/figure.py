"""Create the compact stage-0 figure from the frozen small tables."""
from verify import OUT,rows


def select(sheet):
    return [r for r in rows(sheet) if (r["encoder"],r["rule"],r["score"])==("A0","bounded","P-RC")]


def main():
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="362" viewBox="0 0 1000 362">',
         '<rect width="1000" height="362" fill="#f7fafc"/>',
         '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#17334a">']
    def text(x,y,s,size=14,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{s}</text>')
    def line(x,y,u,v,color="#ccdae4",width=1):
        svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="{width}"/>')
    text(22,32,"全体回退风险随接受比例变化",19)
    text(521,32,"实际软门相对按前缀等均值收缩的误差差值",18)
    text(22,58,"五个种子分别算曲线再平均，越低越好")
    text(521,58,"负值表示门控更好，五个种子中有两个改善")
    vals=[r for r in select("curves") if r["seed"]=="mean"]
    def pos(v):
        return 280-(v-800)*3.8
    for val in range(800,851,10):
        y=pos(val)
        line(65,y,462,y)
        text(54,y+5,str(val),13,"end")
    for i in range(6):
        text(65+397*i/5,302,f"{i*20}%",13,"middle")
    for idx,(key,name,color) in enumerate([("random","随机顺序","#8495a6"),("risk","P-RC 排序","#00776c")]):
        points=" ".join(f'{65+397*float(r["coverage"]):.2f},{pos(float(r[key])):.2f}' for r in vals)
        svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="3" fill="none"/>')
        x=94+idx*175
        line(x,334,x+34,334,color,3)
        text(x+43,339,name)
    line(762,80,762,300,"#7590a3")
    for i,r in enumerate(select("soft")):
        delta=float(r["gate_minus_equal_S"])
        x=762+delta*2.2
        y=96+37*i
        text(522,y+5,"全体" if i==0 else r["seed"])
        line(762,y,x,y,"#a54421" if delta>0 else "#00776c",13)
        text(x+(7 if delta>0 else -7),y+5,f"{delta:+.2f}",13,"start" if delta>0 else "end")
    text(762,339,"Cell Change MSE × 10⁶",14,"middle")
    (OUT/"screen.svg").write_text("\n".join(svg+["</g></svg>"])+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
