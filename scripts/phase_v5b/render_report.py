"""Create a self-contained HTML report from the audited V5b summary CSVs."""
from html import escape
from verify_results import DIR, PAIRS, ARMS, table, main as verify


def fmt(v):
    return f"{float(v):,.2f}".replace("-", "−")


def interval(row, col, lo, hi):
    return f'{fmt(row[col])} <small>[{fmt(row[lo])}, {fmt(row[hi])}]</small>'


def grid(header, rows):
    head = "".join(f"<th>{v}</th>" for v in header)
    body = "".join("<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in rows)
    return f'<div class="grid"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def scores(rows):
    names = dict(Train_578="全体 · 电池等权", **{"10_domains":"十域等权"},
                 core7_cell="重合七域 · 电池等权", core7_domain="重合七域 · 域等权",
                 other6_cell="其余六域 · 电池等权", other6_domain="其余六域 · 域等权")
    head = ["范围","电池 / 簇",*ARMS,*PAIRS]
    return grid(head, [[escape(names.get(r["scope"],r["scope"])), r["cells"]+" / "+r["groups"],
                        *[fmt(r[a]) for a in ARMS],
                        *[interval(r,p,p+"_lo",p+"_hi") for p in PAIRS]] for r in rows])


def plot(pair, total, parts):
    lines = [("全程",total[pair],total[pair+"_lo"],total[pair+"_hi"])]
    lines += [(r["band"],r["contribution"],r["lo"],r["hi"]) for r in parts]
    bound = max(abs(float(v)) for r in lines for v in r[1:])*1.04
    def x(v):
        return round(380+float(v)*250/bound,2)
    left, right = pair.split("-")
    pieces = [f'<svg role="img" aria-label="{pair} 跨度贡献及 95% 区间" viewBox="0 0 930 244">',
              '<path d="M380 27 V231" stroke="#8899a9" stroke-dasharray="3 3"/>',
              f'<text x="130" y="18">← {left} 误差更低</text><text x="380" y="18" text-anchor="middle">0</text>',
              f'<text x="630" y="18" text-anchor="end">{right} 误差更低 →</text>',
              '<text x="665" y="18">差值贡献及 95% 区间</text>']
    for i,(label,value,lo,hi) in enumerate(lines):
        y = 50+i*42
        color = "#16675c" if float(value)>0 else "#95421e"
        pieces += [f'<text x="5" y="{y+5}">{label}</text>',
                   f'<path d="M{x(lo)} {y} H{x(hi)}" stroke="#8099a7" stroke-width="3"/>',
                   f'<circle cx="{x(value)}" cy="{y}" r="6" fill="{color}"/>',
                   f'<text x="665" y="{y+5}">{fmt(value)} [{fmt(lo)}, {fmt(hi)}]</text>']
    return "".join(pieces)+"</svg>"


def build():
    verify()
    overall = table("overall")
    def full(name):
        return [r for r in table(name) if r["scope"]=="Train_578"]
    html = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ElectroSSM V5b · 未见工况下的递推增益</title>
<style>
*{box-sizing:border-box}body{margin:auto;background:#f5f7f8;color:#172d3f;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1230px;margin:auto;padding:3vw}h1{line-height:1.3;font-size:clamp(26px,3vw,39px);margin:10px 0}
h2{margin:34px 0 8px;font-size:22px}p{max-width:90ch}b,summary{color:#116258}
section{background:#fff;padding:16px 20px;border-left:4px solid #167b69}
.grid{overflow-x:auto;margin:12px 0}table{width:100%;border-collapse:collapse;background:white;
font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap}
th,td{text-align:right;padding:9px 11px;border-bottom:1px solid #dfe6eb}th{background:#213b4d;color:white}
td:first-child,th:first-child{text-align:left}tr:hover{background:#e8f4f2}
small{display:block;color:#516676;font-size:13px}details{margin:9px 0;background:white;padding:12px 18px}
summary{cursor:pointer;font-weight:650}svg{width:100%;min-width:720px;max-width:1040px;display:block;margin:auto}
text{font-size:15px;fill:#243e51;font-variant-numeric:tabular-nums}
@media print{body{background:white}main{padding:0}table,small{font-size:9pt}th,td{padding:4px}details{break-inside:avoid}}
</style><main><b>ElectroSSM V5b　/　Train_578　/　固定第 60 轮</b>
<h1>未见工况下，跨步递推的精度增益未获确认</h1>
<section>Local−A0 为 <strong>−17.86</strong>，配对 95% 区间为 <strong>[−141.39, 78.53]</strong>。
五个种子中仅 42 的 A0 优于 Local，十个域的该项区间均包含零。
逐点 MLP（G7）在五个种子上都取得最低的全体电池等权误差，但两项总体配对区间均包含零。</section>
<p>指标为 Cell Change MSE × 10⁶，越低越好。差值用左侧模型减右侧模型，正值有利于右侧。
先平均每颗电池的有效前缀，再按电池和种子等权。域等权行对各域均值等权。</p>
<h2>全体及预设子集</h2>""", scores(overall),
    """<p>重合七域包含 CALCE、HUST、ISU_ILCC、MATR、SNL、Stanford_2 和 Tongji。
其余六域去掉 Stanford_2。六域电池等权下 G7 相对两组的区间均低于零，改用域等权后均跨零。</p>
<h2>跨度贡献</h2><p>展开各对照可查看贡献和区间。零线左侧表示左侧模型误差更低。不同图使用各自的横轴尺度。
各段贡献以全程有效点数作分母，空段贡献记零。四项相加还原全程差值。</p>"""]
    for i,pair in enumerate(PAIRS):
        rows = [r for r in full("bands") if r["comparison"]==pair]
        html.append(('<details open>' if i<2 else '<details>')+f'<summary>{pair}</summary><div class="grid">'+
                    plot(pair,overall[0],rows)+"</div></details>")
    html += ["""<p>G7−A0 的差距集中在未来第 1,001 圈起。该段贡献为 −175.48，仅覆盖 5 个域的 115 颗电池。
该段中 SNL 的 7 颗电池只来自 2 个工况，按全体电池权重贡献约 −118.85。跨度分析仅用于描述，不据此改变窗口。</p>
<h2>区间内条件误差</h2><p>下表仅平均覆盖对应区间的前缀和电池，分母与贡献图不同，二者的差值方向可以不同。</p>""",
             grid(["未来圈次","电池","工况","域",*ARMS],[[r["band"],r["cells"],r["groups"],r["domains"],
                  *[fmt(r[a]) for a in ARMS]] for r in rows]),
             "<h2>各域</h2>", scores(table("by_domain")),
             """<p>按全程误差的电池权重分解，SNL 对 G7−A0 总差值贡献 −131.95，RWTH 对 Local−A0 贡献 −16.48。
RWTH 和 UL_PUR 各只有一个工况簇，区间只能反映种子变化。分域和跨度区间未做多重比较校正。</p>
<h2>末轮分种子结果</h2>""",
             grid(["种子",*ARMS,*PAIRS],[[r["seed"],*[fmt(r[a]) for a in (*ARMS,*PAIRS)]] for r in full("seeds")]),
             "<h2>训练与折外误差</h2>",
             grid(["轮次","样本",*ARMS,*PAIRS],[[r["epoch"],"折内训练" if r["split"]=="train" else "折外",
                  *[fmt(r[a]) for a in (*ARMS,*PAIRS)]] for r in full("epochs") if r["seed"]=="mean"]),
             """<p>A0 的训练误差从 561.37 降至 229.72，折外误差从 882.88 升至 1,000.25。
中途轮次只用于观察训练与泛化的差异，未据此挑选模型。</p>
<h2>证据边界</h2><p>训练集共 578 颗电池、271 个老化工况簇。五折按工况留出，原记录可核对 568 颗，另 10 颗按原规则重建。
每折独立拟合预处理。四个前缀共 2,309 个有效组合。工况簇与种子配对重抽 10,000 次，域等权时按域分层抽簇。
区间仅描述固定分折。RC 输入与区域读出仍提供历史信息。结果不能单独判定顺序敏感性、输入依赖衰减、长程记忆或全新化学体系泛化。</p>
<small>PCSA · 3abf27c498d915f23182c2d151b2a33c0530772c · 75 个训练单元全部通过核验</small></main></html>"""]
    (DIR/"V5b.html").write_text("\n".join(html), encoding="utf-8")


if __name__ == "__main__":
    build()
