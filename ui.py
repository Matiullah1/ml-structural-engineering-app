"""Style, result cards and engineering drawings of the web applications."""
import base64

import altair as alt
import cv2
import numpy as np
import streamlit as st

INK, GREY, ML, EQ = "#1d2733", "#5b6673", "#8a1538", "#1f6f8b"      # ML = model, EQ = engineering equation

CSS = """
.block-container {max-width: 1240px; padding-top: 5rem; padding-bottom: 2rem}
.lead {color: #5b6673; font-size: 1.05rem; max-width: 46rem; margin: -.4rem 0 .4rem; line-height: 1.5}
[class*="st-key-card"] {background: #fff}
[class*="st-key-card"] [data-testid="stMarkdownContainer"]:not(:has(h3)) {margin-bottom: 0}
[data-testid="stHeader"] {background: #fff; border-bottom: 1px solid #d5d9de}
.thumb {height: 170px; width: 100%; object-fit: contain; display: block}
.thumb.photo {object-fit: cover; border-radius: 6px}
.vals {display: flex; flex-wrap: wrap; gap: .8rem 3rem; align-items: flex-start}
.lab {color: #5b6673; font-size: .95rem; font-weight: 500}
.val {font-size: 3rem; font-weight: 700; line-height: 1.1; font-variant-numeric: tabular-nums}
.val.second {font-size: 2rem; font-weight: 600; line-height: 1.65}
.val span {font-size: 1.15rem; font-weight: 500; margin-left: .3rem}
.note {color: #5b6673; font-size: .95rem; line-height: 1.5; margin-top: .6rem}
.scale {position: relative; height: 74px; margin: .9rem .2rem 0}
.scale .track {position: absolute; top: 34px; left: 0; right: 0; height: 8px; border-radius: 4px; background: #e6e9ec}
.scale .band {position: absolute; top: 34px; height: 8px; border-radius: 4px; background: #d7a3b3}
.scale .mark {position: absolute; top: 27px; width: 4px; height: 22px; border-radius: 2px; transform: translateX(-2px)}
.scale .txt {position: absolute; font-size: .85rem; font-weight: 600; white-space: nowrap}
.scale .end {position: absolute; top: 52px; font-size: .8rem; color: #5b6673}
.mix {display: flex; height: 46px; border-radius: 6px; overflow: hidden; gap: 2px}
.keys {display: flex; flex-wrap: wrap; gap: .25rem 1.1rem; font-size: .88rem; margin-top: .6rem}
.keys i, .tab i {display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: .4rem}
.bars {display: grid; grid-template-columns: max-content 1fr 3rem; gap: .55rem .9rem; align-items: center; margin-top: .9rem}
.bars .b {height: 16px; border-radius: 3px; background: #e6e9ec; overflow: hidden}
.bars .b div {height: 100%; border-radius: 3px}
.bars .n {text-align: right; font-weight: 600; font-variant-numeric: tabular-nums}
.tab {width: 100%; border-collapse: collapse; font-size: .98rem}
.tab th {text-align: left; color: #5b6673; font-weight: 500; font-size: .9rem; border: 0; border-bottom: 1px solid #d5d9de; padding: .45rem .5rem .45rem 0}
.tab td {border: 0; border-bottom: 1px solid #eceef0; padding: .55rem .5rem .55rem 0}
.tab tr:last-child td {border-bottom: 0}
.tab .r {text-align: right; font-variant-numeric: tabular-nums}
.pic {width: 100%; border-radius: 6px; display: block}
.cap {font-size: .92rem; font-weight: 500; margin: 0 0 .4rem}
.foot {border-top: 1px solid #d5d9de; color: #5b6673; font-size: .88rem; padding-top: .9rem; margin-top: 1.5rem}
"""


def html(text):
    st.markdown(text, unsafe_allow_html=True)


def style():
    st.html(f"<style>{CSS}</style>")


def title(name, text):
    st.title(name, anchor=False)
    html(f"<div class='lead'>{text}</div>")


def card(name):
    return st.container(border=True, key=f"card_{name}")


def examples(sets):
    """Buttons that fill all inputs of a page with the values of an example."""
    for k, v in next(iter(sets.values())).items():
        st.session_state.setdefault(k, v)
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        for name, values in sets.items():
            st.button(name, on_click=st.session_state.update, args=(values,), help="Fill in the values of this example")


def number(place, label, key, low, high, step, **k):
    return place.number_input(label, low, high, step=step, key=key, format="%.0f" if float(step).is_integer() else "%.1f", **k)


def value(label, number, unit="", color=ML, second=False):
    return (f"<div><div class='lab'>{label}</div><div class='val{' second' if second else ''}' style='color:{color}'>"
            f"{number}<span>{unit}</span></div></div>")


def values(*parts):
    html("<div class='vals'>" + "".join(parts) + "</div>")


def scale(y, lo, hi, top, unit, other=None, other_name=""):
    """Horizontal scale with the prediction, its likely range and, if given, the value of an equation."""
    at = lambda v: 100 * min(max(v / top, 0), 1)
    side = lambda v: "transform:translateX(-100%);margin-left:2px" if at(v) > 55 else "margin-left:-2px"
    t = (f"<div class='scale'><div class='track'></div><div class='band' style='left:{at(lo):.1f}%;width:{at(hi) - at(lo):.1f}%'></div>"
         f"<div class='mark' style='left:{at(y):.1f}%;background:{ML}'></div>"
         f"<div class='txt' style='left:{at(y):.1f}%;top:2px;color:{ML};{side(y)}'>Model: likely {lo:.0f} to {hi:.0f} {unit}</div>")
    if other is not None:
        t += (f"<div class='mark' style='left:{at(other):.1f}%;background:{EQ}'></div>"
              f"<div class='txt' style='left:{at(other):.1f}%;top:52px;color:{EQ};{side(other)}'>{other_name}</div>")
    else:
        t += f"<div class='end' style='left:0'>0</div><div class='end' style='right:0'>{top:.0f} {unit}</div>"
    html(t + "</div>")


def bars(rows):
    """Rows of (name, share from 0 to 1, colour)."""
    html("<div class='bars'>" + "".join(
        f"<div>{n}</div><div class='b'><div style='width:{100 * p:.1f}%;background:{c}'></div></div><div class='n'>{100 * p:.0f}%</div>"
        for n, p, c in rows) + "</div>")


def table(head, rows, right=()):
    cell = lambda tag, i, x: f"<{tag} class='r'>{x}</{tag}>" if i in right else f"<{tag}>{x}</{tag}>"
    html("<table class='tab'><tr>" + "".join(cell("th", i, x) for i, x in enumerate(head)) + "</tr>"
         + "".join("<tr>" + "".join(cell("td", i, x) for i, x in enumerate(r)) + "</tr>" for r in rows) + "</table>")


def picture(photo, caption):
    data = base64.b64encode(cv2.imencode(".jpg", photo[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
    html(f"<div class='cap'>{caption}</div><img class='pic' alt='{caption}' src='data:image/jpeg;base64,{data}'>")


def chart(c, height=270):
    st.altair_chart(c.properties(height=height, background="transparent").configure_view(strokeWidth=0)
                    .configure_axis(gridColor="#e6e9ec", labelColor=GREY, titleColor=GREY, labelFontSize=12, titleFontSize=13,
                                    titleFontWeight="normal", domainColor="#b9c0c7")
                    .configure_legend(labelFontSize=13, labelColor=INK, orient="top", title=None), width="stretch", theme=None)


def outside(info, v):
    """Warn when an input is outside the laboratory tests that were used for training."""
    limits = info["range"]
    bad = [f"{k}: {x:.3g} (tests: {limits[k][0]:.3g} to {limits[k][2]:.3g})" for k, x in v.items()
           if k in limits and not limits[k][0] - 1e-9 <= x <= limits[k][2] + 1e-9]
    if bad:
        st.warning("These values are outside the laboratory tests, so the prediction is not reliable:\n\n- " + "\n- ".join(bad))


# ---------------------------------------------------------------- drawings
def _svg(w, h, body, alt_text, view=None):
    """Show a drawing. With view (x, y, width, height), show only that part as a small picture."""
    tip = "".join(f"<marker id='{i}' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='{m}' markerHeight='{m}' orient='auto-start-reverse'>"
                  f"<path d='M0 0 L10 5 L0 10z' fill='{c}'/></marker>" for i, c, m in (("a", GREY, 7), ("f", ML, 5)))
    s = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='{' '.join(map(str, view or (0, 0, w, h)))}' font-family='IBM Plex Sans, Segoe UI, Arial, sans-serif' "
         f"font-size='14' fill='{INK}'><defs>{tip}</defs>{body}</svg>")
    html(f"<img class='{'thumb' if view else 'pic'}' alt='{alt_text}' src='data:image/svg+xml;base64,{base64.b64encode(s.encode()).decode()}'>")


def _dim(x0, y0, x1, y1, text, tx, ty, anchor="middle"):
    return (f"<line x1='{x0:.1f}' y1='{y0:.1f}' x2='{x1:.1f}' y2='{y1:.1f}' stroke='{GREY}' marker-start='url(#a)' marker-end='url(#a)'/>"
            f"<text x='{tx:.1f}' y='{ty:.1f}' text-anchor='{anchor}' fill='{GREY}'>{text}</text>")


def _force(x0, y0, x1, y1, text, tx, ty, anchor="middle"):
    return (f"<line x1='{x0:.1f}' y1='{y0:.1f}' x2='{x1:.1f}' y2='{y1:.1f}' stroke='{ML}' stroke-width='2.5' marker-end='url(#f)'/>"
            f"<text x='{tx:.1f}' y='{ty:.1f}' text-anchor='{anchor}' fill='{ML}' font-weight='600'>{text}</text>")


def draw_beam(b, d, ratio, ad, view=None):
    """Side view and cross section of a beam without stirrups, both in true proportions."""
    h = 1.12 * d
    k = min(400 / ((2 * ad + 1.6) * d), 105 / h)                       # pixels per mm, side view
    H, a, end = h * k, ad * d * k, .3 * d * k
    W = 2 * a + d * k + 2 * end
    x, y = 20 + (410 - W) / 2, 62
    s0, p0, p1, s1 = x + end, x + end + a, x + W - end - a, x + W - end
    t = f"<rect x='{x:.1f}' y='{y}' width='{W:.1f}' height='{H:.1f}' fill='#dfe3e6' stroke='{INK}'/>"
    t += f"<line x1='{x + 4:.1f}' x2='{x + W - 4:.1f}' y1='{y + d * k:.1f}' y2='{y + d * k:.1f}' stroke='{INK}' stroke-width='2.5'/>"
    t += (f"<path d='M{s0 + .12 * a:.1f} {y + d * k:.1f} Q{s0 + .55 * a:.1f} {y + .62 * H:.1f} {p0 - .04 * a:.1f} {y + 2:.1f}' fill='none' "
          f"stroke='{ML}' stroke-width='2' stroke-dasharray='5 4'/>")
    for s in (s0, s1):
        t += f"<path d='M{s:.1f} {y + H:.1f} l-9 15 h18z' fill='{INK}'/>"
    t += _force(p0, 26, p0, y - 2, "V", p0 - 10, 38, "end") + _force(p1, 26, p1, y - 2, "V", p1 + 10, 38, "start")
    t += _dim(s0, y + H + 30, p0, y + H + 30, f"a = {ad * d:.0f} mm", (s0 + p0) / 2, y + H + 48)
    q = min(110 / h, 125 / b)                                           # cross section
    X, Y, Bw, Hh = 520 + (125 - b * q) / 2, 62, b * q, h * q
    n, r = (2 if b < 200 else 3 if b < 400 else 4 if b < 900 else 7), min(max(np.sqrt(ratio) * 3.2, 2), .12 * Hh + 1)
    t += f"<rect x='{X:.1f}' y='{Y}' width='{Bw:.1f}' height='{Hh:.1f}' fill='#dfe3e6' stroke='{INK}'/>"
    for i in range(n):
        t += f"<circle cx='{X + Bw * (.14 + .72 * i / (n - 1)):.1f}' cy='{Y + d * q:.1f}' r='{r:.1f}' fill='{INK}'/>"
    t += _dim(X, Y - 14, X + Bw, Y - 14, f"b = {b:.0f} mm", X + Bw / 2, Y - 24)
    t += _dim(X - 14, Y, X - 14, Y + d * q, f"d = {d:.0f}", X - 20, Y + d * q / 2 + 4, "end")
    _svg(670, 245, t + "<text x='225' y='240' text-anchor='middle'>Side view</text><text x='582' y='240' text-anchor='middle'>Cross section</text>",
         "Drawing of the beam", view)


def draw_column(circular, D, B, L, s, legs, view=None):
    """Side view and cross section of a cantilever column, both in true proportions."""
    k = min(205 / L, 150 / D)
    w, h = D * k, L * k
    x, base = 165 - w / 2, 262
    foot = min(max(w, 60), 150)
    t = f"<rect x='{165 - foot:.1f}' y='{base}' width='{2 * foot:.1f}' height='22' fill='#b9c0c7' stroke='{INK}'/>"
    t += f"<rect x='{x:.1f}' y='{base - h:.1f}' width='{w:.1f}' height='{h:.1f}' fill='#dfe3e6' stroke='{INK}'/>"
    for q in (.1, .9):
        t += f"<line x1='{x + q * w:.1f}' x2='{x + q * w:.1f}' y1='{base - h + 3:.1f}' y2='{base + 14}' stroke='{INK}' stroke-width='2'/>"
    step = max(s * k, 3.5)                                              # closer hoops cannot be seen
    for y in np.arange(base - step / 2, base - h + 2, -step):
        t += f"<line x1='{x + .07 * w:.1f}' x2='{x + .93 * w:.1f}' y1='{y:.1f}' y2='{y:.1f}' stroke='{EQ}' stroke-width='1.2'/>"
    t += _force(165, base - h - 34, 165, base - h - 2, "P", 175, base - h - 18, "start")
    t += _force(x - 46, base - h + 8, x - 3, base - h + 8, "V", x - 52, base - h + 13, "end")
    t += _dim(x + w + 18, base - h, x + w + 18, base, f"L = {L:.0f} mm", x + w + 26, base - h / 2 + 4, "start")
    q = 120 / max(B, D)
    bw, dh = D * q, B * q
    X, Y = 500 - bw / 2, 140 - dh / 2
    if circular:
        t += (f"<circle cx='500' cy='140' r='{bw / 2:.1f}' fill='#dfe3e6' stroke='{INK}'/>"
              f"<circle cx='500' cy='140' r='{.42 * bw:.1f}' fill='none' stroke='{EQ}' stroke-width='2.5'/>")
        for i in range(8):
            t += f"<circle cx='{500 + .375 * bw * np.cos(i * np.pi / 4):.1f}' cy='{140 + .375 * bw * np.sin(i * np.pi / 4):.1f}' r='4' fill='{INK}'/>"
    else:
        m = .09 * min(bw, dh)
        t += f"<rect x='{X:.1f}' y='{Y:.1f}' width='{bw:.1f}' height='{dh:.1f}' fill='#dfe3e6' stroke='{INK}'/>"
        for i in range(legs):                                           # hoop legs parallel to the load
            y = Y + m + (dh - 2 * m) * i / (legs - 1)
            t += f"<line x1='{X + m:.1f}' x2='{X + bw - m:.1f}' y1='{y:.1f}' y2='{y:.1f}' stroke='{EQ}' stroke-width='2.5'/>"
        t += "".join(f"<line x1='{z:.1f}' x2='{z:.1f}' y1='{Y + m:.1f}' y2='{Y + dh - m:.1f}' stroke='{EQ}' stroke-width='2.5'/>" for z in (X + m, X + bw - m))
        t += "".join(f"<circle cx='{z:.1f}' cy='{v:.1f}' r='4' fill='{INK}'/>" for z in (X + m + 5, X + bw - m - 5) for v in (Y + m + 5, Y + dh / 2, Y + dh - m - 5))
        t += _dim(X + bw + 16, Y, X + bw + 16, Y + dh, f"{B:.0f} mm", X + bw + 24, 145, "start")
    t += _dim(X, Y + dh + 16, X + bw, Y + dh + 16, f"{D:.0f} mm", 500, Y + dh + 34)
    _svg(670, 310, t + "<text x='165' y='304' text-anchor='middle'>Side view</text><text x='500' y='304' text-anchor='middle'>Cross section</text>",
         "Drawing of the column", view)


def draw_cube():
    """Concrete cube in a compression test."""
    t = (f"<path d='M60 60 l26 -22 h100 v100 l-26 22z' fill='#c3c9ce' stroke='{INK}'/><path d='M60 60 l26 -22 h100 l-26 22z' fill='#eceff1' stroke='{INK}'/>"
         f"<rect x='60' y='60' width='100' height='100' fill='#dfe3e6' stroke='{INK}'/>")
    for x, y, r in ((78, 82, 7), (104, 74, 4), (130, 92, 9), (90, 112, 10), (118, 122, 6), (143, 138, 8), (76, 142, 6), (108, 146, 5), (146, 70, 4)):
        t += f"<circle cx='{x}' cy='{y}' r='{r}' fill='#8c7b68'/>"
    _svg(250, 210, t + _force(123, 8, 123, 44, "", 0, 0) + _force(110, 202, 110, 166, "", 0, 0), "Concrete cube in a compression test", (0, 4, 250, 202))


def thumb(path):
    html(f"<img class='thumb photo' alt='Damaged concrete' src='data:image/jpeg;base64,{base64.b64encode(path.read_bytes()).decode()}'>")


MIX = [("Cement", "#6f7780"), ("Slag", "#a9b0b7"), ("Fly ash", "#c9b79c"), ("Water", "#1f6f8b"), ("Superplasticizer", "#8a1538"),
       ("Coarse aggregate", "#8c7b68"), ("Fine aggregate", "#d8c8a8")]


def draw_mix(v):
    used = [(n, c, v[n]) for n, c in MIX if v[n] > 0]
    html("<div class='mix'>" + "".join(f"<div style='flex:{q} 0 2px;background:{c}' title='{n}'></div>" for n, c, q in used) + "</div><div class='keys'>"
         + "".join(f"<span><i style='background:{c}'></i>{n} {q:.0f}</span>" for n, c, q in used) + "</div>")
