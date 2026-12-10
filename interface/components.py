"""Small HTML building blocks for the interface (no Streamlit code, so they can be previewed and tested).

Colours: blue = lowers risk, red = raises risk (a colour-blind-safe pair); text always stays
dark grey, and every bar also carries a written label, so meaning never depends on colour alone.
"""
from html import escape

BLUE, RED = "#257de0", "#ec4647"
INK, INK_2, HAIRLINE, TRACK = "#191919", "#666666", "#e7e7e7", "#efefef"

STYLE = f"""
<style>
.gbm-card {{background:#fff;border:1px solid {HAIRLINE};border-radius:12px;padding:20px 22px;margin-bottom:14px;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;color:{INK};}}
.gbm-label {{font-size:13px;color:{INK_2};margin:0 0 4px;}}
.gbm-hero {{font-size:56px !important;font-weight:600;line-height:1.05;letter-spacing:-1px;margin:0;}}
.gbm-sub {{font-size:14px;color:{INK_2};margin:6px 0 16px;}}
.gbm-track {{position:relative;height:10px;background:{TRACK};border-radius:5px;margin:28px 0 6px;}}
.gbm-fill {{position:absolute;left:0;top:0;bottom:0;border-radius:5px;background:{INK};}}
.gbm-ref {{position:absolute;top:-6px;width:2px;height:22px;background:{INK_2};}}
.gbm-reflabel {{position:absolute;top:-24px;transform:translateX(-50%);font-size:12px;color:{INK_2};white-space:nowrap;}}
.gbm-scale {{display:flex;justify-content:space-between;font-size:12px;color:{INK_2};}}
.gbm-row {{display:grid;grid-template-columns:170px 1fr 1fr 92px;align-items:center;gap:0;padding:7px 0;
  border-top:1px solid {HAIRLINE};font-size:14px;}}
.gbm-row:first-of-type {{border-top:none;}}
.gbm-factor b {{font-weight:600;}} .gbm-factor span {{color:{INK_2};font-size:12px;display:block;}}
.gbm-half {{height:14px;display:flex;}} .gbm-half.left {{justify-content:flex-end;border-right:1px solid {INK_2};}}
.gbm-bar {{height:14px;}} .gbm-bar.down {{background:{BLUE};border-radius:4px 0 0 4px;}}
.gbm-bar.up {{background:{RED};border-radius:0 4px 4px 0;}}
.gbm-val {{text-align:right;font-variant-numeric:tabular-nums;}}
.gbm-legend {{display:flex;gap:18px;font-size:12px;color:{INK_2};margin:0 0 10px;}}
.gbm-legend i {{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px;}}
.gbm-notice {{background:#fff8e6;border:1px solid #f2d48a;border-left:4px solid #f2a600;border-radius:8px;
  padding:10px 14px;font-size:14px;color:{INK};margin-bottom:14px;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;}}
.gbm-tiles {{display:grid;grid-template-columns:1fr 1fr;gap:12px;}}
.gbm-tile {{border:1px solid {HAIRLINE};border-radius:10px;padding:12px 14px;}}
.gbm-tile .v {{font-size:22px;font-weight:600;}} .gbm-tile .k {{font-size:12px;color:{INK_2};}}
</style>
"""


def notice(text):
    return f'<div class="gbm-notice">⚠️ {text}</div>'


def risk_card(risk, reference, model_name):
    """Hero number plus a 0-100% track, with the training-cohort average marked for comparison."""
    pct, ref = round(risk * 100), round(reference * 100)
    return f"""
<div class="gbm-card">
  <div class="gbm-label">Estimated risk of death within 12 months of surgery</div>
  <div class="gbm-hero">{pct}%</div>
  <div class="gbm-sub">About {pct} in 100 similar patients would be expected to die within a year
     ({escape(model_name)}).</div>
  <div class="gbm-track" title="This patient: {pct}%">
    <div class="gbm-fill" style="width:{pct}%"></div>
    <div class="gbm-ref" style="left:calc({ref}% - 1px)" title="Training-cohort average: {ref}%"></div>
    <div class="gbm-reflabel" style="left:{ref}%">cohort average {ref}%</div>
  </div>
  <div class="gbm-scale"><span>0%</span><span>50%</span><span>100%</span></div>
</div>"""


# Plain-language wording for the coded values in predict.explain().
WORDS = {"F": "female", "M": "male", "GTR": "gross total", "non-GTR": "less than gross total",
         "methylated": "methylated", "unmethylated": "unmethylated", "unknown": "unknown"}


def describe(factor, value, reference):
    """E.g. 'age 72 vs median 64', 'male vs female'."""
    if str(value) == str(reference):
        return f"{WORDS.get(value, value)} (the comparison value)"
    if factor == "Age":
        return f"age {float(value):.0f} vs median {float(reference):.0f}"
    return f"{WORDS.get(value, value)} vs {WORDS.get(reference, reference)}"


def points(p):
    """Signed percentage points with a real minus sign; 'no effect' when the factor is at its reference."""
    if abs(p) < 0.05:
        return "no effect"
    return f"{'+' if p > 0 else '−'}{abs(p):.1f} pts"


def drivers(table):
    """Diverging bars: how many percentage points each factor adds (red, right) or removes (blue, left).

    `table` is the DataFrame returned by predict.explain().
    """
    pts = table["change in risk"] * 100
    scale = max(pts.abs().max(), 5)  # at least +/-5 points wide, so small effects don't look huge
    rows = []
    for (_, r), p in zip(table.iterrows(), pts):
        width = f"{abs(p) / scale * 100:.0f}%"
        left = f'<div class="gbm-bar down" style="width:{width}"></div>' if p < 0 else ""
        right = f'<div class="gbm-bar up" style="width:{width}"></div>' if p > 0 else ""
        word = "raises" if p > 0.05 else "lowers" if p < -0.05 else "no change"
        text = describe(r["factor"], r["value"], r["compared with"])
        tip = f"{r['factor']} ({text}): {word}" + ("" if word == "no change" else f" risk by {abs(p):.1f} points")
        rows.append(f"""
  <div class="gbm-row" title="{escape(tip)}">
    <div class="gbm-factor"><b>{escape(str(r['factor']))}</b><span>{escape(text)}</span></div>
    <div class="gbm-half left">{left}</div><div class="gbm-half">{right}</div>
    <div class="gbm-val">{points(p)}</div>
  </div>""")
    return f"""
<div class="gbm-card">
  <div class="gbm-label">What drives this estimate</div>
  <div class="gbm-legend"><span><i style="background:{BLUE}"></i>lowers risk</span>
    <span><i style="background:{RED}"></i>raises risk</span></div>
  {''.join(rows)}
  <div class="gbm-sub" style="margin:10px 0 0">Change in risk if only that factor were set to the comparison value.</div>
</div>"""


def reliability(auroc, oe):
    """auroc and oe are (estimate, 95% CI) pairs of strings, e.g. ("0.67", "0.60–0.73")."""
    return f"""
<div class="gbm-card">
  <div class="gbm-label">How reliable is this? (tested once on 326 patients from UCSF)</div>
  <div class="gbm-tiles">
    <div class="gbm-tile"><div class="v">{escape(auroc[0])}</div>
      <div class="k">AUROC (95% CI {escape(auroc[1])}): how well it ranks patients, 0.5 = coin flip, 1.0 = perfect</div></div>
    <div class="gbm-tile"><div class="v">{escape(oe[0])}</div>
      <div class="k">Observed / expected deaths (95% CI {escape(oe[1])}): 1.0 = predicted risks match reality</div></div>
  </div>
  <div class="gbm-sub" style="margin:12px 0 0">It separates patients only moderately well and does not use
     performance status (KPS), residual tumour volume or treatment received.</div>
</div>"""
