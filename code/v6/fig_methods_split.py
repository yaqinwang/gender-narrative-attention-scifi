"""Figures 1 and 2 of the DSH paper (Methods), split from the earlier fig_subject_sequence.py (branch fig1-sequence).

Figure 1 (Sections 2.2-2.3): three corpus sentences with every gendered subject that is extracted and coded F or M.
    Revised 15 Nov 2026 (branch fig1-every-subject): the Paladin sentence shows both subjects, She and she (F F);
    earlier it showed only the first, which read as if the second were not extracted. Figure 2 is unchanged.
Figure 2 (Section 2.5): one chapter (Le Territoire humain, ch. 13) as a sequence of codes.
    (a) the first three episodes, enlarged;
    (b) the whole chapter in its observed order and in one random order of the same subjects, with mean episode lengths.
    The random order is "Random order 1" of the earlier chapter figure (code/06_analysis/figures_v5_r2.py:
    numpy default_rng(20261023), first permutation), so it matches results/v6/figures_v5_r2_notes.csv.

Style, colours and fonts as approved for fig_subject_sequence.py. Every value comes from the frozen v6 data; the
script stops if an example or a value no longer matches.

Usage (from the repo root):
    python code/v6/fig_methods_split.py data/final/gendered_all_corrected_v6.zip results/v6_fig1_fig2

Outputs: fig1_extraction.{png,pdf,html}, fig2_sequence.{png,pdf,html}, fig_methods_values.json.
Requirements: pandas, numpy, playwright (Python) with Chromium; fonts Liberation Sans/Serif, Noto Sans/Serif CJK SC.
"""
import hashlib, html, itertools, json, pathlib, sys, zipfile
import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright

DATA = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2])
FONTS = ["Liberation Sans", "Liberation Serif", "Noto Sans CJK SC", "Noto Serif CJK SC"]
SEED = 20261023                      # eb.SEED; first permutation = "Random order 1" of the earlier chapter figure

with zipfile.ZipFile(DATA) as z:
    (name,) = z.namelist()
    raw = z.read(name)
sha = hashlib.sha256(raw).hexdigest()
d = pd.read_csv(pd.io.common.BytesIO(raw), low_memory=False)


def sentence_rows(chapter, sent_id):
    return d[(d.chapter_file == chapter) & (d.sent_id == sent_id)].sort_values("token_id")


CSS_BASE = """body{margin:0;background:#fff;font-family:'Liberation Sans','Noto Sans CJK SC';color:#222}
.h{font-weight:bold;font-size:14px;margin:0 0 8px}
.c.F,.k.F{background:#7F77DD} .c.M,.k.M{background:#1D9E75}
.leg{font-size:11px;color:#555;margin-top:6px;display:flex;gap:14px;align-items:center}
.k{display:inline-block;width:12px;height:12px;vertical-align:-2px;margin-right:4px}"""

# ================================================================ Figure 1: extraction and coding
examples, ex_values = [], []
r = sentence_rows("f_paladin_ch1", 14)
assert list(r.subject_form) == ["She", "she"] and list(r.gender_final) == ["F", "F"], \
    "Paladin example changed: expected two subjects, She and she, both F"
s = html.escape(r.iloc[0].sentence)
s = s.replace("She", '<b class="F u">She</b>', 1).replace(" she ", ' <b class="F u">she</b> ', 1)
examples.append((s, "<i>Paladin of Souls</i> · two pronoun subjects, both coded F · "
                    "in the sequence (Figure 2) only the first is used", "".join(r.gender_final)))

r = sentence_rows("m_aqua_ch82", 114); first = r.iloc[0]
assert first.subject_form == "il" and first.gender_final == "M", "AquaTM example changed"
assert len(r) == 1, "AquaTM: impersonal 'il y a' should not be in the data"
s = html.escape(first.sentence)
s = s.replace("il y a", "<s>il y a</s>", 1).replace("mais il", 'mais <b class="M u">il</b>', 1)
examples.append((s, "<i>AquaTM</i> · impersonal <i>il y a</i> is not counted · pronoun <i>il</i> → M",
                 first.gender_final))

r = sentence_rows("f_2037huaxue_ch1", 6); first = r.iloc[0]
assert first.subject_span == "沈天心" and first.gender_final == "F" and first.gender_source == "name", \
    "2037 example changed"
s = first.sentence.replace(" ", "").replace("沈天心", '<b class="F u">沈天心</b>', 1)
examples.append((s, "<span class='zh'>2037化学笔记</span> · name <span class='zh'>沈天心</span> "
                    "(gazetteer) → F", first.gender_final))

for ch, sid in [("f_paladin_ch1", 14), ("m_aqua_ch82", 114), ("f_2037huaxue_ch1", 6)]:
    rr = sentence_rows(ch, sid)
    ex_values.append({"chapter_file": ch, "sent_id": int(sid), "sentence": rr.iloc[0].sentence,
                      "rows": rr[["token_id", "subject_form", "subject_span",
                                  "gender_source", "gender_final"]].astype(str).to_dict("records")})

W1 = 760
rows_a = "".join(f'<div class="ex"><div><div class="s">{s}</div><div class="n">{n}</div></div>'
                 '<div class="chips">' + "".join(f'<div class="chip {c}">{c}</div>' for c in codes) + '</div></div>'
                 for s, n, codes in examples)
page1 = f"""<!doctype html><meta charset="utf-8"><style>{CSS_BASE}
#fig{{width:{W1}px;padding:18px 20px 8px}}
.ex{{display:flex;justify-content:space-between;align-items:center;margin:0 0 10px}}
.s{{font-size:15px;font-family:'Liberation Serif','Noto Serif CJK SC'}}
.n{{font-size:11.5px;color:#555;margin-top:2px}}
.zh{{font-family:'Noto Sans CJK SC'}}
b.F,span.F{{color:#534AB7}} b.M{{color:#0F6E56}} .u{{text-decoration:underline}} s{{color:#888}}
.chips{{display:flex;gap:4px;flex:none;margin-left:12px}}
.chip{{width:34px;height:24px;line-height:24px;text-align:center;font-weight:bold;font-size:13px;border-radius:3px;flex:none}}
.chip.F{{background:#EEEDFE;color:#3C3489;border:1px solid #534AB7}}
.chip.M{{background:#E1F5EE;color:#085041;border:1px solid #0F6E56}}
</style><div id="fig">{rows_a}</div>"""

# ================================================================ Figure 2: one chapter as a sequence
CH = "m_le_territoire_ch13"
c = d[(d.chapter_file == CH) & d.gender_final.isin(["F", "M"])]
c = c.sort_values(["sent_id", "token_id"]).drop_duplicates("sent_id")    # first gendered subject per sentence
seq = "".join(c.gender_final)
N, NF = len(seq), seq.count("F")
f = (np.array(list(seq)) == "F").astype(np.int8)
rnd = "".join("F" if x else "M" for x in np.random.default_rng(SEED).permutation(f))


def runs(sq):
    return [(k, len(list(g))) for k, g in itertools.groupby(sq)]


def mean_len(sq, G):
    l = [n for k, n in runs(sq) if k == G]
    return sum(l) / len(l)


obs_runs, rnd_runs = runs(seq), runs(rnd)
mFo, mMo, mFr, mMr = mean_len(seq, "F"), mean_len(seq, "M"), mean_len(rnd, "F"), mean_len(rnd, "M")
# must match the earlier chapter figure (results/v6/figures_v5_r2_notes.csv)
assert (round(mFo, 2), round(mMo, 2)) == (3.86, 17.50), (mFo, mMo)
assert (round(mFr, 2), round(mMr, 2)) == (1.08, 5.38), (mFr, mMr)

ZOOM_EP = 3
Z = sum(n for _, n in obs_runs[:ZOOM_EP])
W2, LABW, RW = 760, 96, 112                     # figure width, left label column, right value column
SW = W2 - LABW - RW                             # strip width
cw = SW / N
zw = W2 / Z


def strip(rs, mark=False):
    cells = "".join(f'<div class="c {g}" style="width:{n*cw:.3f}px"></div>' for g, n in rs)
    m = f'<div class="mark" style="width:{Z*cw:.2f}px"></div>' if mark else ""
    return f'<div class="strip">{cells}{m}</div>'


zcells = "".join(f'<div class="z {g}" style="width:{zw:.3f}px">{g}</div>' for g in seq[:Z])
br, x = [], 0
for i, (g, n) in enumerate(obs_runs[:ZOOM_EP], 1):
    br.append(f'<div class="br {g}" style="left:{x*zw+2:.2f}px;width:{n*zw-4:.2f}px"><span>Episode {i}: {n} {g}</span></div>')
    x += n

mark_l, mark_r = LABW, LABW + Z * cw            # x of the box in the observed strip
page2 = f"""<!doctype html><meta charset="utf-8"><style>{CSS_BASE}
#fig{{width:{W2}px;padding:18px 20px 14px}}
.sub{{font-size:11.5px;color:#555;margin:-4px 0 10px}}
.zl{{font-size:11.5px;color:#555;margin:0 0 2px}}
.zoom{{display:flex;outline:2px solid #222}}
.z{{height:24px;line-height:24px;text-align:center;font-size:10px;box-sizing:border-box;border:0.5px solid #fff;color:#fff}}
.z.F{{background:#7F77DD;font-weight:bold}} .z.M{{background:#1D9E75}}
.brs{{position:relative;height:24px}}
.br{{position:absolute;bottom:3px;height:6px;border:1.2px solid;border-bottom:0;box-sizing:border-box}}
.br.F{{border-color:#534AB7}} .br.M{{border-color:#0F6E56}}
.br span{{position:absolute;bottom:8px;left:50%;transform:translateX(-50%);white-space:nowrap;font-size:11px}}
.br.F span{{color:#3C3489}} .br.M span{{color:#085041}}
svg{{display:block}}
.row{{display:flex;align-items:center;margin:0 0 10px}}
.lab{{width:{LABW}px;font-size:12px;flex:none}}
.strip{{display:flex;height:22px;position:relative;width:{SW}px;flex:none}}
.mark{{position:absolute;top:-3px;left:0;height:28px;border:2px solid #222;box-sizing:border-box}}
.val{{width:{RW}px;padding-left:10px;font-size:11.5px;flex:none;box-sizing:border-box}}
.vF{{color:#3C3489;font-weight:bold}} .vM{{color:#085041;font-weight:bold}}
.colh{{display:flex;font-size:10.5px;color:#666;margin:0 0 4px}}
</style><div id="fig">
<div class="h"><i>Le Territoire humain</i>, chapter 13</div>
<div class="sub">{N} gendered subjects, {NF} female ({NF/N:.0%}); one cell per sentence with a gendered subject, in chapter order.</div>
<div class="zl">Subjects 1–{Z}, enlarged: the first three episodes</div>
<div class="brs">{''.join(br)}</div><div class="zoom">{zcells}</div>
<svg width="{W2}" height="34"><line x1="1" y1="1" x2="{mark_l+1:.2f}" y2="34" stroke="#222" stroke-width="1.6" stroke-dasharray="6 3"/>
<line x1="{W2-1}" y1="1" x2="{mark_r-1:.2f}" y2="34" stroke="#222" stroke-width="1.6" stroke-dasharray="6 3"/></svg>
<div class="colh" style="margin-top:-14px"><span style="width:{LABW}px"></span><span style="width:{SW}px"></span><span style="width:{RW}px;padding-left:10px">Mean episode length</span></div>
<div class="row"><div class="lab">Observed</div>{strip(obs_runs, mark=True)}<div class="val"><span class="vF">F {mFo:.1f}</span> · <span class="vM">M {mMo:.1f}</span></div></div>
<div class="row"><div class="lab">Random order</div>{strip(rnd_runs)}<div class="val"><span class="vF">F {mFr:.1f}</span> · <span class="vM">M {mMr:.1f}</span></div></div>
<div class="leg"><span><span class="k F"></span>Female subject</span><span><span class="k M"></span>Male subject</span>
<span>Random order: the same subjects shuffled within the chapter.</span></div>
</div>"""

# ================================================================ render
OUT.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch()
    for stem, page, W in [("fig1_extraction", page1, W1), ("fig2_sequence", page2, W2)]:
        (OUT / f"{stem}.html").write_text(page, encoding="utf-8")
        pg = b.new_page(device_scale_factor=4, viewport={"width": W + 40, "height": 600})
        pg.set_content(page)
        pg.evaluate("document.fonts.ready")
        missing = [fn for fn in FONTS if not pg.evaluate(
            "f => document.fonts.check(`12px \"${f}\"`) && "
            "(()=>{const c=document.createElement('canvas').getContext('2d');"
            "const t='Abc 沈天心';c.font='40px monospace';const a=c.measureText(t).width;"
            "c.font=`40px \"${f}\", monospace`;return c.measureText(t).width!==a})()", fn)]
        if missing:
            b.close()
            sys.exit(f"Missing fonts: {missing}. Install them; a fallback font would change the figure.")
        el = pg.query_selector("#fig")
        el.screenshot(path=str(OUT / f"{stem}.png"))
        bb = el.bounding_box()
        pg.pdf(path=str(OUT / f"{stem}.pdf"), width=f"{bb['width']}px", height=f"{bb['height']+2}px",
               print_background=True, margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
    b.close()

values = {"input_file": DATA.name, "input_csv_sha256": sha,
          "figure_1": ex_values,
          "figure_2": {"chapter_file": CH, "n_subjects": N, "n_female": NF, "sequence": seq,
                       "runs": [[g, n] for g, n in obs_runs], "zoom_episodes": ZOOM_EP, "zoom_subjects": Z,
                       "random_seed": SEED, "random_sequence": rnd,
                       "mean_episode_length": {"observed": {"F": mFo, "M": mMo}, "random": {"F": mFr, "M": mMr}}}}
(OUT / "fig_methods_values.json").write_text(json.dumps(values, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"input sha256 {sha}\n{CH}: {N} subjects ({NF} F); observed F {mFo:.2f} M {mMo:.2f}; "
      f"random F {mFr:.2f} M {mMr:.2f}\nwritten to {OUT}")
