"""Visual design system for the demo. Presentation only: no data, model or metric logic lives here."""
from pathlib import Path

NAVY, PANEL, EDGE = "#0A0F1E", "#151E34", "#2A3754"
CREAM, MUTED, SOFT = "#F3ECDF", "#8D97AD", "#C5CEDF"
CYAN, AMBER, CORAL, PURPLE = "#5FD0C4", "#F2A65A", "#E3795B", "#8B7FD6"
CLASS_COLOR = {"CONFIRMED": CYAN, "CANDIDATE": AMBER, "FALSE POSITIVE": SOFT}

FONTS = (Path(__file__).parent / "static" / "fonts.css").read_text()

CSS = FONTS + f"""
:root {{ --navy:{NAVY}; --panel:{PANEL}; --edge:{EDGE}; --cream:{CREAM}; --muted:{MUTED};
  --cyan:{CYAN}; --amber:{AMBER}; --coral:{CORAL}; --purple:{PURPLE}; --soft:{SOFT}; }}
html, body, .stApp, [class*="css"] {{ font-family:'IBM Plex Sans','Helvetica Neue',Arial,sans-serif; color:var(--cream); }}
.stApp {{
  background:
    radial-gradient(1200px 500px at 88% -8%, rgba(139,127,214,.16), transparent 60%),
    linear-gradient(100deg, rgba(10,15,30,.97) 0%, rgba(10,15,30,.90) 48%, rgba(10,15,30,.72) 100%),
    url('/app/static/nebula.jpg') right top / cover no-repeat fixed,
    {NAVY};
}}
header[data-testid="stHeader"] {{ background:transparent; height:0; }}
.block-container {{ max-width:1700px; padding:1.1rem 2.2rem .4rem 2.2rem; }}
.lede {{ margin-bottom:.8rem !important; }}
[data-testid="stVerticalBlock"] {{ gap:.55rem; }}

/* type */
h1,h2,h3,h4 {{ font-family:'Domine',Georgia,serif !important; color:var(--cream); letter-spacing:0; }}
.eyebrow {{ font-family:'IBM Plex Mono',Menlo,monospace; text-transform:uppercase; letter-spacing:.16em;
  font-size:.95rem; font-weight:600; color:var(--amber); }}
.eyebrow.cyan {{ color:var(--cyan); }} .eyebrow.muted {{ color:var(--muted); }}
.title {{ font-family:'Domine',Georgia,serif; font-weight:700; font-size:2.7rem; line-height:1.08; margin:.15rem 0 .3rem; }}
.lede {{ color:var(--soft); font-size:1.25rem; line-height:1.4; margin:0; }}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{ font-size:1.2rem; }}
[data-testid="stCaptionContainer"] p {{ font-size:1rem !important; color:var(--muted); }}

/* tabs */
[data-testid="stTab"] p {{ font-size:1.35rem !important; font-weight:600; margin:0; font-family:'IBM Plex Sans',sans-serif; }}
[data-testid="stTab"] {{ padding:.55rem 1.4rem; color:var(--muted); }}
[data-testid="stTab"][aria-selected="true"] {{ color:var(--cyan); }}
[data-baseweb="tab-border"], [data-testid="stTabs"] [role="tablist"] {{ border-color:var(--edge); }}

/* panels */
.st-key-selpanel, .st-key-respanel {{ min-height:19rem; }}
.st-key-measpanel, .st-key-reppanel {{ min-height:11rem; }}
.st-key-selpanel, .st-key-respanel, .st-key-measpanel, .st-key-reppanel, .st-key-cmpcard, .st-key-featpanel {{
  background:linear-gradient(160deg, rgba(21,30,52,.92), rgba(14,20,38,.92));
  border:1px solid var(--edge); border-radius:16px; padding:.9rem 1.1rem;
  box-shadow:0 10px 30px rgba(0,0,0,.28); }}
.st-key-respanel {{ border-color:rgba(95,208,196,.45);
  box-shadow:0 0 0 1px rgba(95,208,196,.10), 0 14px 40px rgba(0,0,0,.4); }}
.panel-title {{ font-family:'IBM Plex Mono',Menlo,monospace; text-transform:uppercase; letter-spacing:.14em;
  font-size:.95rem; font-weight:600; color:var(--cyan); margin:0 0 .15rem; }}

/* widgets */
[data-testid="stWidgetLabel"] p, label p {{ font-size:1.05rem !important; color:var(--muted) !important; font-weight:500; }}
[data-baseweb="select"] > div {{ background:rgba(10,15,30,.8); border-color:var(--edge); min-height:2.9rem; font-size:1.2rem; }}
[data-baseweb="select"] * {{ font-size:1.2rem; }}
.stRadio label p {{ font-size:1.12rem !important; color:var(--cream) !important; }}
.stButton>button {{ width:100%; border-radius:12px; border:1px solid var(--edge); background:rgba(21,30,52,.9);
  color:var(--cream); padding:.4rem .6rem; min-height:2.6rem; }}
.stButton>button p {{ font-size:1.08rem !important; font-weight:500; color:inherit !important; }}
.stButton>button:hover {{ border-color:var(--cyan); color:var(--cyan); }}
.stButton>button[kind="primary"] {{ background:linear-gradient(135deg, var(--cyan), #3fb6ab); color:{NAVY}; border:none;
  font-weight:700; min-height:3.4rem; box-shadow:0 8px 24px rgba(95,208,196,.28); }}
.stButton>button[kind="primary"] p {{ font-size:1.4rem !important; font-weight:700; color:{NAVY} !important; }}
.stButton>button[kind="primary"]:hover {{ color:{NAVY}; filter:brightness(1.08); }}

/* pills */
.pill {{ display:inline-block; font-family:'IBM Plex Mono',Menlo,monospace; font-weight:600; letter-spacing:.04em;
  border-radius:999px; padding:.18rem .8rem; font-size:1rem; color:{NAVY}; white-space:nowrap; }}
.pill.lg {{ font-size:1.25rem; padding:.28rem 1rem; }}
.tag {{ display:inline-block; border-radius:999px; padding:.12rem .75rem; font-size:.9rem; font-weight:700;
  font-family:'IBM Plex Mono',Menlo,monospace; letter-spacing:.08em; color:{NAVY}; }}
.tag.live {{ background:var(--cyan); }} .tag.replay {{ background:var(--amber); }}

/* result */
.res-grid {{ display:flex; gap:1.4rem; align-items:center; justify-content:space-between; }}
.res-main {{ flex:1.2; }}
.pred {{ font-family:'Domine',Georgia,serif; font-weight:700; font-size:3.3rem; line-height:1.05; margin:.25rem 0 .5rem; }}
.nasa-row {{ display:flex; align-items:center; gap:.7rem; flex-wrap:wrap; font-size:1.25rem; color:var(--soft); }}
.verdict {{ margin-top:.6rem; display:inline-block; font-weight:700; font-size:1.35rem; padding:.3rem 1.1rem; border-radius:12px; }}
.verdict.ok {{ background:rgba(95,208,196,.16); color:var(--cyan); border:1px solid rgba(95,208,196,.5); }}
.verdict.bad {{ background:rgba(227,121,91,.16); color:var(--coral); border:1px solid rgba(227,121,91,.5); }}
.probs {{ flex:1; min-width:250px; }}
.pr {{ display:grid; grid-template-columns:8.6rem 1fr 3rem; gap:.6rem; align-items:center; margin:.32rem 0; font-size:1.08rem; color:var(--soft); }}
.pr .bar {{ height:.85rem; background:rgba(42,55,84,.7); border-radius:99px; overflow:hidden; }}
.pr .bar i {{ display:block; height:100%; border-radius:99px; }}
.pr b {{ text-align:right; color:var(--cream); font-variant-numeric:tabular-nums; }}
.verify {{ margin-top:.7rem; color:var(--muted); font-size:1rem; }}
.verify b {{ color:var(--cyan); }}
.idle {{ text-align:center; padding:.3rem .5rem; color:var(--soft); }}
.idle .orbit {{ height:5.2rem; }} .idle .orbit svg {{ height:100%; width:auto; }}
.idle .big {{ font-family:'Domine',Georgia,serif; font-size:2.2rem; color:var(--cream); margin:.15rem 0 .6rem; }}
.steps {{ display:flex; gap:.6rem; justify-content:center; flex-wrap:wrap; }}
.step {{ background:rgba(10,15,30,.55); border:1px solid var(--edge); border-radius:12px; padding:.45rem .8rem; font-size:1.05rem; color:var(--cream); }}
.step b {{ display:inline-block; width:1.6rem; height:1.6rem; line-height:1.6rem; border-radius:50%; background:var(--amber); color:{NAVY}; margin-right:.5rem; font-family:'IBM Plex Mono',monospace; }}
.lock {{ margin-top:.8rem; color:var(--muted); font-size:1rem; }}

/* measurements */
.mgrid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:.55rem; margin-top:.35rem; }}
.m {{ background:rgba(10,15,30,.55); border:1px solid var(--edge); border-radius:12px; padding:.5rem .75rem; }}
.m .l {{ color:var(--muted); font-size:.95rem; line-height:1.15; }}
.m .v {{ font-size:1.35rem; font-weight:600; line-height:1.3; }}
.m .v small {{ font-size:.9rem; color:var(--muted); font-weight:400; }}
.m.key {{ border-color:rgba(242,166,90,.55); }} .m.key .l {{ color:var(--amber); }}

/* replay list */
.rep {{ width:100%; border-collapse:collapse; margin-top:.25rem; }}
.rep td {{ padding:.3rem .2rem; border-bottom:1px solid rgba(42,55,84,.8); font-size:1.12rem; vertical-align:middle; }}
.rep tr:last-child td {{ border-bottom:none; }}
.rep td.n {{ color:var(--cream); }} .rep td.n small {{ color:var(--cyan); font-size:.82rem; margin-left:.35rem; font-family:'IBM Plex Mono',monospace; letter-spacing:.06em; }}
.rep td.r {{ text-align:right; width:2.6rem; font-weight:700; font-size:1.2rem; }}
.note {{ color:var(--muted); font-size:1rem; line-height:1.35; margin-top:.4rem; }}

/* comparison */
.winner .big {{ font-family:'Domine',Georgia,serif; font-weight:700; font-size:4.6rem; line-height:1; color:var(--amber);
  text-shadow:0 0 36px rgba(242,166,90,.35); }}
.winner .name {{ font-family:'Domine',Georgia,serif; font-size:1.9rem; margin:.2rem 0 .1rem; }}
.stat {{ display:flex; justify-content:space-between; border-top:1px solid var(--edge); padding:.38rem 0; font-size:1.15rem; color:var(--soft); }}
.stat b {{ color:var(--cream); }}

/* features */
.fc {{ display:grid; grid-template-columns:2.6rem 1fr auto; gap:.8rem; align-items:center;
  background:rgba(10,15,30,.55); border:1px solid var(--edge); border-radius:14px; padding:.65rem .9rem; margin-bottom:.5rem; }}
.fc .rk {{ font-family:'Domine',serif; font-size:2rem; font-weight:700; color:var(--amber); }}
.fc .h {{ font-size:1.3rem; font-weight:600; line-height:1.2; }}
.fc .t {{ font-family:'IBM Plex Mono',monospace; font-size:.9rem; color:var(--cyan); }}
.fc .d {{ color:var(--soft); font-size:1.05rem; line-height:1.3; margin-top:.15rem; }}
.fc .s {{ text-align:right; font-family:'IBM Plex Mono',monospace; color:var(--amber); font-size:1.2rem; font-weight:600; }}
.fc .s small {{ display:block; color:var(--muted); font-size:.8rem; font-weight:400; }}
.callout {{ margin-top:.45rem; border-left:3px solid var(--purple); background:rgba(139,127,214,.10); border-radius:0 12px 12px 0;
  padding:.6rem 1rem; color:var(--soft); font-size:1.12rem; line-height:1.4; }}
.callout b {{ color:var(--cream); }}

/* replay chips */
.rg {{ display:grid; grid-template-columns:repeat(4,1fr); gap:.5rem; margin-top:.35rem; }}
.chip {{ background:rgba(10,15,30,.55); border:1px solid var(--edge); border-radius:12px; padding:.45rem .65rem; }}
.chip.live {{ border-color:rgba(95,208,196,.6); }}
.chip .cn {{ color:var(--cream); font-size:1.02rem; line-height:1.15; margin-bottom:.3rem; min-height:1.2em; }}
.chip .cr {{ display:flex; align-items:center; justify-content:space-between; gap:.3rem; }}
.chip .mk {{ font-weight:700; font-size:1.25rem; }}
.chip.note {{ border-style:dashed; color:var(--muted); font-size:.92rem; line-height:1.3; display:flex; align-items:center; }}
.pill.sm {{ font-size:.82rem; padding:.14rem .55rem; letter-spacing:0; }}

/* footer */
.foot {{ margin-top:.5rem; padding-top:.45rem; border-top:1px solid var(--edge); font-family:'IBM Plex Mono',monospace;
  color:var(--muted); font-size:.78rem; display:flex; justify-content:space-between; gap:1rem; flex-wrap:wrap; }}
.foot b {{ color:var(--soft); font-weight:600; }}

/* expander */
[data-testid="stExpander"] {{ border:1px solid var(--edge); border-radius:14px; background:rgba(14,20,38,.7); }}
[data-testid="stExpander"] summary p {{ font-size:1.15rem !important; color:var(--soft) !important; }}
div[data-testid="stAlert"] p {{ font-size:1.1rem; }}

@media (min-width:1800px) {{ html {{ font-size:18px; }} }}
@media (max-height:800px) {{ html {{ font-size:14.5px; }} }}
@media (min-width:1700px) {{
  .winner .big {{ font-size:5.2rem; }}
}}
@media (max-height:800px) {{
  .title {{ font-size:2.4rem; }} .pred {{ font-size:2.6rem; }}
  .block-container {{ padding-top:.5rem; }} .idle {{ padding:.9rem .5rem; }}
}}
"""

IDLE_SVG = f"""<svg viewBox="0 0 200 84" height="84" aria-hidden="true"><defs><radialGradient id="ig"><stop offset="0" stop-color="#FFF6DE"/><stop offset=".4" stop-color="#FFC979"/><stop offset="1" stop-color="#F2A65A" stop-opacity="0"/></radialGradient></defs><circle cx="100" cy="42" r="40" fill="url(#ig)" opacity=".5"/><circle cx="100" cy="42" r="15" fill="#FFD59A"/><ellipse cx="100" cy="42" rx="78" ry="26" fill="none" stroke="{MUTED}" stroke-dasharray="3 6" opacity=".7"/><circle cx="30" cy="52" r="6" fill="{CYAN}"/></svg>"""

HERO_SVG = f"""
<svg viewBox="0 0 520 110" width="100%" height="100" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
  <defs>
    <radialGradient id="sg"><stop offset="0" stop-color="#FFF6DE"/><stop offset=".35" stop-color="#FFC979"/>
      <stop offset="1" stop-color="#F2A65A" stop-opacity="0"/></radialGradient>
  </defs>
  <circle cx="52" cy="48" r="44" fill="url(#sg)" opacity=".55"/>
  <circle cx="52" cy="48" r="17" fill="#FFD59A"/>
  <ellipse cx="52" cy="48" rx="46" ry="12" fill="none" stroke="{MUTED}" stroke-dasharray="3 5" opacity=".6"/>
  <circle cx="20" cy="52" r="5" fill="{CYAN}"/>
  <path d="M130 40 H265 C277 40 280 70 296 70 H340 C356 70 359 40 371 40 H505" fill="none" stroke="{AMBER}" stroke-width="3.2" stroke-linecap="round"/>
  <circle cx="318" cy="70" r="6" fill="{CYAN}"/>
  <text x="130" y="100" fill="{MUTED}" font-family="IBM Plex Mono, monospace" font-size="12">starlight over time: the dip is a transit</text>
</svg>"""

FOOTER = ("<div class='foot'><span><b>DATA 245 · Group 4</b> · Sanjana Reddy Katham · Venkata Sai Bhavana "
          "Yarrapragada · Danish Waseem · Nathan Pak</span>"
          "<span>NASA Exoplanet Archive · Image: NASA, ESA, CSA, STScI</span></div>")


def pill(text, big=False):
    c = CLASS_COLOR.get(text, SOFT)
    return f"<span class='pill{' lg' if big else ''}' style='background:{c}'>{text}</span>"
