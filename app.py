"""
Workforce Outlook 2030 - interactive GUI
Run:  streamlit run app.py
"""
import time
from io import StringIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import workforce_core as wc

st.set_page_config(page_title="Workforce Outlook 2030", page_icon="🧭", layout="wide",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# Look & feel
# --------------------------------------------------------------------------- #
CLASS_META = {
    "High Demand": {"color": "#2ECC8F", "icon": "🚀",
                    "text": "Strong growth by 2030 with many openings and low exposure to automation."},
    "Transforming": {"color": "#5B8CFF", "icon": "🔄",
                     "text": "The job survives, but its daily tasks will change a lot as AI is adopted."},
    "Stable": {"color": "#F5B84B", "icon": "⚖️",
               "text": "Steady, moderate demand with only limited change expected."},
    "At Risk / Declining": {"color": "#F2586B", "icon": "⚠️",
                            "text": "High exposure to automation and shrinking employment by 2030."},
}
CLASS_ORDER = ["High Demand", "Transforming", "Stable", "At Risk / Declining"]
COLORS = {k: v["color"] for k, v in CLASS_META.items()}

st.markdown("""
<style>
.block-container {padding-top: 3.2rem; max-width: 1400px;}
.hero {background: linear-gradient(120deg,#1b2a52 0%,#2b2f6b 45%,#4a2a73 100%);
       border-radius: 18px; padding: 26px 32px; margin-bottom: 18px;
       border: 1px solid rgba(255,255,255,.08); position: relative; overflow: hidden;}
.hero:after {content:""; position:absolute; right:-60px; top:-60px; width:260px; height:260px;
       background: radial-gradient(circle, rgba(108,140,255,.35), transparent 65%);
       animation: floaty 7s ease-in-out infinite;}
@keyframes floaty {0%,100%{transform:translate(0,0)} 50%{transform:translate(-30px,25px)}}
.hero h1 {margin:0; font-size: 2.1rem; letter-spacing:.2px; color:#fff; padding:0;}
.hero p {margin:.35rem 0 0 0; opacity:.85; font-size:1.02rem; color:#fff;}
.hero .chip {color:#fff;}
.chips {margin-top: 14px; display:flex; gap:8px; flex-wrap:wrap;}
.chip {background: rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.14);
       padding: 4px 12px; border-radius: 999px; font-size:.82rem;}
.result {border-radius:18px; padding:22px 26px; border:1px solid rgba(255,255,255,.10);
         animation: pop .45s cubic-bezier(.2,.9,.3,1.3);}
@keyframes pop {from{transform:scale(.94); opacity:0} to{transform:scale(1); opacity:1}}
.result .k {font-size:.78rem; text-transform:uppercase; letter-spacing:1.4px; opacity:.75;}
.result .v {font-size:2.2rem; font-weight:800; margin:.15rem 0 .2rem 0; line-height:1.15;}
.result .d {opacity:.88; font-size:.97rem;}
.pbar {display:flex; align-items:center; gap:10px; margin:9px 0;}
.pbar .lbl {width:150px; font-size:.9rem; opacity:.92;}
.pbar .track {flex:1; height:15px; background:rgba(255,255,255,.07); border-radius:99px; overflow:hidden;}
.pbar .fill {height:100%; border-radius:99px; width:var(--w); animation: grow 1s cubic-bezier(.2,.8,.2,1);}
@keyframes grow {from{width:0}}
.pbar .val {width:56px; text-align:right; font-variant-numeric: tabular-nums; font-weight:600;}
.pbar.top .lbl {font-weight:700; opacity:1;}
.vote {display:inline-flex; align-items:center; gap:8px; padding:7px 13px; margin:4px 6px 4px 0;
       border-radius:12px; background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.09);
       font-size:.88rem; animation: pop .5s ease-out;}
.vote .dot {width:10px; height:10px; border-radius:50%;}
.tag {display:inline-block; padding:2px 10px; border-radius:99px; font-size:.78rem;
      background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.12); margin-right:6px;}
.ok {color:#2ECC8F; font-weight:700;} .bad {color:#F2586B; font-weight:700;}
div[data-testid="stMetric"] {background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.07);
       padding:12px 16px; border-radius:14px;}
button[data-baseweb="tab"] {font-size:1rem;}
</style>
""", unsafe_allow_html=True)


def style(fig, height=380, legend=True):
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=45, b=10),
                      showlegend=legend, font=dict(size=13))
    return fig


# --------------------------------------------------------------------------- #
# Data / model loading
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_artifacts():
    return wc.load_artifacts()


@st.cache_resource(show_spinner=False)
def get_data():
    return wc.load_raw()


def training_screen():
    st.markdown('<div class="hero"><h1>🧭 Workforce Outlook 2030</h1>'
                '<p>First run: the 5 classifiers need to be trained once (same grid search as '
                '<code>classification_models.py</code>). Results are cached afterwards.</p></div>',
                unsafe_allow_html=True)
    if st.button("🚀 Train all models now", type="primary"):
        bar = st.progress(0.0, text="Starting...")
        t0 = time.time()

        def cb(name, done, total, msg):
            bar.progress(done / total, text=f"{msg}   ({done}/{total} configurations, "
                                            f"{time.time() - t0:.0f}s)")
        wc.train_all(cb)
        st.cache_resource.clear()
        st.rerun()
    st.stop()


art = get_artifacts()
if art is None:
    training_screen()
raw_train, raw_test = get_data()


@st.cache_resource(show_spinner=False)
def get_pre():
    return art["preprocessor"]


pre = get_pre()
CLASSES = art["class_names"]
MODEL_NAMES = list(art["best_info"].keys())
BEST = art["best_name"]
TITLES = sorted(raw_train.job_title.unique())

# per-title defaults (medians / modes of the training data)
_num_med = raw_train.groupby("job_title")[wc.NUMERIC].median()
_modes = raw_train.groupby("job_title")[["country", "company_size", "employment_type",
                                         "required_education", "experience_level",
                                         "ai_adoption_level"]].agg(lambda s: s.value_counts().index[0])

SLIDERS = {  # key: (label, min, max, step, raw column, help)
    "salary": ("Median salary (USD / year)", 20000, 380000, 500, "median_salary_usd", "Annual median salary"),
    "transfer": ("Skill transferability", 0.10, 0.98, 0.01, "skill_transferability", "Higher = skills move easily to other jobs"),
    "repetitive": ("Repetitive task score", 0.05, 0.99, 0.01, "repetitive_task_score", "Higher = more routine work"),
    "auto_risk": ("Automation risk (%)", 1.0, 99.0, 0.1, "automation_risk_pct", "Modeled chance the tasks get automated"),
    "growth": ("Projected growth 2030 (%)", -40.0, 58.0, 0.1, "projected_growth_2030", "Negative = employment decline"),
    "retrain": ("Retraining feasibility", 0.10, 0.95, 0.01, "retraining_feasibility_score", "Higher = easier to reskill"),
    "flex": ("Workplace flexibility index", 0.20, 1.00, 0.01, "workplace_flexibility_index", "Combined remote / hybrid flexibility"),
    "openings": ("Estimated openings 2030", 50, 9800, 10, "estimated_openings_2030", "Projected job openings"),
}
CAT_KEYS = {"country": "country", "company": "company_size", "employment": "employment_type",
            "education": "required_education", "experience": "experience_level", "ai": "ai_adoption_level"}


def _clip_round(key, v):
    lab, lo, hi, step, *_ = SLIDERS[key]
    v = min(max(v, lo), hi)
    if isinstance(step, int):
        return int(round(v / step) * step) if step > 1 else int(round(v))
    return round(float(v), 2 if step < 0.1 else 1)


def set_state_from_row(row):
    st.session_state["title"] = row["job_title"]
    for k, col in CAT_KEYS.items():
        st.session_state[k] = row[col]
    for k, (*_, col, _h) in SLIDERS.items():
        st.session_state[k] = _clip_round(k, row[col])
    st.session_state["remote"] = float(row["remote_work_ratio"])


def apply_title_defaults():
    t = st.session_state["title"]
    row = {"job_title": t, "remote_work_ratio": raw_train.loc[raw_train.job_title == t, "remote_work_ratio"].median()}
    row.update(_modes.loc[t].to_dict())
    row.update(_num_med.loc[t].to_dict())
    set_state_from_row(row)
    st.session_state.pop("example", None)


def load_random_example():
    row = raw_test.sample(1, random_state=int(time.time() * 1000) % 2**31).iloc[0]
    set_state_from_row(row)
    st.session_state["example"] = {"label": row[wc.TARGET], "id": row["job_id"], "sig": None}
    st.session_state["_pending_sig"] = True


if "title" not in st.session_state:
    st.session_state["title"] = "Software Developer (Full Stack)"
    apply_title_defaults()


def current_inputs():
    s = st.session_state
    d = {"job_title": s["title"], "industry": pre.title_industry[s["title"]],
         "country": s["country"], "company_size": s["company"], "employment_type": s["employment"],
         "required_education": s["education"], "experience_level": s["experience"],
         "ai_adoption_level": s["ai"], "remote_work_ratio": float(s["remote"])}
    for k, (*_, col, _h) in SLIDERS.items():
        d[col] = s[k]
    return d


def to_frame(inputs_list):
    return pd.DataFrame(inputs_list)


@st.cache_data(show_spinner=False)
def predict_matrix(frame_json: str, model_name: str):
    """scores (n x 4) + labels for one model."""
    df = pd.read_json(StringIO(frame_json), orient="split")
    X = pre.transform(df)
    m = art["best_info"][model_name]["model"]
    sc = wc.class_scores(m, X)
    lab = np.array(CLASSES)[m.predict(X)]
    return sc, lab


def predict(df: pd.DataFrame, model_name: str):
    return predict_matrix(df.to_json(orient="split"), model_name)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### ⚙️ Model")
    choice = st.selectbox("Classifier", ["⭐ Best model (auto)"] + MODEL_NAMES, index=0,
                          help="The best model is the one with the highest macro F1 on the validation set.")
    MODEL = BEST if choice.startswith("⭐") else choice
    info = art["best_info"][MODEL]
    st.caption(f"Using **{MODEL}**" + (" (auto-selected)" if choice.startswith("⭐") else ""))
    st.json(info["params"], expanded=False)
    srow = art["summary"].loc[MODEL]
    st.markdown(f"<span class='tag'>Test acc {srow['Test Acc']:.3f}</span>"
                f"<span class='tag'>Test F1 {srow['Test F1 (macro)']:.3f}</span>", unsafe_allow_html=True)
    st.divider()
    st.markdown("### 📚 About")
    st.caption(f"Trained on {art['n_train']:,} jobs, validated on {art['n_val']:,}, "
               f"tested on {art['n_test']:,}. Hyper-parameters were tuned on validation data only.")
    with st.expander("Re-train models"):
        st.caption("Runs the full grid search again (several minutes).")
        if st.button("Re-train now"):
            wc.train_all()
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()

# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
st.markdown(f"""
<div class="hero">
  <h1>🧭 Workforce Outlook 2030</h1>
  <p>Describe a job and see how five machine-learning models predict its future by 2030.</p>
  <div class="chips">
    <span class="chip">5 classifiers</span><span class="chip">{len(raw_train):,} training jobs</span>
    <span class="chip">20 job titles</span><span class="chip">4 outlook classes</span>
    <span class="chip">Best: {BEST}</span>
  </div>
</div>""", unsafe_allow_html=True)

tab_pred, tab_lab, tab_batch, tab_models, tab_tune, tab_data = st.tabs(
    ["🔮 Predict", "🎛️ What-if Lab", "📦 Batch", "🏆 Models", "🧪 Tuning", "📊 Data Explorer"])


# --------------------------------------------------------------------------- #
# helpers for results
# --------------------------------------------------------------------------- #
def bars_html(scores, top):
    order = np.argsort(-scores)
    out = []
    for i in order:
        c = CLASSES[i]
        cls = "pbar top" if c == top else "pbar"
        out.append(f'<div class="{cls}"><span class="lbl">{CLASS_META[c]["icon"]} {c}</span>'
                   f'<div class="track"><div class="fill" style="--w:{scores[i] * 100:.1f}%;'
                   f'background:{COLORS[c]}"></div></div><span class="val">{scores[i] * 100:.1f}%</span></div>')
    return "".join(out)


def result_card(label, conf, model_name):
    m = CLASS_META[label]
    st.markdown(f"""
    <div class="result" style="background:linear-gradient(135deg,{m['color']}33,{m['color']}0d);
         border-color:{m['color']}88">
      <div class="k">Predicted outlook · {model_name}</div>
      <div class="v" style="color:{m['color']}">{m['icon']} {label}</div>
      <div class="d">{m['text']}</div>
      <div style="margin-top:10px"><span class="tag">confidence {conf * 100:.1f}%</span></div>
    </div>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# TAB 1 - Predict
# --------------------------------------------------------------------------- #
with tab_pred:
    left, right = st.columns([5, 6], gap="large")
    with left:
        top = st.columns([3, 2])
        top[0].selectbox("Job title", TITLES, key="title", on_change=apply_title_defaults,
                         help="Changing the title resets the fields to typical values for that job.")
        top[1].markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
        top[1].button("🎲 Random real example", on_click=load_random_example, width="stretch",
                      help="Loads a random job from the held-out test set so you can compare with the truth.")
        st.markdown(f"<span class='tag'>🏭 {pre.title_industry[st.session_state['title']]}</span>"
                    f"<span class='tag'>🧩 {pre.title_skills[st.session_state['title']]}</span>",
                    unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("**Job profile**")
            a, b = st.columns(2)
            a.selectbox("Country / market", sorted(raw_train.country.unique()), key="country")
            b.selectbox("Company size", ["Startup (1-50)", "Mid-Market (51-500)", "Enterprise (500+)"], key="company")
            a.selectbox("Employment type", ["Full-time", "Contractor", "Hybrid/Flexible"], key="employment")
            b.selectbox("AI adoption in sector", wc.ORDINALS["ai_adoption_level"], key="ai")
            a.selectbox("Required education", wc.ORDINALS["required_education"], key="education")
            b.selectbox("Experience level", wc.ORDINALS["experience_level"], key="experience")
            st.select_slider("Remote work", options=[0.0, 0.5, 1.0], key="remote",
                             format_func=lambda v: {0.0: "On-site", 0.5: "Hybrid (50%)", 1.0: "Fully remote"}[v])

        with st.container(border=True):
            st.markdown("**Market & scores**")
            for k, (lab, lo, hi, step, col, hlp) in SLIDERS.items():
                st.slider(lab, lo, hi, step=step, key=k, help=hlp)

    inputs = current_inputs()
    frame = to_frame([inputs])
    with right:
        sig = tuple(inputs.values())
        if st.session_state.pop("_pending_sig", False):
            st.session_state["example"]["sig"] = sig
        sc, lab = predict(frame, MODEL)
        label, conf = lab[0], float(sc[0].max()) if wc.has_true_proba(art["best_info"][MODEL]["model"]) else float(sc[0][CLASSES.index(lab[0])])
        result_card(label, float(sc[0][CLASSES.index(label)]), MODEL)

        ex = st.session_state.get("example")
        if ex and ex["sig"] == sig:
            same = ex["label"] == label
            st.markdown(f"<div style='margin-top:10px'>📋 Example <b>{ex['id']}</b> — actual outlook: "
                        f"<b>{ex['label']}</b> → model is "
                        f"<span class='{'ok' if same else 'bad'}'>{'correct ✓' if same else 'wrong ✗'}</span></div>",
                        unsafe_allow_html=True)

        st.markdown("##### Class probabilities")
        st.markdown(bars_html(sc[0], label), unsafe_allow_html=True)
        if not wc.has_true_proba(art["best_info"][MODEL]["model"]):
            st.caption("SVM has no native probabilities — bars show a softmax of its decision scores.")

        st.markdown("##### What do all five models say?")
        votes, chips = {}, []
        for n in MODEL_NAMES:
            s_n, l_n = predict(frame, n)
            votes[n] = l_n[0]
            chips.append(f"<span class='vote'><span class='dot' style='background:{COLORS[l_n[0]]}'></span>"
                         f"<b>{n}</b> → {l_n[0]}</span>")
        st.markdown("".join(chips), unsafe_allow_html=True)
        top_vote = pd.Series(votes).value_counts()
        st.caption(f"Consensus: **{top_vote.index[0]}** ({top_vote.iloc[0]}/{len(votes)} models agree)")

        # radar of the job's profile vs. the typical profile of the predicted class
        radar_cols = ["skill_transferability", "repetitive_task_score", "retraining_feasibility_score",
                      "workplace_flexibility_index"]
        names = ["Skill transferability", "Repetitive tasks", "Retraining feasibility", "Flexibility"]
        cls_mean = raw_train[raw_train[wc.TARGET] == label][radar_cols].mean()
        you = [inputs[c] for c in radar_cols]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=list(cls_mean) + [cls_mean.iloc[0]], theta=names + [names[0]],
                                      fill="toself", name=f"Typical '{label}'",
                                      line_color=COLORS[label], opacity=.45))
        fig.add_trace(go.Scatterpolar(r=you + [you[0]], theta=names + [names[0]], name="Your job",
                                      line=dict(color="#ffffff", width=3)))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], showticklabels=False), bgcolor="rgba(0,0,0,0)"),
                          legend=dict(orientation="h", y=-0.08))
        st.plotly_chart(style(fig, 330), width="stretch")

# --------------------------------------------------------------------------- #
# TAB 2 - What-if Lab
# --------------------------------------------------------------------------- #
with tab_lab:
    st.markdown("Change **one** thing about the job from the *Predict* tab and watch the prediction move.")
    SWEEP = {lab: (col, "num") for k, (lab, *_r, col, _h) in SLIDERS.items()}
    SWEEP.update({"Required education": ("required_education", "ord"),
                  "Experience level": ("experience_level", "ord"),
                  "AI adoption in sector": ("ai_adoption_level", "ord")})
    c1, c2 = st.columns([2, 3])
    feat_label = c1.selectbox("Feature to vary", list(SWEEP.keys()), index=3)
    col, kind = SWEEP[feat_label]
    base = current_inputs()
    if kind == "num":
        lo, hi = raw_train[col].min(), raw_train[col].max()
        vals = np.linspace(lo, hi, 26)
        if col in ("median_salary_usd", "estimated_openings_2030"):
            vals = np.round(vals).astype(int)
        else:
            vals = np.round(vals, 3)
        labels = [f"{v:,.0f}" if col in ("median_salary_usd", "estimated_openings_2030") else f"{v:.2f}" for v in vals]
    else:
        vals = wc.ORDINALS[col]
        labels = list(vals)
    frame_sweep = to_frame([{**base, col: v} for v in vals])
    sc_s, lab_s = predict(frame_sweep, MODEL)
    c2.info(f"Baseline: **{base['job_title']}**, {feat_label} = **{base[col]}** · model: **{MODEL}**"
            + ("  \nTip: tree models give hard 0/100% probabilities — pick Random Forest / Logistic Regression "
               "in the sidebar for smoother curves." if MODEL in ("Decision Tree",) else ""))

    # animated bars
    cur_idx = int(np.argmin([abs(float(v) - float(base[col])) for v in vals])) if kind == "num" else list(vals).index(base[col])
    frames = []
    for i, (lb, row) in enumerate(zip(labels, sc_s)):
        frames.append(go.Frame(name=lb, data=[go.Bar(x=CLASS_ORDER, y=[row[CLASSES.index(c)] for c in CLASS_ORDER],
                                                    marker_color=[COLORS[c] for c in CLASS_ORDER],
                                                    text=[f"{row[CLASSES.index(c)] * 100:.0f}%" for c in CLASS_ORDER],
                                                    textposition="outside")],
                               layout=go.Layout(title_text=f"{feat_label} = {lb}  →  predicted: {lab_s[i]}")))
    first = frames[cur_idx]
    fig = go.Figure(data=first.data, frames=frames)
    fig.update_layout(
        title=first.layout.title.text, yaxis=dict(range=[0, 1.15], tickformat=".0%"),
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.12, showactive=False, buttons=[
            dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=380, redraw=True),
                                                                      transition=dict(duration=250), fromcurrent=True)]),
            dict(label="⏸ Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                                        mode="immediate", transition=dict(duration=0))])])],
        sliders=[dict(active=cur_idx, x=0.17, len=0.83, y=-0.08, currentvalue=dict(prefix=f"{feat_label}: "),
                      steps=[dict(label=lb, method="animate",
                                  args=[[lb], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                   transition=dict(duration=200))]) for lb in labels])])
    st.plotly_chart(style(fig, 470, legend=False), width="stretch")

    # trajectory
    st.markdown("##### Probability trajectory")
    fig2 = go.Figure()
    xs = list(vals) if kind == "num" else labels
    for c in CLASS_ORDER:
        fig2.add_trace(go.Scatter(x=xs, y=sc_s[:, CLASSES.index(c)], name=c, mode="lines+markers",
                                  line=dict(color=COLORS[c], width=3)))
    fig2.add_trace(go.Scatter(x=[xs[cur_idx]], y=[1.04], mode="markers+text", text=["current"],
                              textposition="top center", marker=dict(symbol="triangle-down", size=14, color="white"),
                              showlegend=False))
    fig2.update_yaxes(range=[0, 1.15], tickformat=".0%", title="probability")
    fig2.update_xaxes(title=feat_label)
    st.plotly_chart(style(fig2, 360), width="stretch")

    # same profile, every job title
    st.markdown("##### Same profile, every job title")
    st.caption("Industry and required skills follow each title; all your other inputs stay the same.")
    fr_t = to_frame([{**base, "job_title": t, "industry": pre.title_industry[t]} for t in TITLES])
    sc_t, lab_t = predict(fr_t, MODEL)
    dft = pd.DataFrame(sc_t, columns=CLASSES)[CLASS_ORDER]
    dft["title"] = TITLES
    dft["pred"] = lab_t
    dft = dft.sort_values(["pred", "High Demand"], ascending=[True, False])
    fig3 = go.Figure()
    for c in CLASS_ORDER:
        fig3.add_trace(go.Bar(y=dft["title"], x=dft[c], name=c, orientation="h", marker_color=COLORS[c]))
    fig3.update_layout(barmode="stack", xaxis=dict(tickformat=".0%"), yaxis=dict(autorange="reversed"))
    st.plotly_chart(style(fig3, 620), width="stretch")

# --------------------------------------------------------------------------- #
# TAB 3 - Batch
# --------------------------------------------------------------------------- #
with tab_batch:
    st.markdown("Upload a CSV in the **raw** format (same columns as `workforce_test_data.csv`) "
                "and get a prediction for every row.")
    need = [c for c in wc.RAW_FEATURES if c not in ("top_skills_required", "industry")]
    b1, b2 = st.columns([3, 2])
    up = b1.file_uploader("CSV file", type="csv")
    b2.download_button("⬇️ Download a template (5 rows)", raw_test.head(5).to_csv(index=False),
                       "workforce_template.csv", "text/csv", width="stretch")
    use_demo = b2.button("🧪 Use 300 random rows from the test set", width="stretch")
    df_in = None
    if up is not None:
        df_in = pd.read_csv(up)
    elif use_demo or st.session_state.get("batch_demo"):
        st.session_state["batch_demo"] = True
        df_in = raw_test.sample(300, random_state=1).reset_index(drop=True)
    if df_in is not None:
        miss = [c for c in need if c not in df_in.columns]
        bad_title = sorted(set(df_in["job_title"]) - set(TITLES)) if "job_title" in df_in.columns else []
        if miss:
            st.error(f"Missing columns: {', '.join(miss)}")
        elif bad_title:
            st.error(f"Unknown job titles: {', '.join(bad_title)}")
        else:
            work = df_in.copy()
            if "industry" not in work.columns:
                work["industry"] = work["job_title"].map(pre.title_industry)
            sc_b, lab_b = predict(work[[c for c in wc.RAW_FEATURES if c in work.columns]].reset_index(drop=True), MODEL)
            out = df_in.copy()
            out["predicted_outlook"] = lab_b
            out["confidence"] = sc_b.max(axis=1)
            for i, c in enumerate(CLASSES):
                out[f"p_{c}"] = sc_b[:, i]
            m1, m2, m3 = st.columns(3)
            m1.metric("Rows predicted", f"{len(out):,}")
            m2.metric("Most common prediction", out["predicted_outlook"].value_counts().index[0])
            if wc.TARGET in out.columns:
                acc = (out[wc.TARGET] == out["predicted_outlook"]).mean()
                m3.metric("Accuracy vs. future_outlook", f"{acc * 100:.1f}%")
            vc = out["predicted_outlook"].value_counts().reindex(CLASS_ORDER).fillna(0).reset_index()
            vc.columns = ["class", "count"]
            fig = px.bar(vc, x="class", y="count", color="class", color_discrete_map=COLORS, text="count")
            st.plotly_chart(style(fig, 320, legend=False), width="stretch")
            show = ["job_id"] if "job_id" in out.columns else []
            show += ["job_title", "predicted_outlook", "confidence"] + ([wc.TARGET] if wc.TARGET in out.columns else [])
            st.dataframe(out[show], width="stretch", height=360,
                         column_config={"confidence": st.column_config.ProgressColumn(
                             "confidence", min_value=0, max_value=1, format="%.2f")})
            st.download_button("⬇️ Download predictions (CSV)", out.to_csv(index=False),
                               "workforce_predictions.csv", "text/csv", type="primary")

# --------------------------------------------------------------------------- #
# TAB 4 - Models
# --------------------------------------------------------------------------- #
with tab_models:
    summ = art["summary"]
    best_here = BEST
    cols = st.columns(4)
    cols[0].metric("🏆 Best classifier", best_here)
    cols[1].metric("Test accuracy", f"{summ.loc[best_here, 'Test Acc']:.4f}")
    cols[2].metric("Test macro F1", f"{summ.loc[best_here, 'Test F1 (macro)']:.4f}")
    cols[3].metric("Validation macro F1", f"{summ.loc[best_here, 'Val macro F1']:.4f}")
    st.caption("The model is chosen on validation; the test set is only used to report its performance.")

    fig = go.Figure()
    for metric, color in [("Val macro F1", "#8892b0"), ("Test F1 (macro)", "#5B8CFF"), ("Test Acc", "#2ECC8F")]:
        fig.add_trace(go.Bar(x=summ.index, y=summ[metric], name=metric, marker_color=color,
                             text=[f"{v:.3f}" for v in summ[metric]], textposition="outside"))
    fig.update_layout(barmode="group", yaxis=dict(range=[max(0, summ[["Val macro F1", "Test F1 (macro)", "Test Acc"]].min().min() - .08), 1.03]),
                      title="Best configuration of each classifier")
    st.plotly_chart(style(fig, 400), width="stretch")

    t1, t2 = st.columns([3, 2])
    with t1:
        st.markdown("##### Results table")
        tbl = summ.copy()
        tbl.insert(0, "Best hyper-parameters", [str(art["best_info"][n]["params"]) for n in tbl.index])
        st.dataframe(tbl.style.format({c: "{:.4f}" for c in summ.columns}).highlight_max(
            subset=["Test F1 (macro)", "Test Acc"], color="#1f6f4f"), width="stretch")
    with t2:
        st.markdown("##### Top-15 features (Random Forest)")
        imp = art["importances"].head(15)[::-1]
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#5B8CFF"))
        st.plotly_chart(style(fig, 430, legend=False), width="stretch")

    st.markdown("##### Confusion matrix & per-class report")
    cm_model = st.selectbox("Classifier", MODEL_NAMES, index=MODEL_NAMES.index(best_here), key="cm_model")
    norm = st.toggle("Normalize by true class", value=True)
    cm = art["confusion"][cm_model].astype(float)
    z = cm / cm.sum(axis=1, keepdims=True) if norm else cm
    order = [CLASSES.index(c) for c in CLASS_ORDER]
    z = z[np.ix_(order, order)]
    txt = (np.round(z * 100, 1) if norm else z.astype(int)).astype(str)
    fig = go.Figure(go.Heatmap(z=z, x=CLASS_ORDER, y=CLASS_ORDER, colorscale="Blues", text=txt,
                               texttemplate="%{text}" + ("%" if norm else ""), showscale=False))
    fig.update_layout(xaxis_title="Predicted", yaxis_title="True", yaxis=dict(autorange="reversed"))
    k1, k2 = st.columns([1, 1])
    k1.plotly_chart(style(fig, 420, legend=False), width="stretch")
    rep = pd.DataFrame(art["reports"][cm_model]).T
    rep = rep.loc[[c for c in CLASS_ORDER] + ["macro avg", "weighted avg"], ["precision", "recall", "f1-score", "support"]]
    k2.dataframe(rep.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}", "support": "{:.0f}"}),
                 width="stretch")

# --------------------------------------------------------------------------- #
# TAB 5 - Tuning
# --------------------------------------------------------------------------- #
with tab_tune:
    st.markdown("How each hyper-parameter changes validation performance (grid search on the 80/20 split).")
    tm = st.selectbox("Classifier", MODEL_NAMES, key="tune_model")
    tab = art["all_tables"][tm]
    metrics = ["train_acc", "val_acc", "val_macro_f1"]
    hps = [c for c in tab.columns if c not in metrics]
    st.caption(f"{len(tab)} configurations tried · best: {art['best_info'][tm]['params']} · "
               f"val macro F1 = {art['best_info'][tm]['val_f1']:.4f} · {art['best_info'][tm]['time']:.0f}s")
    cA, cB = st.columns(2)
    hp1 = cA.selectbox("Hyper-parameter 1", hps, index=0)
    hp2_opts = [h for h in hps if h != hp1]
    hp2 = cB.selectbox("Hyper-parameter 2", hp2_opts, index=0) if hp2_opts else None

    g = tab.assign(**{hp1: tab[hp1].astype(str)}).groupby(hp1, sort=False)[metrics].max().reset_index()
    try:
        g = g.sort_values(hp1, key=lambda s: pd.to_numeric(s, errors="coerce"))
    except Exception:
        pass
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g[hp1], y=g["train_acc"], name="Train acc (max)", mode="lines+markers",
                             line=dict(color="#F5B84B", dash="dot")))
    fig.add_trace(go.Scatter(x=g[hp1], y=g["val_acc"], name="Val acc (max)", mode="lines+markers",
                             line=dict(color="#2ECC8F")))
    fig.add_trace(go.Bar(x=g[hp1], y=g["val_macro_f1"], name="Val macro F1 (max)", marker_color="#5B8CFF", opacity=.75))
    fig.update_layout(title=f"Effect of {hp1}", xaxis_title=hp1, yaxis=dict(range=[max(0, g["val_macro_f1"].min() - .08), 1.02]))
    p1, p2 = st.columns(2)
    p1.plotly_chart(style(fig, 400), width="stretch")
    if hp2:
        pv = tab.assign(**{hp1: tab[hp1].astype(str), hp2: tab[hp2].astype(str)}).pivot_table(
            index=hp2, columns=hp1, values="val_macro_f1", aggfunc="max")
        fig = go.Figure(go.Heatmap(z=pv.values, x=pv.columns, y=pv.index, colorscale="Viridis",
                                   text=np.round(pv.values, 3), texttemplate="%{text}",
                                   colorbar=dict(title="val F1")))
        fig.update_layout(title=f"{hp1} × {hp2}  (best val macro F1)", xaxis_title=hp1, yaxis_title=hp2)
        p2.plotly_chart(style(fig, 400, legend=False), width="stretch")
    st.markdown("##### Top 10 configurations")
    top10 = tab.head(10).copy()
    top10[hps] = top10[hps].astype(str)
    st.dataframe(top10.style.format({m: "{:.4f}" for m in metrics}), width="stretch", hide_index=True)

# --------------------------------------------------------------------------- #
# TAB 6 - Data explorer
# --------------------------------------------------------------------------- #
with tab_data:
    f1, f2 = st.columns(2)
    inds = f1.multiselect("Industry", sorted(raw_train.industry.unique()), default=[])
    ctry = f2.multiselect("Country", sorted(raw_train.country.unique()), default=[])
    d = raw_train
    if inds:
        d = d[d.industry.isin(inds)]
    if ctry:
        d = d[d.country.isin(ctry)]
    st.caption(f"{len(d):,} jobs selected")
    if len(d) == 0:
        st.warning("No jobs match these filters.")
    else:
        e1, e2 = st.columns([2, 3])
        vc = d[wc.TARGET].value_counts().reindex(CLASS_ORDER).fillna(0)
        fig = go.Figure(go.Pie(labels=vc.index, values=vc.values, hole=.55, marker=dict(colors=[COLORS[c] for c in vc.index]),
                               sort=False))
        fig.update_layout(title="Outlook distribution")
        e1.plotly_chart(style(fig, 400), width="stretch")
        ct = pd.crosstab(d.job_title, d[wc.TARGET], normalize="index").reindex(columns=CLASS_ORDER).fillna(0)
        ct = ct.sort_values("High Demand")
        fig = go.Figure()
        for c in CLASS_ORDER:
            fig.add_trace(go.Bar(y=ct.index, x=ct[c], name=c, orientation="h", marker_color=COLORS[c]))
        fig.update_layout(barmode="stack", title="Outlook by job title", xaxis=dict(tickformat=".0%"))
        e2.plotly_chart(style(fig, 400), width="stretch")

        sm = d.sample(min(3500, len(d)), random_state=0)
        xcol, ycol = st.columns(2)
        xv = xcol.selectbox("X axis", wc.NUMERIC, index=wc.NUMERIC.index("automation_risk_pct"))
        yv = ycol.selectbox("Y axis", wc.NUMERIC, index=wc.NUMERIC.index("projected_growth_2030"))
        fig = px.scatter(sm, x=xv, y=yv, color=wc.TARGET, color_discrete_map=COLORS, opacity=.6,
                         hover_data=["job_title", "industry", "country"],
                         category_orders={wc.TARGET: CLASS_ORDER})
        fig.update_traces(marker=dict(size=6))
        st.plotly_chart(style(fig, 460), width="stretch")

        h1, h2 = st.columns(2)
        corr = d[wc.NUMERIC].corr()
        fig = go.Figure(go.Heatmap(z=corr.values, x=[c.replace("_", " ") for c in corr.columns],
                                   y=[c.replace("_", " ") for c in corr.index], colorscale="RdBu", zmid=0,
                                   zmin=-1, zmax=1, text=np.round(corr.values, 2), texttemplate="%{text}"))
        fig.update_layout(title="Correlation of numeric features", yaxis=dict(autorange="reversed"))
        h1.plotly_chart(style(fig, 520, legend=False), width="stretch")
        bv = h2.selectbox("Distribution of", wc.NUMERIC, index=wc.NUMERIC.index("median_salary_usd"))
        fig = px.box(d, x=wc.TARGET, y=bv, color=wc.TARGET, color_discrete_map=COLORS,
                     category_orders={wc.TARGET: CLASS_ORDER})
        h2.plotly_chart(style(fig, 460, legend=False), width="stretch")
