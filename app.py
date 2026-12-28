"""Run with python -m streamlit run app.py alongside the data folder."""
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from analysis_models import (
    CHAIN,
    FEATURES,
    FILES,
    FINAL,
    ROOT,
    experiment,
    explain,
    rebuild,
    study_site,
)

if "--rebuild" in sys.argv:
    rebuild().to_csv(ROOT / "rerun.csv", index=False)
    print("Saved rerun.csv")
    raise SystemExit


def lab(site, t):
    raw = pd.read_csv(ROOT / "results" / "experiments.csv")

    def ratio(a, b):
        return a / b.replace(0, np.nan)

    raw["F1"] = ratio(2 * raw.TP, 2 * raw.TP + raw.FN + raw.FP)
    raw["Recall"] = ratio(raw.TP, raw.TP + raw.FN)
    raw["Precision"] = ratio(raw.TP, raw.TP + raw.FP)
    raw["Days"] = raw.TN + raw.FP + raw.TP + raw.FN
    st.markdown(
        f'<div class="hero"><small>FLOODSENSE &nbsp; / &nbsp; 05</small><b>{site} · {t("Model experiments", "ماڈل کے تجربات")}</b><div>{t("Three-day high-flow classification · Historical simulation", "تین دن بعد بلند بہاؤ کی درجہ بندی")}</div></div>',
        unsafe_allow_html=True,
    )
    st.caption(
        t(
            "Saved experiment results · Simulated flow only · No live flood alerts",
            "تاریخی نتائج · سیلاب کی حقیقی وارننگ نہیں",
        )
    )
    a, b = st.columns(2)
    name = a.selectbox(
        t("Model", "ماڈل"),
        ["Logistic regression", "Random forest", "XGBoost", "Decision tree"],
    )
    variants = ["Original", "14-day", "14-day + upstream"][
        : 2 if site == "Tarbela" else 3
    ]
    variant = b.selectbox(
        t("Inputs", "معلومات"), variants, index=len(variants) - 1, key="inputs" + site
    )
    if site == "Tarbela":
        st.caption(
            t(
                "Tarbela has no upstream site in this dataset.",
                "تربیلا سے اوپر کا ڈیٹا دستیاب نہیں۔",
            )
        )
    elif variant == variants[2]:
        st.caption(
            f"{CHAIN[CHAIN.index(site) - 1]} → {site} · "
            + t(
                "Upstream flow, three-day change and seven-day precipitation",
                "بالائی بہاؤ، تین دن کی تبدیلی اور ہفتہ وار بارش",
            )
        )
    sample = raw[raw.Site == site]
    final = sample[sample.Period == FINAL]
    selected = final[(final.Model == name) & (final.Inputs == variant)].iloc[0]
    original = final[(final.Model == name) & (final.Inputs == "Original")].iloc[0]
    st.markdown(
        "**2023–2025** · "
        + t(
            "Changes are relative to the same model with original inputs.",
            "فرق اسی ماڈل کی اصل معلومات کے مقابلے میں ہے۔",
        )
    )
    for box, k, label in zip(
        st.columns(4),
        ["F1", "TP", "FN", "FP"],
        [
            "F1",
            t("Hits", "درست"),
            t("Misses", "چھوٹ گئے"),
            t("False alarms", "غلط انتباہات"),
        ],
    ):
        delta = selected[k] - original[k]
        box.metric(
            label,
            f"{selected[k]:.3f}" if k == "F1" else str(selected[k]),
            f"{delta:+.3f}" if k == "F1" else f"{delta:+d}",
            delta_color="inverse" if k in ["FN", "FP"] else "normal",
            border=True,
        )
    if site == "Sukkur":
        result = t("Caught", "درست") if selected.Aug28 else t("Missed", "غلط")
        st.info(
            f"**{result}** · 28 → 31 Aug 2025 · "
            + t(
                "Simulated flow reached 17,781.8 m³/s. The original random forest missed this high day.",
                "بہاؤ 17,781.8 تک پہنچا۔ اصل رینڈم فاریسٹ اس کی پیش گوئی نہ کر سکا۔",
            )
        )
    one, two, three, four = st.tabs(
        [
            t("Confusion matrix", "نتائج"),
            t("Time validation", "سالانہ جانچ"),
            t("Across sites", "تمام مقامات"),
            t("Method & export", "طریقہ اور ڈاؤن لوڈ"),
        ]
    )
    with one:
        a, b = st.columns([1, 1.2])
        with a:
            mat = [[selected.TP, selected.FN], [selected.FP, selected.TN]]
            fig = go.Figure(
                go.Heatmap(
                    z=[[1, 0], [0, 1]],
                    text=mat,
                    texttemplate="%{text}",
                    textfont=dict(size=25, color="white"),
                    x=["Predicted high", "Predicted normal"],
                    y=["Simulated high", "Simulated normal"],
                    colorscale=[[0, "#994325"], [1, "#086e69"]],
                    showscale=False,
                    xgap=5,
                    ygap=5,
                    hovertemplate="%{y} · %{x}<br>%{text} days<extra></extra>",
                )
            )
            fig.update_layout(
                height=290, margin=dict(l=0, t=10, b=0, r=0), yaxis_autorange="reversed"
            )
            st.plotly_chart(fig, width="stretch")
        with b:
            st.markdown("**" + t("Compare inputs", "معلومات کا موازنہ") + "**")
            st.dataframe(
                final[final.Model == name][
                    ["Inputs", "F1", "Recall", "Precision", "FN", "FP"]
                ].round(3),
                hide_index=True,
                width="stretch",
                height="content",
            )
            st.caption(
                t(
                    "FN = missed high days. FP = false alarms. Green cells are correct. Normal means at or below the research threshold.",
                    "FN چھوٹ جانے والے دن، FP غلط انتباہات۔ سبز خانے درست ہیں۔",
                )
            )
        st.dataframe(
            final[
                ["Model", "Inputs", "F1", "Recall", "Precision", "TP", "FN", "FP", "TN"]
            ]
            .sort_values("F1", ascending=False)
            .round(3),
            hide_index=True,
            width="stretch",
            height="content",
        )
    with two:
        st.write(
            t(
                "Each annual test uses only earlier years for training. The local 95th percentile is recalculated for each fold.",
                "ہر سال جانچ سے پہلے صرف پچھلے سالوں پر تربیت دی گئی۔",
            )
        )
        folds = sample[(sample.Period != FINAL) & (sample.Model == name)]
        st.dataframe(
            folds[
                [
                    "Period",
                    "Inputs",
                    "Threshold",
                    "Days",
                    "TP",
                    "FN",
                    "FP",
                    "F1",
                    "Recall",
                ]
            ].round(3),
            hide_index=True,
            width="stretch",
            height="content",
        )
        st.caption(
            "Blank ratios have zero denominators. Consecutive high days may belong to one event."
        )
    with three:
        grid = (
            raw[(raw.Model == name) & (raw.Period == FINAL)]
            .pivot(index="Site", columns="Inputs", values="F1")
            .reindex(CHAIN)
        )
        grid["Upstream gain vs 14-day"] = grid["14-day + upstream"] - grid["14-day"]
        st.markdown(f"**{name} · F1 · 2023–2025**")
        gain = grid["Upstream gain vs 14-day"].dropna()
        count = int((gain > 0).sum())
        st.info(
            t(
                f"Adding upstream data improved F1 at {count} of {len(gain)} sites compared with 14-day inputs alone.",
                f"بالائی ڈیٹا سے {len(gain)} میں سے {count} مقامات پر ایف ون بہتر ہوا۔",
            )
        )
        display = grid[
            ["Original", "14-day", "14-day + upstream", "Upstream gain vs 14-day"]
        ].copy()
        for col in display:
            display[col] = display[col].map(
                lambda value: "N/A" if pd.isna(value) else f"{value:.3f}"
            )
        st.dataframe(display, width="stretch")
        st.caption(
            t(
                "Tarbela is the first location in this dataset. There is no upstream comparison for it. Differences use unrounded scores.",
                "تربیلا اس ڈیٹا میں پہلا مقام ہے۔ اس سے اوپر کے مقام کا ڈیٹا دستیاب نہیں۔",
            )
        )
    with four:
        st.markdown("""**Design**  
Each site has its own model. Original inputs cover daily flow, its three-day change, weekly mean, three- and seven-day precipitation and calendar season. The next version adds 14-day precipitation and 14-day discharge change. This shortens training by eight initial rows. The upstream version uses the same rows as the 14-day version and adds the next available upstream cell. Persistence repeats today's classification.

**Limits**  
The annual folds run from 2019 through 2022. Training starts in 2015 and ends before each evaluation year, excluding labels that cross the boundary. Only three-day targets within the evaluation window count. The 2023–2025 results cover 1,093 dates. These years were examined before developing the extension, so comparisons are exploratory. Inputs assume complete daily data. No gauge or inundation validation has been performed.

**Reproduction**  
The dashboard uses bundled summary counts from the original six CSV files. To repeat training separately, install xgboost, then run `python app.py --rebuild` in this folder. This writes rerun.csv without changing the snapshot. Reference run used scikit-learn 1.8.0 and XGBoost CPU 3.5.0. Aug28 encodes the 2025-08-28 high prediction as 1 or 0, with −1 for earlier folds.""")
        st.download_button(
            "Download all results",
            raw.to_csv(index=False),
            "FloodSense-experiments.csv",
            "text/csv",
        )
    st.caption(
        "[Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) · [GloFAS via Open-Meteo](https://open-meteo.com/en/docs/flood-api) · Copernicus CEMS / ECMWF · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Adapted daily data"
    )


st.set_page_config(page_title="FloodSense · Indus", page_icon="🌊", layout="wide")
st.markdown(
    """<style>
.block-container {padding-top:3.6rem;max-width:1530px}
.hero{background:linear-gradient(110deg,#09253d,#07515d);color:white;border-radius:18px;padding:24px 28px;position:relative;overflow:hidden;margin-bottom:18px}
.hero svg{position:absolute;right:0;top:0;height:100%;width:44%}
.hero b{font-size:clamp(26px,3vw,42px);letter-spacing:-1px;display:block;position:relative}
.hero small{color:#9ff2dc;letter-spacing:2px;font-weight:700}
.hero div{position:relative;font-size:15px}
[data-testid=stMetric]{border-top:3px solid #16a399;border-radius:12px}
[data-testid=stMetricValue]{font-weight:650}
@media(max-width:850px){.hero svg{opacity:.22}}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_data
def run(site, stamp):
    return experiment(site)


BARRAGES = ["Guddu", "Sukkur", "Kotri"]
# Inflows (cusecs) and published current levels in the same site order.
OBS = {
    "2025-08-30": ([389300, 315200, 262700], "MLL"),
    "2025-08-31": ([322800, 303500, 273800], "LLL"),
    "2025-09-01": ([318200, 285500, 273800], "LLL"),
    "2025-09-03": ([369600, 300600, 266800], "MLL"),
    "2025-09-04": ([337800, 330800, 248700], "LLL"),
    "2025-09-05": ([359600, 331200, 238700], "LLL"),
    "2025-09-06": ([361000, 329600, 237900], "LLL"),
    "2025-09-07": ([390700, 324000, 244300], "MLL"),
    "2025-09-08": ([401600, 340800, 236100], "MLL"),
    "2025-09-09": ([443500, 374800, 233800], "MLL"),
    "2025-09-10": ([502800, 400400, 253100], "---"),
    "2025-09-11": ([502900, 441000, 257800], "---"),
    "2025-09-12": ([512662, 491760, 269084], "MML"),
    "2025-09-13": ([544658, 470580, 262509], "HML"),
    "2025-09-14": ([612269, 488820, 274129], "HML"),
    "2025-09-15": ([635759, 538916, 278786], "HML"),
    "2025-09-16": ([611051, 571800, 293017], "HHL"),
    "2025-09-17": ([581086, 571800, 300853], "HHM"),
    "2025-09-18": ([503794, 562175, 306053], "MHL"),
    "2025-09-19": ([426847, 491850, 315800], "MML"),
    "2025-09-20": ([319180, 420470, 341595], "LMM"),
    "2025-09-21": ([273651, 351953, 360752], "LLM"),
    "2025-09-28": ([160175, 133070, 406615], "NNM"),
}


@st.cache_data
def compare_reports(site, stamp):
    d = study_site(site, observations=True)
    n = BARRAGES.index(site)
    dates = pd.to_datetime(list(OBS))
    out = d.loc[dates].copy()
    out.index.name = "Report date"
    out["Input date"] = (dates - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    out["Cusecs"] = [values[n] for values, levels in OBS.values()]
    out["PDMA level"] = [
        dict(L="Low", M="Medium", H="High", N="Normal").get(levels[n], "Unstated")
        for values, levels in OBS.values()
    ]
    out["Gauge m³/s"] = out.Cusecs * 0.028316846592
    out["PDF"] = [
        "https://pdma.gos.pk/Documents/Monsoon/Monsoon_2025/Alerts_%26_Advisories/Weather_Alert%20Dated%20"
        + day.strftime("%d-%m-%Y")
        + ".pdf"
        for day in dates
    ]
    return out


def history(site, t):
    if site not in BARRAGES:
        st.info(
            t(
                "This study covers three Sindh barrages. Choose Guddu, Sukkur or Kotri in the sidebar.",
                "سائیڈ بار سے گڈو، سکھر یا کوٹری منتخب کریں۔",
            )
        )
        return
    table = compare_reports(site, tuple(FILES[k].stat().st_mtime for k in CHAIN))
    st.markdown(
        f'<div class="hero"><small>INDUS RIVER &nbsp; / &nbsp; SINDH &nbsp; / &nbsp; 2025</small><b>{site} · {t("Barrage records", "بیراج کا ریکارڈ")}</b><div>{t("23 dated PDMA reports · 30 August to 28 September", "۳۰ اگست سے ۲۸ ستمبر تک کی ۲۳ رپورٹس")}</div></div>',
        unsafe_allow_html=True,
    )
    st.caption(
        t(
            "Historical comparison only. Model labels describe simulated flow. Official flood levels follow a separate classification.",
            "یہ تاریخی موازنہ ہے۔ ماڈل اور سرکاری سیلاب کی درجہ بندی الگ ہیں۔",
        )
    )
    a, b = st.columns(2)
    selected = a.selectbox(
        t("Report date", "رپورٹ کی تاریخ"),
        table.index.strftime("%Y-%m-%d").tolist(),
        index=1,
    )
    choice = b.selectbox(
        t("Three-day model", "تین دن کا ماڈل"),
        ["Logistic + upstream", "Original forest"],
    )
    row = table.loc[selected]
    st.write(
        f"**{row['Input date']} → {selected}** · "
        + t(
            "Inputs through the first date, report on the second.",
            "پہلی تاریخ تک کی معلومات، دوسری تاریخ کی رپورٹ۔",
        )
    )
    for box, label, val in zip(
        st.columns(4),
        [
            t("Model prediction", "پیش گوئی"),
            t("Simulated class", "ماڈل کی درجہ بندی"),
            t("PDMA level", "سرکاری سطح"),
            t("06:00 inflow · cusecs", "صبح چھ بجے کیوسک"),
        ],
        [row[choice], row["Simulated class"], row["PDMA level"], f"{row.Cusecs:,.0f}"],
    ):
        box.metric(label, val, border=True)
    st.markdown(
        f"[{t('Open the Sindh PDMA report', 'سرکاری رپورٹ کھولیں')} ↗]({row.PDF})"
    )
    st.info(
        t(
            f"Reported inflow was {row['Gauge m³/s']:,.0f} m³/s at 06:00 Pakistan time. The nearby daily simulation was {row['Simulated m³/s']:,.0f} m³/s. The model’s high-flow cutoff was {row['Cutoff']:,.0f} m³/s.",
            f"صبح چھ بجے بہاؤ {row['Gauge m³/s']:,.0f}، روزانہ سمیولیٹڈ بہاؤ {row['Simulated m³/s']:,.0f} اور ماڈل کی حد {row['Cutoff']:,.0f} مکعب میٹر فی سیکنڈ تھی۔",
        )
    )
    tab, log, notes = st.tabs(
        [
            t("Flow timeline", "بہاؤ"),
            t("Daily evidence", "روزانہ ریکارڈ"),
            t("Reading the results", "تشریح"),
        ]
    )
    with tab:
        fig = go.Figure()
        for k, color, shape in [
            ("Gauge m³/s", "#126c66", "circle"),
            ("Simulated m³/s", "#a04525", "diamond"),
        ]:
            series = table[k].asfreq("D")
            fig.add_scatter(
                x=series.index,
                y=series,
                mode="lines+markers",
                name=k,
                line_color=color,
                marker_symbol=shape,
                connectgaps=False,
            )
        fig.add_vline(
            x=pd.Timestamp(selected).timestamp() * 1000,
            line_dash="dot",
            line_color="#687892",
        )
        fig.update_layout(
            height=345,
            hovermode="x unified",
            margin=dict(l=0, t=15, r=15, b=0),
            yaxis_title="m³/s",
            legend=dict(orientation="h", y=-0.18),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            t(
                "Gaps indicate dates with no included report. Highest values among the included dates are listed below.",
                "خالی جگہیں ان تاریخوں کی ہیں جن کی رپورٹ شامل نہیں۔",
            )
        )
        for key in ["Gauge m³/s", "Simulated m³/s"]:
            st.write(
                f"**{key}** · {', '.join(table.index[table[key] == table[key].max()].strftime('%d %b %Y'))} · {table[key].max():,.1f}"
            )
    with log:
        out = table.reset_index()
        out["Report date"] = out["Report date"].dt.strftime("%Y-%m-%d")
        out = out[
            [
                "Report date",
                "PDMA level",
                "Cusecs",
                "Gauge m³/s",
                "Simulated m³/s",
                "Simulated class",
                "Input date",
                "Logistic + upstream",
                "Original forest",
                "Cutoff",
                "PDF",
            ]
        ]
        st.dataframe(
            out.round(2),
            hide_index=True,
            column_config={
                "PDF": st.column_config.LinkColumn("Source", display_text="PDF")
            },
            width="stretch",
        )
        st.download_button(
            t("Download comparison", "ریکارڈ ڈاؤن لوڈ کریں"),
            out.to_csv(index=False).encode("utf-8-sig"),
            site + "-PDMA-2025.csv",
            "text/csv",
        )
    with notes:
        st.markdown("""**Sources and coverage**

Sindh PDMA weather alerts, page 1. The 23 available dates cover three barrages. September 2 and 22–27 are absent within this window. We used the current status in the narrative, never the next-day forecast. September 10 and 11 have inflow readings but no current level coded. Inflows through September 11 use the observation table in thousands of cusecs. Later dates use the narrative's 06:00 readings. One cusec equals 0.028316846592 m³/s.

**How to interpret the comparison**

A 06:00 snapshot at a barrage and a daily simulated grid value differ in location, timing and measurement method. Dates are matched by calendar day. The 2015–2022 local 95th percentile defines high simulated discharge. Below or equal is labelled Other. Models use data through three days earlier, assuming complete daily inputs. These are retrospective estimates. The logistic model includes 14-day local features and upstream inputs. The original random forest uses local inputs only.

This sample covers part of one monsoon, with repeated days from the same events. Do not infer flood probability, flooded land area or operational warning accuracy from it. Phase 5 scores still measure performance against simulated labels.""")
    st.caption(
        "[Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) · [GloFAS / Copernicus CEMS](https://open-meteo.com/en/docs/flood-api) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Sindh PDMA daily reports"
    )


with st.sidebar:
    st.markdown("### 🌊 FloodSense")
    ur = st.radio("Language / زبان", ["English", "اردو"], horizontal=True) == "اردو"

    def t(a, b):
        return b if ur else a

    st.divider()
    site = st.selectbox(
        t("River grid near", "دریائی مقام"),
        list(FILES),
        index=list(FILES).index("Sukkur"),
        key="site",
    )
    page = st.radio(
        t("View", "صفحہ"),
        [
            t("Barrage records", "بیراج کا ریکارڈ"),
            t("Model experiments", "ماڈل کے تجربات"),
            t("Original dashboard", "اصل ڈیش بورڈ"),
        ],
    )
if page in ["Barrage records", "بیراج کا ریکارڈ"]:
    history(site, t)
    st.stop()
if page in ["Model experiments", "ماڈل کے تجربات"]:
    lab(site, t)
    st.stop()
with st.sidebar:
    data, scores, cut, fitted, reference = run(site, FILES[site].stat().st_mtime)
    method = st.selectbox(
        t("Prediction method", "پیش گوئی کا طریقہ"), scores.index, index=3, key="method"
    )
    year = st.selectbox(
        t("Year of prediction", "پیش گوئی کا سال"), [2025, 2024, 2023], key="yr"
    )
    st.caption(
        t(
            "The year changes the replay. Scores cover the full test period.",
            "سال کا انتخاب صرف گراف اور روزانہ کے نتائج بدلتا ہے۔",
        )
    )
    st.divider()
    st.caption(t("Training · 2015–2022", "تربیت · 2015–2022"))
    st.caption(t("Testing · 2023–2025", "جانچ · 2023–2025"))
    st.warning(
        t(
            "Historical simulation only. Do not use for flood alerts.",
            "یہ تاریخی مطالعہ ہے۔ سیلاب کی وارننگ کے لیے استعمال نہ کریں۔",
        )
    )

waves = "".join(
    f'<path d="M -10 {90 + i * 6} C 120 {140 + i * 7} 150 {-65 + i * 6} 310 {60 + i * 7} S 480 {70 + i * 4} 540 {15 + i * 5}" fill="none" stroke="#7af7dc" opacity="{0.15 + i * 0.022}"/>'
    for i in range(18)
)
st.markdown(
    f"""<div class="hero"><svg viewBox="0 0 520 180" preserveAspectRatio="none" aria-hidden="true">{waves}</svg>
<small>INDUS RIVER &nbsp; / &nbsp; {site.upper()}</small><b>FloodSense Pakistan</b>
<div>{t("Three-day high-flow predictions · Historical study", "دریا میں تین دن بعد بلند بہاؤ کی پیش گوئی · تاریخی مطالعہ")}</div></div>""",
    unsafe_allow_html=True,
)
r = scores.loc[method]
st.markdown(f"**{method}**  ·  {t('Test results', 'نتائج')} 2023–2025")
for box, label, value in zip(
    st.columns(4),
    [
        t("High days caught", "درست پیش گوئیاں"),
        t("Missed high days", "چھوٹ جانے والے دن"),
        t("False alarms", "غلط انتباہات"),
        t("F1 score", "ایف ون اسکور"),
    ],
    [
        f"{int(r.Hits)} / {int(data.high.sum())}",
        int(r.Misses),
        int(r.False_alarms),
        f"{r.F1:.3f}",
    ],
):
    box.metric(label, value, border=True)

replay, why, compare, network, locations = st.tabs(
    [
        t("River & rainfall", "بہاؤ اور بارش"),
        t("Explain prediction", "پیش گوئی کی وضاحت"),
        t("Compare models", "ماڈل کا موازنہ"),
        t("Compare locations", "مقامات کا موازنہ"),
        t("Map & research notes", "نقشہ اور تحقیق"),
    ]
)
with replay:
    part = data.loc[str(year)].copy()
    st.subheader(f"{site}  ·  {year}")
    st.caption(
        t(
            f"Each date shows local precipitation that day and simulated flow three days later. Dashed line = high-flow threshold of {cut:,.1f} m³/s.",
            f"ہر تاریخ پر اسی دن کی بارش اور تین دن بعد کا بہاؤ دکھایا گیا ہے۔ بلند بہاؤ کی حد {cut:,.1f} مکعب میٹر فی سیکنڈ ہے۔",
        )
    )
    chart = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.74, 0.26],
    )
    chart.add_trace(
        go.Scatter(
            x=part.index,
            y=part.future_flow,
            name=t("Flow at day +3", "تین دن بعد بہاؤ"),
            line=dict(color="#0c9795", width=2.4),
            fill="tozeroy",
            fillcolor="rgba(19,175,164,.09)",
            hovertemplate="%{y:,.1f} m³/s<extra></extra>",
        ),
        1,
        1,
    )
    chart.add_hline(y=cut, line_dash="dash", line_color="#b9862c", row=1, col=1)
    for actual, pred, label, color, symbol in [
        (1, 1, t("Hit", "درست"), "#118258", "circle"),
        (1, 0, t("Miss", "غلط منفی"), "#e45838", "x"),
        (0, 1, t("False alarm", "غلط انتباہ"), "#8966ca", "diamond"),
    ]:
        rows = part[(part.high == actual) & (part[method] == pred)]
        chart.add_trace(
            go.Scatter(
                x=rows.index,
                y=rows.future_flow,
                mode="markers",
                name=label,
                marker=dict(size=8, color=color, symbol=symbol),
            ),
            1,
            1,
        )
    chart.add_trace(
        go.Bar(
            x=part.index,
            y=part.precipitation_sum,
            name=t("Precipitation", "بارش"),
            marker_color="#528ad0",
        ),
        2,
        1,
    )
    chart.update_yaxes(title_text="m³/s", row=1, col=1)
    chart.update_yaxes(title_text="mm", row=2, col=1)
    chart.update_layout(
        height=405,
        margin=dict(l=5, r=10, t=8, b=0),
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.12),
        bargap=0.05,
    )
    st.plotly_chart(chart, width="stretch", config={"displaylogo": False})
    with st.container(border=True):
        a, b = st.columns([1, 2])
        day = a.selectbox(
            t("Prediction date", "تاریخ"),
            part.index.strftime("%Y-%m-%d").tolist(),
            index=part.index.get_loc(part.future_flow.idxmax()),
            key=site + str(year),
        )
        v = part.loc[day]

        def status(x):
            return (
                t("High", "بلند")
                if x
                else t("At or below threshold", "حد سے کم یا برابر")
            )

        b.markdown(
            f"**{v.target_date.date()}**  ·  {t('Prediction', 'پیش گوئی')} — {status(v[method])}"
        )
        b.write(
            f"{t('Simulated outcome', 'بہاؤ کا نتیجہ')} — {status(v.high)} ({v.future_flow:,.1f} m³/s)"
        )
        b.caption(
            t(
                f"Inputs on {day} · Flow {v.flow:,.1f} m³/s · 7-day precipitation {v.rain_7d:.1f} mm",
                f"بہاؤ {v.flow:,.1f} m³/s · سات دن کی بارش {v.rain_7d:.1f} mm",
            )
        )
    st.download_button(
        t("Download daily results", "روزانہ کے نتائج ڈاؤن لوڈ کریں"),
        part.to_csv(),
        f"{site}-{year}.csv",
        "text/csv",
    )
with why:
    st.subheader(f"{site} · {day} → {v.target_date.date()}")
    st.caption(
        t(
            "Change the date under River & rainfall. The default example targets the year's highest simulated flow.",
            "تاریخ بدلنے کے لیے بہاؤ اور بارش کے ٹیب میں جائیں۔",
        )
    )
    st.write(
        f"**{method}** · {t('Prediction', 'پیش گوئی')} — {status(v[method])}  |  {t('Simulated outcome', 'نتیجہ')} — {status(v.high)}"
    )
    if method == "Persistence":
        st.info(
            t(
                "Persistence repeats today's classification. Its only input is today's flow compared with the threshold.",
                "یہ طریقہ آج کے بہاؤ کی درجہ بندی دہراتا ہے۔",
            )
        )
        st.write(f"{v.flow:,.1f} m³/s · {t('Threshold', 'حد')} {cut:,.1f} m³/s")
    else:
        base, p, phi = explain(fitted[method], reference, v)
        labels = [
            t("Current flow", "آج کا بہاؤ"),
            t("3-day flow change", "تین دن کی تبدیلی"),
            t("7-day mean flow", "ہفتہ وار اوسط بہاؤ"),
            t("3-day precipitation", "تین دن کی بارش"),
            t("7-day precipitation", "سات دن کی بارش"),
            t("Season", "موسم"),
        ]
        values = (
            [f"{v[k]:,.2f} m³/s" for k in FEATURES[:3]]
            + [f"{v[k]:.1f} mm" for k in FEATURES[3:5]]
            + [day]
        )
        a, b, c = st.columns(3)
        a.metric(t("Reference score", "حوالہ اسکور"), f"{base:.2%}", border=True)
        b.metric(t("High-flow score", "بلند بہاؤ کا اسکور"), f"{p:.2%}", border=True)
        c.metric(t("Decision boundary", "فیصلے کی حد"), "50%", border=True)
        st.caption(
            t(
                "This score describes the model’s classification of simulated high flow. It does not measure the chance of flooding.",
                "یہ اسکور بلند بہاؤ کے لیے ہے۔ اس سے سیلاب کا امکان معلوم نہیں ہوتا۔",
            )
        )
        report = pd.DataFrame(
            {
                "Input": labels,
                "Value": values,
                "Contribution (percentage points)": 100 * phi,
            }
        ).sort_values("Contribution (percentage points)")
        effects = report.iloc[:, 2]
        chart = go.Figure(
            go.Bar(
                x=effects,
                y=report.Input,
                orientation="h",
                marker_color=["#07796e" if x >= 0 else "#b54b26" for x in effects],
                text=[f"{x:+.2f}" for x in effects],
                textposition="outside",
                cliponaxis=False,
                customdata=report.Value,
                hovertemplate="%{y} · %{customdata}<br>%{x:+.3f} pp<extra></extra>",
            )
        )
        pad = max(0.1, max(abs(effects)) * 0.28)
        chart.update_layout(
            height=340,
            margin=dict(l=0, r=14, t=5, b=0),
            xaxis=dict(
                range=[min(0, min(effects)) - pad, max(0, max(effects)) + pad],
                title=t(
                    "Change in score · percentage points",
                    "اسکور میں تبدیلی · فیصد پوائنٹس",
                ),
                zeroline=True,
                zerolinecolor="#8198a3",
            ),
        )
        st.plotly_chart(chart, width="stretch", config={"displaylogo": False})
        st.write(
            t(
                "Positive values raise the score above the reference. Negative values lower it. The contributions sum to the score change before rounding.",
                "مثبت اعداد اسکور بڑھاتے ہیں اور منفی اعداد اسے کم کرتے ہیں۔",
            )
        )
        st.dataframe(
            report.round(4), hide_index=True, width="stretch", height="content"
        )
        with st.expander(t("How grouped SHAP works", "طریقہ کار")):
            st.write(
                t(
                    "We evaluate all 64 subsets of six input groups against 256 randomly sampled training days (seed 42). Season combines sine and cosine. Each bar averages the change from adding that group across possible orderings. These are exact Shapley values for this sampled reference. Correlated inputs may lead to unrealistic combinations. Contributions explain model behavior only, not physical causes.",
                    "چھ گروپوں کے تمام 64 مجموعوں کا موازنہ تربیتی ڈیٹا کے 256 منتخب دنوں سے کیا گیا ہے۔ یہ ماڈل کے فیصلے کی وضاحت ہے، قدرتی وجوہات کی نہیں۔",
                )
            )
        export = report.assign(
            site=site,
            method=method,
            issue_date=day,
            target_date=v.target_date.date(),
            reference_score=base,
            model_score=p,
            predicted_high=int(v[method]),
            simulated_high=int(v.high),
        )
        st.download_button(
            t("Download explanation", "تفصیل ڈاؤن لوڈ کریں"),
            export.to_csv(index=False),
            f"{site}-{day}-{method}-SHAP.csv",
            "text/csv",
        )

with compare:
    st.subheader(f"{site} · 2023–2025")
    st.dataframe(scores.round(3), width="stretch")
    baseline = scores.loc["Persistence"]
    st.info(
        t(
            f"Compared with repeating today's flow category, {method} changed the number of misses by {int(r.Misses - baseline.Misses):+d} and false alarms by {int(r.False_alarms - baseline.False_alarms):+d}.",
            f"آج کی حالت برقرار رہنے کے اندازے کی نسبت چھوٹ جانے والے دنوں میں تبدیلی {int(r.Misses - baseline.Misses):+d} اور غلط انتباہات میں تبدیلی {int(r.False_alarms - baseline.False_alarms):+d} ہے۔",
        )
    )
    st.write(
        t(
            "Precision asks how often a high prediction was right. Recall asks how many high days were caught. F1 balances the two. Consecutive high days may belong to one event.",
            "پریسیژن بتاتا ہے کہ بلند بہاؤ کی کتنی پیش گوئیاں درست تھیں۔ ریکال بتاتا ہے کہ بلند بہاؤ کے کتنے دن پہچانے گئے۔ ایف ون دونوں کو یکجا کرتا ہے۔",
        )
    )
    st.download_button(
        t("Download model scores", "نتائج ڈاؤن لوڈ کریں"),
        scores.to_csv(),
        f"{site}-scores.csv",
        "text/csv",
    )
with network:
    st.subheader(f"{method} · 2023–2025")
    st.caption(
        t(
            "All sites use the same dates but each has its own high-flow threshold. F1 measures prediction performance, not flood severity.",
            "ہر مقام پر بلند بہاؤ کی حد الگ ہے۔ ایف ون ماڈل کی کارکردگی دکھاتا ہے، سیلاب کی شدت نہیں۔",
        )
    )
    records = []
    for name, path in FILES.items():
        _, s, limit, _, _ = run(name, path.stat().st_mtime)
        score = s.loc[method]
        records.append(
            {
                "Location": name,
                "F1": score.F1,
                "Baseline F1": s.loc["Persistence", "F1"],
                "Recall": score.Recall,
                "Hits": int(score.Hits),
                "Misses": int(score.Misses),
                "False alarms": int(score.False_alarms),
                "Threshold (m³/s)": round(limit, 1),
            }
        )
    table = pd.DataFrame(records).sort_values("F1")
    fig = go.Figure()
    for key, color in [("F1", "#07847c"), ("Baseline F1", "#96a9bf")]:
        fig.add_bar(
            x=table[key],
            y=table.Location,
            orientation="h",
            name=key,
            marker_color=color,
            text=table[key].map("{:.3f}".format),
            textposition="outside",
            cliponaxis=False,
        )
    fig.update_layout(
        barmode="group",
        height=420,
        xaxis_range=[0, 1.1],
        margin=dict(t=10, b=0, l=10, r=30),
        legend=dict(orientation="h", y=-0.1),
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    st.dataframe(
        table.iloc[::-1].round(3), hide_index=True, width="stretch", height="content"
    )
    st.caption(
        t(
            "The baseline repeats today's high or normal status three days later. Nearby locations may share the same river events.",
            "بنیادی طریقہ آج کے بہاؤ کی درجہ بندی تین دن بعد بھی برقرار رکھتا ہے۔",
        )
    )
    st.download_button(
        t("Download site comparison", "موازنہ ڈاؤن لوڈ کریں"),
        table.to_csv(index=False),
        f"sites-{method}.csv",
        "text/csv",
    )

with locations:
    coords = pd.concat(
        [
            pd.read_csv(path, nrows=1)[["latitude", "longitude"]].assign(Site=name)
            for name, path in FILES.items()
        ],
        ignore_index=True,
    )
    coords["color"] = coords.Site.map(lambda x: "#099884" if x == site else "#5472bd")
    st.map(coords, zoom=4, color="color", size=13500, height=360)
    st.dataframe(coords.drop(columns="color"), hide_index=True)
    st.write(
        t(
            "Green marks the selected grid. These are approximate river cells. Map tiles need internet.",
            "سبز نشان منتخب مقام ہے۔ یہ اندازاً دریائی مقامات ہیں۔ نقشے کے لیے انٹرنیٹ درکار ہے۔",
        )
    )
    st.write(
        t(
            "High means simulated discharge above the local 95th percentile in 2015–2022. Models use flow, recent changes, precipitation and season. The test uses 1,093 issue dates per location. The analysis assumes complete daily inputs and cannot establish actual flooding.",
            "بلند بہاؤ کی حد مقامی تاریخی بہاؤ کے 95ویں پرسنٹائل سے طے کی گئی ہے۔ ماڈل بہاؤ، بارش اور موسم استعمال کرتے ہیں۔ یہ نتائج حقیقی سیلاب کی تصدیق نہیں کرتے۔",
        )
    )
st.caption(
    "[Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) · [GloFAS via Open-Meteo](https://open-meteo.com/en/docs/flood-api) · Copernicus CEMS / ECMWF · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Adapted daily data"
)
