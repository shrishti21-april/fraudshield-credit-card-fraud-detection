from __future__ import annotations
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from fraudshield import load_transactions, train_and_compare, evaluate_probabilities, select_threshold, validate_upload

st.set_page_config(page_title="FraudShield | Risk Intelligence", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--ink:#182039;--muted:#77809a;--purple:#7465f2;--mint:#22b68a;--line:#e7eaf2}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)}
.stApp{background:radial-gradient(ellipse at 75% 0%,#efedff 0,transparent 24%),linear-gradient(180deg,#f7f8fc 0,#fbfcff 52%,#f7f8fc 100%)}
.block-container{max-width:1440px;padding:1.35rem 2.2rem 3rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#171c34 0%,#222747 100%);border-right:1px solid #303656}
[data-testid="stSidebar"] *{color:#e8eaff!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#afb6d0!important}
[data-testid="stSidebar"] [data-baseweb="select"]>div,[data-testid="stSidebar"] input{background:#2b3153!important;border-color:#41486b!important}
[data-testid="stSidebar"] [data-baseweb="select"] div{color:#f0f1ff!important}
[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"]{background:#988cff}
[data-testid="stMetric"]{background:linear-gradient(145deg,#fff,#fbfbff);border:1px solid #e7e9f2;border-radius:16px;padding:16px 18px;box-shadow:0 8px 25px #21264b0a;min-height:108px}
[data-testid="stMetricLabel"]{font-size:11px!important;color:#7e859c!important;font-weight:600}
[data-testid="stMetricValue"]{font:700 25px Manrope,sans-serif!important;color:#202642!important}
[data-testid="stMetricDelta"]{font-size:10px!important}
[data-testid="stTabs"] [role="tablist"]{gap:7px;border-bottom:1px solid #e6e8f0}
[data-testid="stTabs"] button[role="tab"]{border-radius:10px 10px 0 0;font-size:12px;font-weight:700;color:#7d8498;padding:10px 17px}
[data-testid="stTabs"] button[aria-selected="true"]{color:#6558dc;border-bottom:2px solid #7565ee;background:#f0efff}
.hero{display:flex;align-items:center;justify-content:space-between;gap:22px;padding:25px 28px;border:1px solid #e5e5f4;border-radius:21px;background:radial-gradient(circle at 88% 20%,#ddd9ff 0,transparent 27%),linear-gradient(110deg,#fff 0%,#fbfaff 60%,#f3f1ff 100%);box-shadow:0 14px 38px #28254e0c;margin-bottom:18px;overflow:hidden}
.hero-copy{max-width:730px}.hero-eyebrow{font-size:9px;letter-spacing:2px;font-weight:800;color:#7365e4}.hero h1{font:800 clamp(28px,3vw,39px)/1.08 Manrope,sans-serif;letter-spacing:-1.4px;margin:10px 0 8px;color:#1e2540}.hero h1 span{color:#6f60e5}.hero p{margin:0;color:#77809a;font-size:12px;line-height:1.65;max-width:680px}.hero-right{min-width:180px;text-align:right}.hero-score{font:800 35px Manrope,sans-serif;color:#6559da;letter-spacing:-1.5px}.hero-score-label{font-size:9px;color:#858ba0;letter-spacing:1px;font-weight:700}.hero-chip{display:inline-flex;align-items:center;gap:6px;border:1px solid #e8e6f4;border-radius:20px;padding:6px 10px;background:#ffffffa8;color:#5f6680;font-size:9px;font-weight:700;margin-top:10px}.online-dot{height:7px;width:7px;border-radius:50%;background:#35b98a;box-shadow:0 0 0 3px #e4f7ef}
.section-head{display:flex;align-items:flex-end;justify-content:space-between;margin:17px 1px 12px}.section-head h3{font:700 16px Manrope,sans-serif;margin:0;color:#232944}.section-head p{font-size:10px;color:#9198ab;margin:4px 0 0}.info-card{border:1px solid #e7e9f2;border-radius:15px;background:#fff;padding:16px 18px;box-shadow:0 6px 22px #20234108}.info-card h4{font:700 13px Manrope,sans-serif;margin:0 0 8px;color:#262c47}.info-card p{font-size:11px;line-height:1.65;color:#7e8599;margin:0}.signal-card{border-radius:14px;background:linear-gradient(115deg,#f1efff,#fff);border:1px solid #e5e1ff;padding:13px 15px;color:#56518e;font-size:11px;line-height:1.55}
div[data-testid="stPlotlyChart"]{border:1px solid #e9ebf2;border-radius:15px;background:#fff;padding:8px;box-shadow:0 6px 22px #20234107}
.stAlert{border-radius:12px;border:1px solid #e5e7ef}.stButton>button,.stDownloadButton>button{border-radius:9px;font-weight:600}.stFileUploader{border:1px dashed #c9c5ee;border-radius:13px;background:#faf9ff;padding:10px}
.footer{margin-top:25px;padding-top:13px;border-top:1px solid #e8eaf1;color:#a0a5b4;font-size:9px;display:flex;justify-content:space-between}
@media(max-width:850px){.block-container{padding:1rem 1rem 2rem}.hero{padding:20px;align-items:flex-start}.hero-right{min-width:115px}.hero-score{font-size:27px}}
</style>
""",unsafe_allow_html=True)

@st.cache_data(show_spinner="Downloading and checksum-verifying public data…")
def get_data(): return load_transactions()
@st.cache_resource(show_spinner="Training four model families on stratified train/validation/test partitions…")
def get_run(X,y): return train_and_compare(X,y)
try:
    X,y=get_data();run=get_run(X,y)
except Exception as exc:
    st.error(f"Could not load or train FraudShield: {exc}")
    st.code("python -m pip install -r requirements.txt\nstreamlit run app.py");st.stop()

fraud=int(y.sum());total=len(y);prevalence=100*fraud/total
with st.sidebar:
    st.markdown("<div style='font:800 20px Manrope;color:white;letter-spacing:-.5px'>◈ FraudShield</div><div style='font-size:9px;letter-spacing:1.6px;color:#9da6c8;margin:3px 0 23px'>RISK INTELLIGENCE LAB</div>",unsafe_allow_html=True)
    st.markdown("### Analysis controls")
    st.caption("Choose a model and operating policy")
    model_name=st.selectbox("Model family",list(run.models),index=list(run.models).index(str(run.ranking.iloc[0]["Model"])))
    threshold_mode=st.selectbox("Alert threshold policy",["Validation F1 optimum","Target validation recall","Cost-sensitive validation","Fixed 0.50 baseline"])
    target_recall=st.slider("Minimum recall target",.50,1.00,.90,.01) if threshold_mode=="Target validation recall" else .90
    if threshold_mode=="Cost-sensitive validation":
        st.caption("Set relative cost units (not monetary loss)")
        fp_cost=st.number_input("False alert cost",min_value=0.,value=1.,step=1.)
        fn_cost=st.number_input("Missed fraud cost",min_value=0.,value=100.,step=10.)
    else: fp_cost,fn_cost=1.,100.
    st.divider()
    st.markdown("<div style='font-size:9px;letter-spacing:1.3px;color:#9da6c8;font-weight:700'>DATA STATUS</div>",unsafe_allow_html=True)
    st.markdown(f"<div style='margin-top:7px;color:#e5e8fa;font-size:11px'>●&nbsp; Dataset verified<br>●&nbsp; {total:,} rows loaded<br>●&nbsp; {X.shape[1]} numeric features<br>●&nbsp; Seed 42 · stratified split</div>",unsafe_allow_html=True)
    st.divider()
    st.caption("Training uses train data. Thresholds use validation data. Final results use a separate test partition.")

vp=run.validation_probabilities[model_name];tp=run.test_probabilities[model_name]
strategy={"Validation F1 optimum":"f1","Target validation recall":"recall","Cost-sensitive validation":"cost","Fixed 0.50 baseline":"default"}[threshold_mode]
threshold=select_threshold(run.y_valid,vp,strategy,target_recall,fp_cost,fn_cost)
metrics=evaluate_probabilities(run.y_test,tp,threshold,fp_cost,fn_cost)

st.markdown(f"""
<div class="hero"><div class="hero-copy"><div class="hero-eyebrow">FRAUD DETECTION &nbsp;·&nbsp; MODEL EVALUATION</div><h1>See risk clearly.<br><span>Decide with evidence.</span></h1><p>Compare machine-learning models on a rare-event fraud dataset. Set an alert policy using validation data, inspect test-set performance, and score new transaction files.</p><div class="hero-chip"><i class="online-dot"></i> DATASET INTEGRITY VERIFIED</div><div class="hero-chip">60 / 20 / 20 STRATIFIED SPLIT</div></div><div class="hero-right"><div class="hero-score">{prevalence:.3f}%</div><div class="hero-score-label">FRAUD PREVALENCE</div><div class="hero-chip">{fraud:,} positive labels</div></div></div>
""",unsafe_allow_html=True)

k1,k2,k3,k4=st.columns(4)
k1.metric("Transactions analysed",f"{total:,}","Public benchmark")
k2.metric("Fraud examples",f"{fraud:,}","Rare positive class")
k3.metric("Input signals",f"{X.shape[1]}","Numeric features")
k4.metric("Model families",f"{len(run.models)}","Compared on validation PR-AUC")

# Higher-level dashboard sections are separated for a clean guided demo.
tab_overview,tab_models,tab_score,tab_method=st.tabs(["◉  Overview","▥  Model comparison","⇧  Score transactions","ⓘ  Methodology"])

with tab_overview:
    st.markdown(f"<div class='section-head'><div><h3>Test-set performance</h3><p>{model_name} · threshold {threshold:.4f} selected by {threshold_mode.lower()}</p></div><div class='hero-chip'>UNTOUCHED TEST DATA</div></div>",unsafe_allow_html=True)
    mcols=st.columns(6)
    for col,label,value in zip(mcols,["PR-AUC","ROC-AUC","Precision","Recall","F1 score","F2 score"],[metrics['average_precision'],metrics['roc_auc'],metrics['precision'],metrics['recall'],metrics['f1'],metrics['f2']]): col.metric(label,f"{value:.4f}")
    st.markdown("<div style='height:10px'></div>",unsafe_allow_html=True)
    cm=metrics['confusion_matrix']; pr=metrics['pr_curve']; roc=metrics['roc_curve']
    left,right=st.columns([.9,1.4],gap="medium")
    with left:
        fig=go.Figure(go.Heatmap(z=cm,x=["Predicted\nlegitimate","Predicted\nfraud"],y=["Actual legitimate","Actual fraud"],colorscale=[[0,"#f2f1ff"],[.5,"#b6affb"],[1,"#6254dc"]],text=cm,texttemplate="%{text}",textfont={"size":20},showscale=False,hovertemplate="%{y}<br>%{x}: %{z}<extra></extra"))
        fig.update_layout(title="Outcome breakdown",height=365,margin=dict(l=10,r=10,t=52,b=22),font=dict(color="#46506b",size=10),paper_bgcolor="white",plot_bgcolor="white")
        st.plotly_chart(fig,use_container_width=True)
    with right:
        fig=make_subplots(rows=1,cols=2,subplot_titles=("Precision–recall curve","ROC curve"),horizontal_spacing=.16)
        fig.add_trace(go.Scatter(x=pr['recall'],y=pr['precision'],mode="lines",fill="tozeroy",fillcolor="rgba(116,101,242,.10)",line=dict(color="#7465f2",width=3),name="PR"),row=1,col=1)
        fig.add_trace(go.Scatter(x=roc['fpr'],y=roc['tpr'],mode="lines",fill="tozeroy",fillcolor="rgba(34,182,138,.09)",line=dict(color="#22b68a",width=3),name="ROC"),row=1,col=2)
        fig.add_trace(go.Scatter(x=[0,1],y=[1,0],mode="lines",line=dict(color="#d7d9e2",dash="dot"),hoverinfo="skip",showlegend=False),row=1,col=1)
        fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",line=dict(color="#d7d9e2",dash="dot"),hoverinfo="skip",showlegend=False),row=1,col=2)
        fig.update_xaxes(title_text="Recall",range=[0,1],row=1,col=1);fig.update_yaxes(title_text="Precision",range=[0,1],row=1,col=1)
        fig.update_xaxes(title_text="False-positive rate",range=[0,1],row=1,col=2);fig.update_yaxes(title_text="True-positive rate",range=[0,1],row=1,col=2)
        fig.update_layout(height=365,margin=dict(l=10,r=10,t=55,b=35),showlegend=False,paper_bgcolor="white",plot_bgcolor="white",font=dict(color="#68718a",size=9))
        st.plotly_chart(fig,use_container_width=True)
    false_col,miss_col,cost_col=st.columns(3)
    false_col.metric("False alerts",f"{metrics['false_alerts']:,}",help="Legitimate transactions flagged as fraud")
    miss_col.metric("Missed fraud",f"{metrics['missed_frauds']:,}",help="Fraud transactions classified as legitimate")
    cost_col.metric("Illustrative cost",f"{metrics['estimated_cost']:,.0f} units",help="Relative costs selected in the sidebar, not real currency")
    if metrics['missed_frauds'] == 0:
        st.success("This threshold caught every fraud case in this test sample. The sample is historical; this is not a guarantee of future performance.")
    else:
        st.warning(f"At this operating point, {metrics['missed_frauds']} fraud case(s) were missed in the test partition. Review the threshold trade-off before interpreting the result.")

with tab_models:
    st.markdown("<div class='section-head'><div><h3>Compare the model bench</h3><p>Validation PR-AUC chooses the ranking; final test metrics are kept separate.</p></div></div>",unsafe_allow_html=True)
    leaderboard=run.ranking.copy()
    st.dataframe(leaderboard.style.format({c:"{:.4f}" for c in leaderboard.select_dtypes(include="number").columns}).highlight_max(subset=["Validation PR-AUC"],color="#e9e6ff"),use_container_width=True,hide_index=True)
    st.markdown("<div style='height:5px'></div>",unsafe_allow_html=True)
    c1,c2=st.columns([1.15,1])
    with c1:
        ranked=run.ranking.sort_values("Validation PR-AUC")
        fig=go.Figure(go.Bar(x=ranked["Validation PR-AUC"],y=ranked["Model"],orientation="h",text=ranked["Validation PR-AUC"].map(lambda z:f"{z:.4f}"),textposition="outside",marker=dict(color=["#b4adfb","#9287f5","#786aee","#5f52dc"],line=dict(width=0))))
        fig.update_layout(title="Validation average precision (PR-AUC)",height=350,xaxis_title="Average precision · higher is better",xaxis=dict(range=[0,min(1,float(ranked['Validation PR-AUC'].max())*1.25)]),margin=dict(l=10,r=40,t=52,b=30),paper_bgcolor="white",plot_bgcolor="white",font=dict(color="#68718a",size=10))
        st.plotly_chart(fig,use_container_width=True)
    with c2:
        st.markdown("<div class='info-card'><h4>Why four model families?</h4><p><b>Logistic Regression</b> is a linear baseline. <b>Random Forest</b> and <b>Extra Trees</b> use tree ensembles. <b>HistGradientBoosting</b> adds a boosting-based comparison. Model ranking comes from validation PR-AUC, not accuracy.</p></div>",unsafe_allow_html=True)
        st.markdown("<div style='height:10px'></div><div class='signal-card'><b>Reading the leaderboard</b><br>Compare validation PR-AUC for model selection. The separate test results show how the selected model behaved on data excluded from training and threshold selection.</div>",unsafe_allow_html=True)
    estimator=run.models[model_name].named_steps["model"]
    if hasattr(estimator,"feature_importances_"): importance=pd.Series(estimator.feature_importances_,index=X.columns)
    elif hasattr(estimator,"coef_"): importance=pd.Series(abs(estimator.coef_[0]),index=X.columns)
    else: importance=None
    if importance is not None:
        top=importance.nlargest(12).sort_values()
        fig=go.Figure(go.Bar(x=top.values,y=top.index,orientation="h",marker_color="#22b68a"))
        fig.update_layout(title=f"Global feature signals · {model_name}",height=390,xaxis_title="Model-specific importance",margin=dict(l=10,r=15,t=55,b=30),paper_bgcolor="white",plot_bgcolor="white")
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Global model signals are not causal explanations. V1–V28 are anonymized PCA components in this dataset.")
    else: st.info(f"{model_name} does not expose a built-in global feature importance score in this implementation.")

with tab_score:
    st.markdown("<div class='section-head'><div><h3>Score new transactions</h3><p>Upload a CSV with the same feature schema as the training data.</p></div></div>",unsafe_allow_html=True)
    st.markdown("<div class='signal-card'><b>Expected columns:</b> Time, Amount and V1–V28. The Class label is optional and is ignored. The uploader checks column names and numeric values before scoring.</div>",unsafe_allow_html=True)
    upload=st.file_uploader("Choose transaction CSV",type=["csv"],key="score_csv")
    if upload:
        try:
            incoming=validate_upload(pd.read_csv(upload),list(X.columns))
            scores=run.models[model_name].predict_proba(incoming)[:,1]
            output=incoming.copy();output.insert(0,"fraud_probability",scores);output.insert(1,"decision",pd.Series((scores>=threshold).astype(int)).map({0:"Review not triggered",1:"Fraud alert"}).to_numpy())
            st.success(f"Scored {len(output):,} transactions with {model_name}.")
            sc1,sc2,sc3=st.columns(3);sc1.metric("Rows scored",f"{len(output):,}");sc2.metric("Alerts",f"{int((scores>=threshold).sum()):,}");sc3.metric("Threshold",f"{threshold:.4f}")
            st.dataframe(output.head(25).style.format({"fraud_probability":"{:.2%}"}),use_container_width=True,hide_index=True)
            st.download_button("Download scored CSV",output.to_csv(index=False).encode(),"fraudshield_scores.csv","text/csv",type="primary")
        except Exception as exc: st.error(f"CSV validation failed: {exc}")
    st.divider()
    with st.expander("Try a held-out example"):
        st.caption("This example comes from the final test partition. Its label stays hidden until you choose to reveal it.")
        row=st.number_input("Test example index",min_value=0,max_value=len(run.X_test)-1,value=0,step=1)
        idx=int(row);prob=float(tp[idx]);decision=prob>=threshold
        a,b=st.columns(2);a.metric("Predicted outcome","Fraud alert" if decision else "Likely legitimate");b.metric("Fraud probability",f"{prob:.2%}")
        if st.checkbox("Reveal actual label",key="reveal_label"): st.write("Actual outcome: **Fraud**" if int(run.y_test.iloc[idx]) else "Actual outcome: **Legitimate**")
    st.warning("Demo only: do not upload personal, real payment-card, or confidential transaction data to a public deployment.")

with tab_method:
    st.markdown("<div class='section-head'><div><h3>How the evaluation is kept honest</h3><p>Each data partition has a separate job in the workflow.</p></div></div>",unsafe_allow_html=True)
    s1,s2,s3=st.columns(3)
    s1.markdown("<div class='info-card'><h4>01 · Train · 60%</h4><p>Model parameters are fit using only the training partition. The rare fraud share is preserved through stratified sampling.</p></div>",unsafe_allow_html=True)
    s2.markdown("<div class='info-card'><h4>02 · Validate · 20%</h4><p>Validation PR-AUC ranks models. Threshold policies are selected using validation labels and probabilities.</p></div>",unsafe_allow_html=True)
    s3.markdown("<div class='info-card'><h4>03 · Test · 20%</h4><p>The final test partition estimates out-of-sample performance after model and threshold choices are made.</p></div>",unsafe_allow_html=True)
    st.markdown("<div style='height:14px'></div>",unsafe_allow_html=True)
    class_share=pd.DataFrame({"Class":["Legitimate","Fraud"],"Transactions":[total-fraud,fraud]})
    fig=go.Figure(go.Bar(x=class_share["Class"],y=class_share["Transactions"],text=class_share["Transactions"].map(lambda n:f"{n:,}"),textposition="outside",marker_color=["#9d97f2","#eb7487"]))
    fig.update_layout(title="Class imbalance in the public benchmark",height=340,yaxis_title="Transaction rows",margin=dict(l=15,r=20,t=55,b=30),paper_bgcolor="white",plot_bgcolor="white")
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("<div class='info-card'><h4>Dataset & responsible use</h4><p>Public anonymized historical European card transactions: 284,807 rows, 492 fraud labels, Time, Amount and PCA-transformed V1–V28 features. The CSV hash is verified before loading. This educational benchmark is not evidence of production readiness, fairness or future performance. Cost units are illustrative; input feature signals are not causal explanations.</p></div>",unsafe_allow_html=True)

st.markdown("<div class='footer'><span>FraudShield · Educational model evaluation</span><span>Historical public data · Not a live payment decision system</span></div>",unsafe_allow_html=True)
