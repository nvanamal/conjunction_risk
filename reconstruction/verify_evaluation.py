"""Verify archived official-test evaluation; do not train models."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, average_precision_score

RESULTS = Path(__file__).resolve().parent.parent / "results"
model_csv=pd.read_csv(RESULTS / 'phase2_model_comparison.csv')
budget_csv=pd.read_csv(RESULTS / 'phase2_ranking_budget_analysis.csv')
boot_csv=pd.read_csv(RESULTS / 'phase2_bootstrap_distribution.csv')
assert len(boot_csv)==2000 and boot_csv.iteration.tolist()==list(range(1,2001)) and np.isfinite(boot_csv.mae_improvement).all()
assert len(model_csv)==4 and not model_csv.duplicated(['Model','Split']).any()
assert len(budget_csv)==8 and not budget_csv.duplicated(['model','budget_fraction']).any()
assert set(budget_csv.budget_fraction)=={.05,.10,.20,.30}
for row in budget_csv.itertuples():
 assert row.selected_events==math.ceil(row.budget_fraction*2167)
 assert row.higher_risk_events==197
 assert np.isclose(row.precision,row.selected_higher_risk_events/row.selected_events)
 assert np.isclose(row.recall,row.selected_higher_risk_events/row.higher_risk_events)
 assert row.false_negatives==row.higher_risk_events-row.selected_higher_risk_events
s_test=model_csv.query("Model == 'Snapshot Extra Trees' and Split == 'official_test'").iloc[0]
h_test=model_csv.query("Model == 'History Extra Trees' and Split == 'official_test'").iloc[0]
diff=s_test.MAE-h_test.MAE
pct=100*diff/s_test.MAE
lo,hi=np.quantile(boot_csv.mae_improvement,[.025,.975])
assert np.isfinite([diff,pct,lo,hi]).all()

# Verify the event-level file against all three Phase 2 aggregates.
paired=pd.read_csv(RESULTS / 'phase2_paired_predictions.csv')
required=['event_id','actual_final_risk','snapshot_prediction','history_prediction','snapshot_absolute_error','history_absolute_error','paired_error_difference','higher_risk_label']
assert list(paired.columns)==required and len(paired)==2167 and paired.event_id.is_unique
assert not paired.isna().any().any() and np.isfinite(paired[required[1:]].to_numpy()).all()
y=paired.actual_final_risk.to_numpy()
snap=paired.snapshot_prediction.to_numpy(); hist=paired.history_prediction.to_numpy()
lab=paired.higher_risk_label.to_numpy()
assert set(lab)=={0,1} and lab.sum()==197 and (y>=-30).all()
es=np.abs(y-snap); eh=np.abs(y-hist); pdiff=es-eh
for recomputed,supplied in [(es,paired.snapshot_absolute_error),(eh,paired.history_absolute_error),(pdiff,paired.paired_error_difference)]:
 assert np.allclose(recomputed,supplied,rtol=0,atol=1e-12)
AP={}
for model,pred,r in [('Snapshot Extra Trees',snap,s_test),('History Extra Trees',hist,h_test)]:
 assert np.allclose([np.abs(y-pred).mean(),np.sqrt(np.mean((y-pred)**2)),r2_score(y,pred)],[r.MAE,r.RMSE,r.R2],rtol=0,atol=1e-12)
 AP[model]=float(average_precision_score(lab,pred))
 for row in budget_csv.query('model == @model').itertuples():
  k=math.ceil(row.budget_fraction*len(y))
  idx=np.argsort(pred,kind='stable')[-k:]
  tp=int(lab[idx].sum())
  assert row.selected_events==k and row.selected_higher_risk_events==tp and row.false_negatives==int(lab.sum())-tp
  assert np.allclose([row.precision,row.recall],[tp/k,tp/lab.sum()],rtol=0,atol=1e-12)
rng=np.random.default_rng(42)
regenerated=np.array([pdiff[rng.integers(0,len(pdiff),len(pdiff))].mean() for _ in range(2000)])
assert np.allclose(regenerated,boot_csv.mae_improvement.to_numpy(),rtol=0,atol=1e-12)
assert np.allclose(np.quantile(regenerated,[.025,.975]),[lo,hi],rtol=0,atol=1e-12)
threshold_low=float(y[lab==0].max()); threshold_high=float(y[lab==1].min())
assert threshold_low < -7.432315 <= threshold_high
assert np.array_equal(y >= -7.432315, lab)
groups=[('Floor',y==-30),('Non-floor',y>-30),('Higher-risk',lab==1)]
sg=[]
for group,mask in groups:
 for model,pred in [('Snapshot',snap),('History',hist)]:
  e=pred[mask]-y[mask]
  sg.append(dict(subgroup=group,model=model,events=int(mask.sum()),MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),mean_signed_error=float(e.mean()),underpredicted_events=int((e<0).sum()),underpredicted_fraction=float((e<0).mean())))
subgroup=pd.DataFrame(sg)
assert subgroup.query("subgroup == 'Higher-risk'").underpredicted_events.tolist()==[197,197]
archived = pd.read_csv(RESULTS / "phase2_subgroup_error_analysis.csv")
assert archived[["subgroup", "model", "events"]].equals(subgroup[["subgroup", "model", "events"]])
assert np.allclose(archived.iloc[:,3:].to_numpy(), subgroup.iloc[:,3:].to_numpy(), rtol=0, atol=1e-12)
print("Evaluation verified: 2167 events, 197 higher-risk, 2000 bootstrap replicates, 8 review-budget rows, 6 subgroup rows.")
print("MAE improvement:", diff, "95% CI:", (lo, hi), "average precision:", AP)
print("The author-reported rounded threshold reproduces every test label. No model fitting or raw training data is verified.")
