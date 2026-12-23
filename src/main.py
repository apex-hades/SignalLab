from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,mean_absolute_error,mean_squared_error,r2_score,ConfusionMatrixDisplay
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"reports"; OUT.mkdir(exist_ok=True)
df=pd.read_csv(ROOT/"data"/"synthetic_order_book_data.csv")
features=["spread","bid_depth","ask_depth","order_imbalance","trade_intensity","realized_volatility","momentum_5","queue_imbalance","microprice_deviation","time_of_session"]
cut=int(.8*len(df)); tr,te=df.iloc[:cut],df.iloc[cut:]; Xtr,Xte=tr[features],te[features]
yc_tr,yc_te=tr.next_move_up,te.next_move_up; yr_tr,yr_te=tr.next_5step_return,te.next_5step_return
models={
"Logistic Regression":Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler()),("model",LogisticRegression(max_iter=1000,class_weight="balanced"))]),
"KNN (k=9)":Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler()),("model",KNeighborsClassifier(n_neighbors=9))]),
"Decision Tree":Pipeline([("imp",SimpleImputer(strategy="median")),("model",DecisionTreeClassifier(max_depth=5,min_samples_leaf=30,random_state=42))]),
"Random Forest":Pipeline([("imp",SimpleImputer(strategy="median")),("model",RandomForestClassifier(n_estimators=160,max_depth=7,min_samples_leaf=20,class_weight="balanced_subsample",random_state=42,n_jobs=-1))])}
rows=[]
for name,m in models.items():
 m.fit(Xtr,yc_tr); pred=m.predict(Xte)
 rows.append(dict(Model=name,Accuracy=accuracy_score(yc_te,pred),Precision=precision_score(yc_te,pred,zero_division=0),Recall=recall_score(yc_te,pred,zero_division=0),F1=f1_score(yc_te,pred,zero_division=0),ROC_AUC=roc_auc_score(yc_te,m.predict_proba(Xte)[:,1])))
cls=pd.DataFrame(rows).sort_values("F1",ascending=False); cls.to_csv(OUT/"classification_results.csv",index=False)
regs={"Linear Regression":Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler()),("model",LinearRegression())]),
"Random Forest Regressor":Pipeline([("imp",SimpleImputer(strategy="median")),("model",RandomForestRegressor(n_estimators=160,max_depth=7,min_samples_leaf=20,random_state=42,n_jobs=-1))])}
rr=[]
for name,m in regs.items():
 m.fit(Xtr,yr_tr); pred=m.predict(Xte)
 rr.append(dict(Model=name,MAE=mean_absolute_error(yr_te,pred),RMSE=mean_squared_error(yr_te,pred)**.5,R2=r2_score(yr_te,pred)))
reg=pd.DataFrame(rr).sort_values("RMSE"); reg.to_csv(OUT/"regression_results.csv",index=False)
rf=models["Random Forest"].named_steps["model"]
pd.Series(rf.feature_importances_,index=features).sort_values().plot.barh(figsize=(8,5),title="Random Forest Feature Importance")
plt.tight_layout(); plt.savefig(OUT/"feature_importance.png",dpi=150); plt.close()
ConfusionMatrixDisplay.from_estimator(models["Random Forest"],Xte,yc_te); plt.tight_layout(); plt.savefig(OUT/"confusion_matrix.png",dpi=150); plt.close()
print("Rows",len(df),"train",len(tr),"test",len(te)); print(cls.to_string(index=False)); print(reg.to_string(index=False))
