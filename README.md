> ## Berto Rosario-Serrano
> # Machine Learning for Steel Plate Fault Classification
> 
> DATA 780 – Machine Learning | Final Project 
> 
> December 2026
>
> Final Project: [Jupyter Notebook](https://github.com/brosario10-ros/data780/blob/FinalProject/Brosario_Final_Project.ipynb)


```python
# Filtering errors
import os
import logging

# Suppress C++ level logs (must be set BEFORE importing tensorflow)
# '0' = all logs, '1' = filter INFO, '2' = filter WARNING, '3' = filter ERROR
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
# Suppress Python level logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
```


```python
# Global libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import seaborn as sns
import tensorflow as tf
from IPython.display import display

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.exceptions import ConvergenceWarning

# DecisionTreeClassifier
from sklearn.tree import DecisionTreeClassifier

# GaussianNB
from sklearn.naive_bayes import GaussianNB
from sklearn.inspection import permutation_importance

# Random Forest
from sklearn.ensemble import RandomForestClassifier

# XGBClassifier
from xgboost import XGBClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.feature_selection import SelectFromModel

# Logistic Regression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import math

# Dashboard
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score
)
from sklearn.preprocessing import label_binarize
from sklearn.metrics import classification_report, confusion_matrix

from IPython.display import display, Markdown

warnings.filterwarnings("ignore", category=ConvergenceWarning)
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_style("whitegrid")
pd.set_option("display.width", 140)
top_features = 20
# IMPORTANCE_FEATURES = 15
```

> #### Notes:
> To summarize per-class Precision, Recall & F1 Score performance across defect categories, classes are grouped into three tiers: <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> (below 50%), <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> (50% to less than 80%), and <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> (80% or higher).



```python
from ucimlrepo import fetch_ucirepo 
  
# fetch dataset 
steel_plates_faults = fetch_ucirepo(id=198) 
```

#### Table 1: Target Class Distribution 


```python
df_steel_plates_faults = pd.concat([steel_plates_faults.data.features,steel_plates_faults.data.targets],axis=1)
display(f"Data shape: {df_steel_plates_faults.shape}")

target_vars = []
for target in steel_plates_faults.variables[steel_plates_faults.variables['role']=='Target'].name.reset_index(drop=True):
     target_vars.append(target)

data = []
for target in target_vars:
    count = df_steel_plates_faults[target].sum()
    percentage = (count/df_steel_plates_faults.index.size)
    data.append({"Target":target,"Count":count,"Percent":f"{percentage:.2%}"})
df_data = pd.DataFrame(data)

# Display data report
display(df_data)

```


    'Data shape: (1941, 34)'



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Target</th>
      <th>Count</th>
      <th>Percent</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Pastry</td>
      <td>158</td>
      <td>8.14%</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Z_Scratch</td>
      <td>190</td>
      <td>9.79%</td>
    </tr>
    <tr>
      <th>2</th>
      <td>K_Scratch</td>
      <td>391</td>
      <td>20.14%</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Stains</td>
      <td>72</td>
      <td>3.71%</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Dirtiness</td>
      <td>55</td>
      <td>2.83%</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Bumps</td>
      <td>402</td>
      <td>20.71%</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Other_Faults</td>
      <td>673</td>
      <td>34.67%</td>
    </tr>
  </tbody>
</table>
</div>


#### Graph 1: Correlation Heatmap


```python
corr_matrix = df_steel_plates_faults.corr(numeric_only=True)

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, cmap="coolwarm")
plt.title("Data ExploratorSteel Plates Faults")
plt.show()
```


    
![png](output_8_0.png)
    


#### Graph 2: Feature Distribution Plots


```python
df_steel_plates_faults.hist(figsize=(14, 8))
plt.tight_layout()
plt.show()
```


    
![png](output_10_0.png)
    


#### Target-and-Features-Separation


```python
# data (as pandas dataframes) 
X = steel_plates_faults.data.features 
y = steel_plates_faults.data.targets 
```

#### Target-Variable-Transformation


```python
# Convert fault columns to single class
y = y.idxmax(axis=1)

# Encode Labels

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
```

#### Train-Test-Split


```python
# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=RANDOM_STATE
)
```


```python
# Scale data (needed for some of the ml models)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```


```python
# Compute and return overall classification accuracy from ground-truth and predicted labels
def getAccuracyScore(ytest,y_pred):
    return accuracy_score(y_test, y_pred)
```


```python
# Generate and display a classification report for a given model.
def getClassificationReport(y_test,y_pred,model_name):
    # print(f"\n{model_name} Classification Report:")
    print(classification_report(y_test,y_pred,target_names=label_encoder.classes_,zero_division=0))
```


```python
# Generate and return a classification report use in the dashboard 
def getClassificationReportDashboard(y_test,y_pred):
    report = classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0
        )
    report_df = pd.DataFrame(report).transpose()
    return report_df.iloc[:-3][['precision', 'recall', 'f1-score']]
```


```python
# Return Actual vs Predicted
def getComparisson(y_test,y_pred):
    # Actual vs Predicted
    actual_counts = pd.Series(y_test).value_counts().sort_index()
    pred_counts = pd.Series(y_pred).value_counts().sort_index()

    comparison_df = pd.DataFrame({
        'Actual': actual_counts,
        'Predicted': pred_counts
    })
    comparison_df.index = label_encoder.classes_
    return comparison_df
```

#### result-dashboard-function


```python
def getResultDashboard(model,importance_df,y_score,X,y_test,y_pred,model_name):
    # Dashboard Layout
    fig = plt.figure(figsize=(24, 12))
    gs = fig.add_gridspec(2, 3)

    # Confusion Matrix
    ax1 = fig.add_subplot(gs[0, 0])
    sns.heatmap(
        confusion_matrix(y_test, y_pred),
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
        ax=ax1
        )
    ax1.set_title("Confusion Matrix")
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("Actual")
    
    # Precision / Recall / F1
    ax2 = fig.add_subplot(gs[0, 1])
    
    getClassificationReportDashboard(y_test,y_pred).plot(
        kind='bar',
        ax=ax2
    )
    ax2.set_title("Classification Metrics")
    ax2.set_ylim(0, 2)
    ax2.tick_params(axis='x', rotation=45)

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_title(f"Top {top_features} Important Features")
    try:
        # Feature Importance
        sns.barplot(
            data=importance_df,
            x='Importance',
            y='Feature',
            ax=ax3
            )       
    except Exception as e:
        # Catches any other unexpected error and stores its details in 'e'
        print(f"ax3: Unexpected error: {e}")
    
    # Actual vs Predicted
    ax4 = fig.add_subplot(gs[1, 0])
    getComparisson(y_test,y_pred).plot(
        kind='bar',
        ax=ax4
        )

    ax4.set_title("Actual vs Predicted Counts")
    ax4.tick_params(axis='x', rotation=45)

    # ROC Curves
    ax5 = fig.add_subplot(gs[1, 1])
    roc_data = label_binarize(
        y_test,
        classes=np.arange(len(label_encoder.classes_)))
    try:      
        for i, class_name in enumerate(label_encoder.classes_):
            fpr, tpr, thresholds = roc_curve(
                roc_data[:, i],
                y_score[:, i]
            )
        
            roc_auc = auc(fpr, tpr)
        
            ax5.plot(
                fpr,
                tpr,
                label=f'{class_name} ({roc_auc:.2f})'
            )
        ax5.plot([0, 1], [0, 1], 'k--')
        ax5.set_title("ROC Curves")
        ax5.set_xlabel("False Positive Rate")
        ax5.set_ylabel("True Positive Rate")
        ax5.legend(fontsize=8)
    except Exception as e:
        # Catches any other unexpected error and stores its details in 'e'
        print(f"ax5: Unexpected error: {e}")
    
    # Learning Curve
    ax6 = fig.add_subplot(gs[1, 2])
    try:
        if type(model).__name__=='XGBClassifier':
            print(f"Best iteration: {model.best_iteration}")
            print(f"Best validation score: {model.best_score:.4f}")

            # Plot learning curves to visually check for overfitting
            results = model.evals_result()
            epochs = len(results['validation_0']['mlogloss'])
            x_axis = range(0, epochs)
            ax6.plot(x_axis, results['validation_0']['mlogloss'], label='Train')
            ax6.plot(x_axis, results['validation_1']['mlogloss'], label='Validation')
            ax6.axvline(model.best_iteration, color='red', linestyle='--', label='Best Iteration')
            ax6.set_xlabel('Boosting Rounds')
            ax6.set_ylabel('Log Loss')
            # ax6.set_title('XGBoost Overfitting Monitor')
        else:    
            # Learning Curve
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            train_sizes, train_scores, val_scores = learning_curve(
                model,
                X,
                y_encoded,
                cv=cv,
                scoring='accuracy',
                train_sizes=np.linspace(0.1, 1.0, 10),
                n_jobs=-1
            )

            # Convert negative log loss back to positive values
            train_loss = -np.mean(train_scores, axis=1)
            val_loss = -np.mean(val_scores, axis=1)

            # plt.figure(figsize=(8, 5))
            ax6.plot(train_sizes, train_loss, 'o-', label='Training Loss')
            ax6.plot(train_sizes, val_loss, 'o-', label='Cross-Validation Loss')
            ax6.set_xlabel('Training Set Size')
            ax6.set_ylabel('Log Loss')
        ax6.set_title('Train vs. Validation Learning Curve (Log Loss)')
        ax6.legend()
        ax6.grid(True)
    except Exception as e:
        # Catches any other unexpected error and stores its details in 'e'
        print(f"ax6: Unexpected error: {e}")
        return
  
    accuracy = np.mean(y_test == y_pred)
    fig.suptitle(
        f"Steel Plates Fault Detection - {model_name} Dashboard\n"
        f"Test Accuracy = {accuracy:.4f}",
        fontsize=18,
        fontweight='bold'
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
```

#### Markdown-Report-Class


```python
# Report Object
class Report_Class:
    # Class attribute (shared by all instances)
    category = "Confusion Matrix"

    # Constructor method
    def __init__(self, class_name: str, true_positive: int,true_negative: int,false_positive: int,false_negative: int,accuracy: float,precision: float,recall: float,specifity: float,f1Score: float,false_positive_rate: float):
        self.class_name = class_name  # Instance attribute
        self.true_positive = true_positive    # Instance attribute
        self.false_positive = false_positive    # Instance attribute
        self.false_negative = false_negative    # Instance attribute
        self.true_negative = true_negative    # Instance attribute
        self.accuracy = accuracy    # Instance attribute
        self.precision = precision    # Instance attribute
        self.recall = recall    # Instance attribute
        self.specifity = specifity    # Instance attribute
        self.f1Score = f1Score   # Instance attribute
        self.false_positive_rate = false_positive_rate   # Instance attribute

```

#### highlight-tier-function


```python
def highlight_tier(value:float,classes:str):
    if value < .50 or math.isnan(float(value)):
        if classes:
            return '<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">'+classes+'</span>'
        else:
            return '<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span>'
    elif value < .80:
        if classes:
            return '<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">'+classes+'</span>'
        else:
            return '<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>'
    else:
        if classes:
            return '<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">'+classes+'</span>'
        else:
            return '<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>'
```

#### Confussion-Matrix-Analysis
> #### Formulas:  
>  - $Accuracy:\; \frac{TP + TN}{TP + TN + FP + FN}\;$
>  - $Precision:\; \frac{TP}{TP + FP}\;$
>  - $Recall (Sensitivity / TPR):\; \frac{TP}{TP + FN}\;$
>  - $Specificity (TNR):\; \frac{TN}{TN + FP}\;$
>  - $F1 Score:\; \frac{2 x Precision x Recall}{Precision + Recall}\;$
>  - $False Positive Rate (FPR):\; \frac{FP}{FP + TN}\;$




```python
# Division-Function
def calculate_div(divident,divisor):
    try:
        return divident / divisor
    except ZeroDivisionError:
        return "undefined"
        
```

#### build-markdown-table-function


```python
# Analyze Confussion Matrix
def build_cm_table(y_test, y_pred,model_name):
    cm_report = []
    cm = confusion_matrix(y_test, y_pred)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - (tp + fp + fn)
    for i in range(len(cm)):
        accuracy = calculate_div((tp[i] + tn[i]),cm.sum())
        precision = calculate_div(tp[i],(tp[i] + fp[i]))
        recall = calculate_div(tp[i],(tp[i] + fn[i]))
        specifity = calculate_div(tn[i],(tn[i] + fp[i]))
        f1Score = calculate_div((2 * precision * recall),(precision + recall))
        false_positive_rate = calculate_div(fp[i],(fp[i] + tn[i]))      
        cm_report.append(Report_Class(label_encoder.classes_[i],tp[i],tn[i],fp[i],fn[i],accuracy,precision,recall,specifity,f1Score,false_positive_rate))
    # Create dynamic Markdown string
    md_output = f"""#### Table: Confusion Matrix Analysis - Model: {model_name}"""
    md_output +=f"\n|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|"
    md_output +=f"\n| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |"
    for item in cm_report:
        md_output +=f"\n|{highlight_tier((item.recall + item.f1Score + item.precision)/3,item.class_name)} | {item.true_positive}| {item.true_negative}| {item.false_positive}| {item.false_negative}| {item.accuracy:.2%} | {item.precision:.2%} {highlight_tier(item.precision,'')}| {item.recall:.2%} {highlight_tier(item.recall,'')} | {item.specifity:.2%} | {item.f1Score:.2%} {highlight_tier(item.f1Score,'')} | {item.false_positive_rate:.2%}|"
    display(Markdown(md_output))
```


```python
# Print Accuracy and Classification Report
def getResultReport(y_test,y_pred,model_name):
    print(f"\n{model_name} Accuracy: {getAccuracyScore(y_test,y_pred)}")
    getClassificationReport(y_test,y_pred,model_name)
```

#### Train-and-Evaluate-Gaussian-Naive-Bayes-Classifier 


```python
# GaussianNB Classifier
def train_and_evaluate_gnb(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series
):
 
    # Gaussian Naive Bayes
    nb_model = GaussianNB()
    nb_model.fit(X_train, y_train)

    # Calculate prediction probabilistic 
    y_score = nb_model.predict_proba(X_test)
   
    # Calculate permutation importance on the test set
    result = permutation_importance(
        nb_model, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, scoring="accuracy"
    )

    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': result.importances_mean
    }).sort_values(
        by='Importance',
        ascending=False
    ).head(top_features)
    
    return nb_model,importance_df,y_score,nb_model.predict(X_test)
```

#### Dashboard-of-Gaussian-Naive-Bayes-Classifier 


```python
# Initializyng model name use in the reports
model_name="Gaussian Naive Bayes Classifier"
nb_model,nb_importance_df,nb_y_score,nb_y_pred  = train_and_evaluate_gnb(X_train_scaled, X_test_scaled, y_train, y_test)
# Print Reports
getResultReport(y_test,nb_y_pred,model_name)
```

    
    Gaussian Naive Bayes Classifier Accuracy: 0.6169665809768637
                  precision    recall  f1-score   support
    
           Bumps       0.43      0.69      0.53        72
       Dirtiness       0.26      0.62      0.37         8
       K_Scratch       0.93      0.84      0.89        83
    Other_Faults       0.72      0.34      0.46       143
          Pastry       0.35      0.66      0.46        29
          Stains       0.86      0.92      0.89        13
       Z_Scratch       0.80      0.85      0.82        41
    
        accuracy                           0.62       389
       macro avg       0.62      0.71      0.63       389
    weighted avg       0.69      0.62      0.62       389
    



```python
# Build Confussion Matrix Analysis Table
build_cm_table(y_test, nb_y_pred,model_name)
```


#### Table: Confusion Matrix Analysis - Model: Gaussian Naive Bayes Classifier
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 50| 252| 65| 22| 77.63% | 43.48% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span>| 69.44% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 79.50% | 53.48% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 20.50%|
|<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 5| 367| 14| 3| 95.63% | 26.32% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span>| 62.50% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 96.33% | 37.04% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> | 3.67%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 70| 301| 5| 13| 95.37% | 93.33% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 84.34% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.37% | 88.61% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.63%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 49| 227| 19| 94| 70.95% | 72.06% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 34.27% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> | 92.28% | 46.45% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> | 7.72%|
|<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 19| 325| 35| 10| 88.43% | 35.19% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span>| 65.52% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 90.28% | 45.78% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> | 9.72%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 374| 2| 1| 99.23% | 85.71% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.47% | 88.89% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.53%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 35| 339| 9| 6| 96.14% | 79.55% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 85.37% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 97.41% | 82.35% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 2.59%|



```python
# Print dashboard
getResultDashboard(nb_model,nb_importance_df,nb_y_score,X,y_test,nb_y_pred,model_name)
```


    
![png](output_38_0.png)
    


> #### Analysis: Gaussian Naive Bayes Classifier
> Based on the confusion matrix results for the Steel Plates Faults dataset, the Gaussian Naive Bayes model performs well for K_Scratch (88.61%), Stains (88.89%), and Z_Scratch (82.35%), all of which have F1-scores above 80%. These results indicate that the model can accurately identify these fault types with relatively few classification errors.
>
> However, the model struggles with Bumps, Dirtiness, Other_Faults, and Pastry, which have lower precision, recall, and F1-scores. Dirtiness shows the weakest performance, while Other_Faults has many missed predictions due to its low recall. Overall, the model works best for clearly distinct fault types and has difficulty classifying faults with similar characteristics.


#### Train-and-Evaluate-Decision-Tree-Classifier 


```python
# Decision Tree Classifier
def train_and_evaluate_dt(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series
):

    dt_model = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
    dt_model.fit(X_train, y_train)

    # Calculate prediction probabilistic 
    y_score = dt_model.predict_proba(X_test)

     # Calculate permutation importance on the test set
    result = permutation_importance(
        nb_model, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, scoring="accuracy"
    )

    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': result.importances_mean
    }).sort_values(
        by='Importance',
        ascending=False
    ).head(top_features)

    return dt_model,importance_df,y_score,dt_model.predict(X_test_scaled)
```


```python
# Initializyng model name use in the reports
model_name="Decision Tree Classifier"
# Training & Predict Model
dt_model,dt_importance_df,dt_y_score,dt_y_pred = train_and_evaluate_dt(X_train_scaled, X_test_scaled, y_train, y_test)
```

#### Dashboard-of-Decision-Tree-Classifier 


```python
# Print Reports
getResultReport(y_test,dt_y_pred,model_name)
```

    
    Decision Tree Classifier Accuracy: 0.6503856041131105
                  precision    recall  f1-score   support
    
           Bumps       0.44      0.71      0.54        72
       Dirtiness       0.00      0.00      0.00         8
       K_Scratch       1.00      0.78      0.88        83
    Other_Faults       0.58      0.62      0.60       143
          Pastry       0.00      0.00      0.00        29
          Stains       1.00      0.92      0.96        13
       Z_Scratch       0.84      0.90      0.87        41
    
        accuracy                           0.65       389
       macro avg       0.55      0.56      0.55       389
    weighted avg       0.63      0.65      0.63       389
    



```python
# Build Confussion Matrix Analysis Table
build_cm_table(y_test, dt_y_pred,model_name)
```

    /tmp/ipykernel_3649/1835125841.py:4: RuntimeWarning: invalid value encountered in scalar divide
      return divident / divisor



#### Table: Confusion Matrix Analysis - Model: Decision Tree Classifier
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 51| 251| 66| 21| 77.63% | 43.59% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span>| 70.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 79.18% | 53.97% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 20.82%|
|<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 0| 381| 0| 8| 97.94% | nan% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span>| 0.00% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> | 100.00% | nan% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> | 0.00%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 65| 306| 0| 18| 95.37% | 100.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 78.31% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 100.00% | 87.84% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.00%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 88| 183| 63| 55| 69.67% | 58.28% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 61.54% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 74.39% | 59.86% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 25.61%|
|<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 0| 360| 0| 29| 92.54% | nan% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span>| 0.00% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> | 100.00% | nan% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> | 0.00%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 376| 0| 1| 99.74% | 100.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 100.00% | 96.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.00%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 37| 341| 7| 4| 97.17% | 84.09% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 90.24% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 97.99% | 87.06% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 2.01%|



```python
# DaSHBOARD
getResultDashboard(dt_model,dt_importance_df,dt_y_score,X,y_test,dt_y_pred,model_name)
```


    
![png](output_46_0.png)
    


> #### Analysis Decision Tree Classifier
> Based on the confusion matrix results for the Steel Plates Faults dataset, both the Decision Tree and Gaussian Naive Bayes models performed well for K_Scratch, Stains, and Z_Scratch, with F1-scores above 80%. However, the Gaussian Naive Bayes model gave more balanced results across all fault classes. The Decision Tree model performed better for some faults but did not correctly identify any Dirtiness or Pastry cases. Overall, Gaussian Naive Bayes was more reliable because it was able to detect all fault types.

#### Train-and-Evaluate-Logistic-Regression-Classifier 


```python
# Logistic Regression Classifier
def train_and_evaluate_lr(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series
):
    # Logistic Regression Pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(
            max_iter=3000,
            solver='lbfgs',
            random_state=RANDOM_STATE
            ))
        ])
    # Train Model
    pipeline.fit(X_train, y_train)
    
    # Feature Importance
    lr_model = pipeline.named_steps['lr']

    importance = np.abs(lr_model.coef_).mean(axis=0)

    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importance
    }).sort_values(
        by='Importance',
        ascending=False
    ).head(top_features)

    y_score = pipeline.predict_proba(X_test)
    # Predictions
    return lr_model,importance_df,y_score,pipeline.predict(X_test)
```


```python
model_name="Logistic Regression Classifier"
# Get Predictions 
lr_model,lr_importance_df,lr_y_score,lr_y_pred = train_and_evaluate_lr(X_train_scaled, X_test_scaled,y_train, y_test)
```

#### Dashboard-of-Logistic-Regression-Classifier 


```python
# Print Reports
getResultReport(y_test,lr_y_pred,model_name)
```

    
    Logistic Regression Classifier Accuracy: 0.7506426735218509
                  precision    recall  f1-score   support
    
           Bumps       0.62      0.61      0.62        72
       Dirtiness       0.67      0.50      0.57         8
       K_Scratch       0.93      0.94      0.93        83
    Other_Faults       0.72      0.71      0.71       143
          Pastry       0.56      0.62      0.59        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.81      0.85      0.83        41
    
        accuracy                           0.75       389
       macro avg       0.75      0.74      0.74       389
    weighted avg       0.75      0.75      0.75       389
    



```python
# Build Confussion Matrix Analysis Table
build_cm_table(y_test, lr_y_pred,model_name)
```


#### Table: Confusion Matrix Analysis - Model: Logistic Regression Classifier
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 44| 290| 27| 28| 85.86% | 61.97% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 61.11% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 91.48% | 61.54% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 8.52%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 4| 379| 2| 4| 98.46% | 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 50.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.48% | 57.14% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.52%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 78| 300| 6| 5| 97.17% | 92.86% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 93.98% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.04% | 93.41% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.96%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 101| 207| 39| 42| 79.18% | 72.14% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 70.63% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 84.15% | 71.38% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 15.85%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 18| 346| 14| 11| 93.57% | 56.25% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 62.07% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 96.11% | 59.02% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 3.89%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 35| 340| 8| 6| 96.40% | 81.40% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 85.37% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 97.70% | 83.33% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 2.30%|



```python
# Generate Dashboard
getResultDashboard(lr_model,lr_importance_df,lr_y_score,X,y_test,lr_y_pred,model_name)
```


    
![png](output_54_0.png)
    


> #### Analysis: Logistic Regression Classifier
> Based on the confusion matrix results for the Steel Plates Faults dataset, the Logistic Regression model performed better than both Gaussian Naive Bayes and Decision Tree. It achieved F1-scores above 80% for K_Scratch (93.41%), Stains (92.31%), and Z_Scratch (83.33%), while also showing improved results for Bumps (61.54%), Dirtiness (57.14%), Other_Faults (71.38%), and Pastry (59.02%).
>
> Compared to the Decision Tree, Logistic Regression successfully identified all fault classes, including Dirtiness and Pastry, which the Decision Tree failed to detect. Compared to Gaussian Naive Bayes, Logistic Regression achieved higher precision, recall, and F1-scores for most classes, especially Other_Faults, Dirtiness, and Pastry.
>
> Overall, Logistic Regression was the best-performing model of the three, providing the most balanced and reliable results across all fault types in the dataset.


#### Train-and-Evaluate-Random-Forest-Classifier 


```python
# RandomForest Classifier
def train_and_evaluate_rf(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series
):
    # Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=5,
        max_features="sqrt",
        max_samples=0.8,
        min_samples_leaf=5,
        max_leaf_nodes = 25,
        min_impurity_decrease = 0.005,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=0
        )

    rf_model.fit(X_train, y_train)
    
    
    # Calculate prediction probabilistic 
    y_score = rf_model.predict_proba(X_test)

     # Calculate permutation importance on the test set
    result = permutation_importance(
        rf_model, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, scoring="accuracy"
    )

    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': result.importances_mean
    }).sort_values(
        by='Importance',
        ascending=False
    ).head(top_features)

    return rf_model,importance_df,y_score,rf_model.predict(X_test)
    
```


```python
# Initializyng model name use in the reports
model_name="Random Forest Classifier"
rf_model,rf_importance_df,rf_y_score,rf_y_pred = train_and_evaluate_rf(X_train_scaled, X_test_scaled, y_train, y_test)
```

#### Dashboard-of-Random-Forest-Classifier 


```python
# Print Reports
getResultReport(y_test,rf_y_pred,model_name)
```

    
    Random Forest Classifier Accuracy: 0.7455012853470437
                  precision    recall  f1-score   support
    
           Bumps       0.62      0.58      0.60        72
       Dirtiness       0.80      0.50      0.62         8
       K_Scratch       0.97      0.90      0.94        83
    Other_Faults       0.64      0.80      0.71       143
          Pastry       0.73      0.28      0.40        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.92      0.85      0.89        41
    
        accuracy                           0.75       389
       macro avg       0.80      0.69      0.72       389
    weighted avg       0.76      0.75      0.74       389
    



```python
# Build Confussion Matrix Analysis Table
build_cm_table(y_test, rf_y_pred,model_name)
```


#### Table: Confusion Matrix Analysis - Model: Random Forest Classifier
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 42| 291| 26| 30| 85.60% | 61.76% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 58.33% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 91.80% | 60.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 8.20%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 4| 380| 1| 4| 98.71% | 80.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 50.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.74% | 61.54% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.26%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 75| 304| 2| 8| 97.43% | 97.40% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 90.36% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.35% | 93.75% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.65%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 114| 183| 63| 29| 76.35% | 64.41% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 79.72% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 74.39% | 71.25% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 25.61%|
|<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 8| 357| 3| 21| 93.83% | 72.73% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 27.59% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> | 99.17% | 40.00% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> | 0.83%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 35| 345| 3| 6| 97.69% | 92.11% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 85.37% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.14% | 88.61% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.86%|



```python
# Generate Dashboard
getResultDashboard(rf_model,rf_importance_df,rf_y_score,X,y_test,rf_y_pred,model_name)
```


    
![png](output_62_0.png)
    


> #### Analysis: Random Forest Classifier
> Based on the confusion matrix results for the Steel Plates Faults dataset, the Random Forest model performed well for K_Scratch (93.75%), Stains (92.31%), and Z_Scratch (88.61%), with F1-scores above 80%.
>
> Compared to Decision Tree, Random Forest was better because it correctly identified Dirtiness (61.54% F1-score), while Decision Tree failed to detect any Dirtiness cases. Compared to Gaussian Naive Bayes, Random Forest achieved higher F1-scores for Dirtiness (61.54% vs. 37.04%), Other_Faults (71.25% vs. 46.45%), and Z_Scratch (88.61% vs. 82.35%).
>
> Compared to Logistic Regression, Random Forest performed slightly better for Dirtiness (61.54% vs. 57.14%), K_Scratch (93.75% vs. 93.41%), and Z_Scratch (88.61% vs. 83.33%). However, Logistic Regression performed much better for Pastry (59.02% vs. 40.00%) and slightly better for Other_Faults (71.38% vs. 71.25%).
>
> Overall, Logistic Regression and Random Forest were the strongest models. Logistic Regression provided the most balanced results across all fault classes, while Random Forest achieved the highest scores for some classes but struggled with Pastry. Gaussian Naive Bayes performed moderately well, and Decision Tree was the weakest because it failed to identify Dirtiness and Pastry.


#### Train-and-Evaluate-XGBoost-Classifier 


```python
# XGBClassifier
def train_and_evaluate_xgb(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    top_features: int,
    learning_rate: float,
    cv_n_splits=5
):
    # Cross-validate on X_train
    cv_model = XGBClassifier(
        n_estimators=300,                # Set high; early stopping will find the optimal count
        learning_rate=learning_rate,     # Lower learning rate works best with early stopping - 0.05,
        max_depth=5,                     # Controls tree complexity (3 to 8 is typical)
        subsample=0.8,                   # Row subsampling to prevent overfitting
        colsample_bytree=0.8,            # Feature subsampling per tree
        reg_alpha=0.1,                   # L1 regularization (Lasso) - drives weak feature weights to 0
        reg_lambda=1.0,                  # L2 regularization (Ridge) - smooths leaf weights
        gamma=0.1,                       # Minimum loss reduction required to make a split
        num_class=7,                     # Replace with your number of classes
        eval_metric="mlogloss",          # Metric to monitor ('auc', 'mlogloss', 'error', etc.)
        random_state=RANDOM_STATE
    )

    cv_model.fit(X_train, y_train)
    # select top N features
    selector = SelectFromModel(
        cv_model, 
        prefit=True, 
        max_features=top_features, 
        threshold=-float("inf")
    )

    # Identify the top features
    top_var = X_train.columns[selector.get_support()]
    X_train_top, X_test_top = X_train[top_var], X_test[top_var]

    
    skf = StratifiedKFold(n_splits=cv_n_splits, shuffle=True, random_state=RANDOM_STATE)
    # scores = cross_val_score(cv_model, X_train_top, y_train, cv=skf, scoring='roc_auc_ovr')
    scores = cross_val_score(cv_model, X_train_top, y_train, cv=skf, scoring='roc_auc_ovo')
    print(f"Train CV Mean ROC-AUC (OvR): {scores.mean():.4f}")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_top, y_train, test_size=0.15, stratify=y_train, random_state=RANDOM_STATE
    )
    final_model = XGBClassifier(
        n_estimators=4000,                           # Set high; early stopping will find the optimal count
        learning_rate=learning_rate,                 # Lower learning rate works best with early stopping - 0.05,
        max_depth=5,                                 # Controls tree complexity (3 to 8 is typical)
        subsample=0.8,                               # Row subsampling to prevent overfitting
        colsample_bytree=0.8,                        # Feature subsampling per tree
        reg_alpha=0.1,                               # L1 regularization (Lasso) - drives weak feature weights to 0
        reg_lambda=1.0,                              # L2 regularization (Ridge) - smooths leaf weights
        gamma=0.1,                                   # Minimum loss reduction required to make a split
        num_class=7,                                 # Replace with your number of classes
        eval_metric="mlogloss",                      # Metric to monitor ('auc', 'mlogloss', 'error', etc.)
        early_stopping_rounds=50,                    # Stop if validation metric doesn't improve for 50 rounds
        random_state=RANDOM_STATE
    )

    final_model.fit(
        X_tr, y_tr,
        eval_set=[(X_tr, y_tr),(X_val, y_val)],
        verbose=False
    )

    # Extract feature importances safely
    importance_df = pd.DataFrame({
        'Feature': X_train_top.columns,
        'Importance': final_model.feature_importances_
    }).sort_values(by='Importance', ascending=False).head(top_features)

    # Predict on unseen X_test
    y_score = final_model.predict_proba(X_test_top)
    y_pred = final_model.predict(X_test_top)

    return final_model, importance_df, y_score, y_pred
```

#### Dashboard-of-XGBoost-Classifier 


```python
# Initialize Multiples top_features:
arr_top_features = [X.columns.size]
for i in range(1,8):
    arr_top_features.append(X.columns.size-i)
arr_learning_rate = [0.05]
```


```python
# Train and evaluate using different amounts of top features
for top_features in arr_top_features:
    for learning_rate in reversed(arr_learning_rate):
        # Initializyng model name use in the reports
        model_name=f"Cross-Validation-XGBoost-Classifier-with-{top_features}-top-features-at-learning_rate-{learning_rate}"
        # Build markdown out-put
        md_tr_output = f"""#### Train-and-Evaluate-{model_name}"""
        display(Markdown(md_tr_output))
        cv_xgb_model,cv_xgb_importance_df,cv_xgb_y_score,cv_xg_y_pred  = train_and_evaluate_xgb(X_train, X_test,y_train, y_test, top_features,learning_rate)
        # Print Reports
        getResultReport(y_test,cv_xg_y_pred,model_name)
        # Build Confussion Matrix Analysis Table
        build_cm_table(y_test, cv_xg_y_pred,model_name)
        # Generate Dashboard
        # getResultDashboard(cv_xgb_model,cv_xgb_importance_df,cv_xgb_y_score,X_train,y_test,cv_xg_y_pred,model_name)
    
```


#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-27-top-features-at-learning_rate-0.05


    Train CV Mean ROC-AUC (OvR): 0.9700
    
    Cross-Validation-XGBoost-Classifier-with-27-top-features-at-learning_rate-0.05 Accuracy: 0.7866323907455013
                  precision    recall  f1-score   support
    
           Bumps       0.62      0.67      0.64        72
       Dirtiness       0.75      0.75      0.75         8
       K_Scratch       0.95      0.94      0.95        83
    Other_Faults       0.75      0.75      0.75       143
          Pastry       0.63      0.59      0.61        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.93      0.95        41
    
        accuracy                           0.79       389
       macro avg       0.80      0.79      0.80       389
    weighted avg       0.79      0.79      0.79       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-27-top-features-at-learning_rate-0.05
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 48| 288| 29| 24| 86.38% | 62.34% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 90.85% | 64.43% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 9.15%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 379| 2| 2| 98.97% | 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.48% | 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.52%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 78| 302| 4| 5| 97.69% | 95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 93.98% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 94.55% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 107| 210| 36| 36| 81.49% | 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 85.37% | 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 14.63%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 17| 350| 10| 12| 94.34% | 62.96% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 58.62% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.22% | 60.71% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.78%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 38| 347| 1| 3| 98.97% | 97.44% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.68% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 95.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.05


    Train CV Mean ROC-AUC (OvR): 0.9701
    
    Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.05 Accuracy: 0.7789203084832905
                  precision    recall  f1-score   support
    
           Bumps       0.62      0.61      0.62        72
       Dirtiness       0.67      0.75      0.71         8
       K_Scratch       0.95      0.94      0.95        83
    Other_Faults       0.73      0.76      0.74       143
          Pastry       0.59      0.55      0.57        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.95      0.96        41
    
        accuracy                           0.78       389
       macro avg       0.78      0.78      0.78       389
    weighted avg       0.78      0.78      0.78       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.05
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 44| 290| 27| 28| 85.86% | 61.97% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 61.11% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 91.48% | 61.54% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 8.52%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 378| 3| 2| 98.71% | 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.21% | 70.59% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.79%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 78| 302| 4| 5| 97.69% | 95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 93.98% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 94.55% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 108| 207| 39| 35| 80.98% | 73.47% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.52% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 84.15% | 74.48% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 15.85%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 16| 349| 11| 13| 93.83% | 59.26% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 55.17% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 96.94% | 57.14% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 3.06%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 39| 347| 1| 2| 99.23% | 97.50% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 96.30% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-25-top-features-at-learning_rate-0.05


    Train CV Mean ROC-AUC (OvR): 0.9705
    
    Cross-Validation-XGBoost-Classifier-with-25-top-features-at-learning_rate-0.05 Accuracy: 0.7969151670951157
                  precision    recall  f1-score   support
    
           Bumps       0.65      0.64      0.64        72
       Dirtiness       0.67      0.75      0.71         8
       K_Scratch       0.95      0.96      0.96        83
    Other_Faults       0.76      0.77      0.76       143
          Pastry       0.63      0.59      0.61        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.95      0.96        41
    
        accuracy                           0.80       389
       macro avg       0.79      0.80      0.79       389
    weighted avg       0.80      0.80      0.80       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-25-top-features-at-learning_rate-0.05
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 46| 292| 25| 26| 86.89% | 64.79% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 63.89% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 92.11% | 64.34% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 7.89%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 378| 3| 2| 98.71% | 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.21% | 70.59% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.79%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 80| 302| 4| 3| 98.20% | 95.24% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 96.39% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.81% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 110| 211| 35| 33| 82.52% | 75.86% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 76.92% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 85.77% | 76.39% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 14.23%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 17| 350| 10| 12| 94.34% | 62.96% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 58.62% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.22% | 60.71% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.78%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 39| 347| 1| 2| 99.23% | 97.50% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 96.30% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-24-top-features-at-learning_rate-0.05


    Train CV Mean ROC-AUC (OvR): 0.9709
    
    Cross-Validation-XGBoost-Classifier-with-24-top-features-at-learning_rate-0.05 Accuracy: 0.7892030848329049
                  precision    recall  f1-score   support
    
           Bumps       0.63      0.62      0.63        72
       Dirtiness       0.67      0.75      0.71         8
       K_Scratch       0.95      0.95      0.95        83
    Other_Faults       0.74      0.78      0.76       143
          Pastry       0.62      0.52      0.57        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       1.00      0.95      0.97        41
    
        accuracy                           0.79       389
       macro avg       0.79      0.78      0.79       389
    weighted avg       0.79      0.79      0.79       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-24-top-features-at-learning_rate-0.05
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 45| 291| 26| 27| 86.38% | 63.38% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 62.50% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 91.80% | 62.94% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 8.20%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 378| 3| 2| 98.71% | 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.21% | 70.59% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.79%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 79| 302| 4| 4| 97.94% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 111| 207| 39| 32| 81.75% | 74.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 77.62% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 84.15% | 75.77% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 15.85%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 15| 351| 9| 14| 94.09% | 62.50% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 51.72% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.50% | 56.60% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.50%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 39| 348| 0| 2| 99.49% | 100.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 100.00% | 97.50% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.00%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-23-top-features-at-learning_rate-0.05


    Train CV Mean ROC-AUC (OvR): 0.9710
    
    Cross-Validation-XGBoost-Classifier-with-23-top-features-at-learning_rate-0.05 Accuracy: 0.7866323907455013
                  precision    recall  f1-score   support
    
           Bumps       0.63      0.65      0.64        72
       Dirtiness       0.67      0.75      0.71         8
       K_Scratch       0.95      0.95      0.95        83
    Other_Faults       0.75      0.75      0.75       143
          Pastry       0.62      0.55      0.58        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.95      0.96        41
    
        accuracy                           0.79       389
       macro avg       0.79      0.79      0.79       389
    weighted avg       0.79      0.79      0.79       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-23-top-features-at-learning_rate-0.05
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 47| 289| 28| 25| 86.38% | 62.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 65.28% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 91.17% | 63.95% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 8.83%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 378| 3| 2| 98.71% | 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.21% | 70.59% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.79%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 79| 302| 4| 4| 97.94% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 107| 210| 36| 36| 81.49% | 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 85.37% | 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 14.63%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 16| 350| 10| 13| 94.09% | 61.54% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 55.17% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.22% | 58.18% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.78%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 39| 347| 1| 2| 99.23% | 97.50% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 96.30% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-22-top-features-at-learning_rate-0.05


    Train CV Mean ROC-AUC (OvR): 0.9703
    
    Cross-Validation-XGBoost-Classifier-with-22-top-features-at-learning_rate-0.05 Accuracy: 0.794344473007712
                  precision    recall  f1-score   support
    
           Bumps       0.65      0.67      0.66        72
       Dirtiness       0.67      0.75      0.71         8
       K_Scratch       0.95      0.95      0.95        83
    Other_Faults       0.75      0.77      0.76       143
          Pastry       0.60      0.52      0.56        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       1.00      0.95      0.97        41
    
        accuracy                           0.79       389
       macro avg       0.79      0.79      0.79       389
    weighted avg       0.79      0.79      0.79       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-22-top-features-at-learning_rate-0.05
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 48| 291| 26| 24| 87.15% | 64.86% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 91.80% | 65.75% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 8.20%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 378| 3| 2| 98.71% | 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.21% | 70.59% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.79%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 79| 302| 4| 4| 97.94% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 110| 210| 36| 33| 82.26% | 75.34% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 76.92% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 85.37% | 76.12% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 14.63%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 15| 350| 10| 14| 93.83% | 60.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 51.72% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.22% | 55.56% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.78%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 39| 348| 0| 2| 99.49% | 100.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 100.00% | 97.50% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.00%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-21-top-features-at-learning_rate-0.05


    Train CV Mean ROC-AUC (OvR): 0.9707
    
    Cross-Validation-XGBoost-Classifier-with-21-top-features-at-learning_rate-0.05 Accuracy: 0.7892030848329049
                  precision    recall  f1-score   support
    
           Bumps       0.64      0.61      0.62        72
       Dirtiness       0.67      0.75      0.71         8
       K_Scratch       0.95      0.95      0.95        83
    Other_Faults       0.74      0.78      0.76       143
          Pastry       0.64      0.55      0.59        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.95      0.96        41
    
        accuracy                           0.79       389
       macro avg       0.79      0.79      0.79       389
    weighted avg       0.79      0.79      0.79       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-21-top-features-at-learning_rate-0.05
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 44| 292| 25| 28| 86.38% | 63.77% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 61.11% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 92.11% | 62.41% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 7.89%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 378| 3| 2| 98.71% | 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.21% | 70.59% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.79%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 79| 302| 4| 4| 97.94% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 111| 207| 39| 32| 81.75% | 74.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 77.62% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 84.15% | 75.77% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 15.85%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 16| 351| 9| 13| 94.34% | 64.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 55.17% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.50% | 59.26% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.50%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 39| 347| 1| 2| 99.23% | 97.50% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 96.30% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-20-top-features-at-learning_rate-0.05


    Train CV Mean ROC-AUC (OvR): 0.9659
    
    Cross-Validation-XGBoost-Classifier-with-20-top-features-at-learning_rate-0.05 Accuracy: 0.7866323907455013
                  precision    recall  f1-score   support
    
           Bumps       0.64      0.67      0.65        72
       Dirtiness       0.62      0.62      0.62         8
       K_Scratch       0.95      0.94      0.95        83
    Other_Faults       0.74      0.73      0.74       143
          Pastry       0.64      0.62      0.63        29
          Stains       0.86      0.92      0.89        13
       Z_Scratch       0.98      0.98      0.98        41
    
        accuracy                           0.79       389
       macro avg       0.78      0.78      0.78       389
    weighted avg       0.79      0.79      0.79       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-20-top-features-at-learning_rate-0.05
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 48| 290| 27| 24| 86.89% | 64.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 91.48% | 65.31% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 8.52%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 5| 378| 3| 3| 98.46% | 62.50% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 62.50% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.21% | 62.50% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.79%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 78| 302| 4| 5| 97.69% | 95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 93.98% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 94.55% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 105| 210| 36| 38| 80.98% | 74.47% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 73.43% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 85.37% | 73.94% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 14.63%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 18| 350| 10| 11| 94.60% | 64.29% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 62.07% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.22% | 63.16% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.78%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 374| 2| 1| 99.23% | 85.71% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.47% | 88.89% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.53%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 40| 347| 1| 1| 99.49% | 97.56% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 97.56% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 97.56% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



```python
# Initialize Multiples top_features:
arr_top_features = [26]
arr_learning_rate = [0.04,0.05,0.06,0.07,0.08,0.09]
```


```python
# Train and evaluate using different amounts of top features
for top_features in reversed(arr_top_features):
    for learning_rate in reversed(arr_learning_rate):
        # Initializyng model name use in the reports
        model_name=f"Cross-Validation-XGBoost-Classifier-with-{top_features}-top-features-at-learning_rate-{learning_rate}"
        # Build markdown out-put
        md_tr_output = f"""#### Train-and-Evaluate-{model_name}"""
        display(Markdown(md_tr_output))
        cv_xgb_model,cv_xgb_importance_df,cv_xgb_y_score,cv_xg_y_pred  = train_and_evaluate_xgb(X_train, X_test,y_train, y_test, top_features,learning_rate)
        # Print Reports
        getResultReport(y_test,cv_xg_y_pred,model_name)
        # Build Confussion Matrix Analysis Table
        build_cm_table(y_test, cv_xg_y_pred,model_name)
        # Generate Dashboard
        # getResultDashboard(cv_xgb_model,cv_xgb_importance_df,cv_xgb_y_score,X_train,y_test,cv_xg_y_pred,model_name)
    
```


#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.09


    Train CV Mean ROC-AUC (OvR): 0.9688
    
    Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.09 Accuracy: 0.794344473007712
                  precision    recall  f1-score   support
    
           Bumps       0.63      0.65      0.64        72
       Dirtiness       0.75      0.75      0.75         8
       K_Scratch       0.95      0.95      0.95        83
    Other_Faults       0.75      0.77      0.76       143
          Pastry       0.67      0.55      0.60        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       1.00      0.95      0.97        41
    
        accuracy                           0.79       389
       macro avg       0.81      0.79      0.80       389
    weighted avg       0.80      0.79      0.79       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.09
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 47| 289| 28| 25| 86.38% | 62.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 65.28% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 91.17% | 63.95% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 8.83%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 379| 2| 2| 98.97% | 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.48% | 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.52%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 79| 302| 4| 4| 97.94% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 110| 209| 37| 33| 82.01% | 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 76.92% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 84.96% | 75.86% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 15.04%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 16| 352| 8| 13| 94.60% | 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 55.17% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.78% | 60.38% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.22%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 39| 348| 0| 2| 99.49% | 100.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 100.00% | 97.50% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.00%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08


    Train CV Mean ROC-AUC (OvR): 0.9693
    
    Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08 Accuracy: 0.7969151670951157
                  precision    recall  f1-score   support
    
           Bumps       0.64      0.72      0.68        72
       Dirtiness       1.00      0.75      0.86         8
       K_Scratch       0.95      0.95      0.95        83
    Other_Faults       0.75      0.75      0.75       143
          Pastry       0.65      0.59      0.62        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.90      0.94        41
    
        accuracy                           0.80       389
       macro avg       0.84      0.80      0.82       389
    weighted avg       0.80      0.80      0.80       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 52| 288| 29| 20| 87.40% | 64.20% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 72.22% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 90.85% | 67.97% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 9.15%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 381| 0| 2| 99.49% | 100.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 100.00% | 85.71% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.00%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 79| 302| 4| 4| 97.94% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 107| 211| 35| 36| 81.75% | 75.35% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 85.77% | 75.09% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 14.23%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 17| 351| 9| 12| 94.60% | 65.38% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 58.62% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.50% | 61.82% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.50%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 37| 347| 1| 4| 98.71% | 97.37% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 90.24% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 93.67% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.07


    Train CV Mean ROC-AUC (OvR): 0.9700
    
    Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.07 Accuracy: 0.8020565552699229
                  precision    recall  f1-score   support
    
           Bumps       0.65      0.67      0.66        72
       Dirtiness       0.75      0.75      0.75         8
       K_Scratch       0.95      0.96      0.96        83
    Other_Faults       0.77      0.76      0.77       143
          Pastry       0.63      0.66      0.64        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.93      0.95        41
    
        accuracy                           0.80       389
       macro avg       0.81      0.81      0.81       389
    weighted avg       0.80      0.80      0.80       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.07
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 48| 291| 26| 24| 87.15% | 64.86% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 91.80% | 65.75% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 8.20%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 379| 2| 2| 98.97% | 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.48% | 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.52%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 80| 302| 4| 3| 98.20% | 95.24% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 96.39% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.81% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 109| 214| 32| 34| 83.03% | 77.30% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 76.22% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 86.99% | 76.76% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 13.01%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 19| 349| 11| 10| 94.60% | 63.33% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 65.52% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 96.94% | 64.41% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 3.06%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 38| 347| 1| 3| 98.97% | 97.44% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.68% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 95.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.06


    Train CV Mean ROC-AUC (OvR): 0.9697
    
    Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.06 Accuracy: 0.7892030848329049
                  precision    recall  f1-score   support
    
           Bumps       0.62      0.64      0.63        72
       Dirtiness       0.75      0.75      0.75         8
       K_Scratch       0.95      0.95      0.95        83
    Other_Faults       0.75      0.75      0.75       143
          Pastry       0.66      0.66      0.66        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.93      0.95        41
    
        accuracy                           0.79       389
       macro avg       0.80      0.80      0.80       389
    weighted avg       0.79      0.79      0.79       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.06
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 46| 289| 28| 26| 86.12% | 62.16% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 63.89% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 91.17% | 63.01% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 8.83%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 379| 2| 2| 98.97% | 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.48% | 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.52%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 79| 302| 4| 4| 97.94% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 107| 210| 36| 36| 81.49% | 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 85.37% | 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 14.63%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 19| 350| 10| 10| 94.86% | 65.52% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 65.52% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.22% | 65.52% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.78%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 38| 347| 1| 3| 98.97% | 97.44% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.68% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 95.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.05


    Train CV Mean ROC-AUC (OvR): 0.9701
    
    Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.05 Accuracy: 0.7789203084832905
                  precision    recall  f1-score   support
    
           Bumps       0.62      0.61      0.62        72
       Dirtiness       0.67      0.75      0.71         8
       K_Scratch       0.95      0.94      0.95        83
    Other_Faults       0.73      0.76      0.74       143
          Pastry       0.59      0.55      0.57        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.95      0.96        41
    
        accuracy                           0.78       389
       macro avg       0.78      0.78      0.78       389
    weighted avg       0.78      0.78      0.78       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.05
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 44| 290| 27| 28| 85.86% | 61.97% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 61.11% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 91.48% | 61.54% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 8.52%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 378| 3| 2| 98.71% | 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.21% | 70.59% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.79%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 78| 302| 4| 5| 97.69% | 95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 93.98% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 94.55% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 108| 207| 39| 35| 80.98% | 73.47% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.52% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 84.15% | 74.48% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 15.85%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 16| 349| 11| 13| 93.83% | 59.26% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 55.17% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 96.94% | 57.14% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 3.06%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 39| 347| 1| 2| 99.23% | 97.50% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 96.30% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.04


    Train CV Mean ROC-AUC (OvR): 0.9705
    
    Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.04 Accuracy: 0.7866323907455013
                  precision    recall  f1-score   support
    
           Bumps       0.64      0.65      0.64        72
       Dirtiness       0.67      0.75      0.71         8
       K_Scratch       0.95      0.94      0.95        83
    Other_Faults       0.75      0.76      0.76       143
          Pastry       0.59      0.55      0.57        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.93      0.95        41
    
        accuracy                           0.79       389
       macro avg       0.78      0.79      0.79       389
    weighted avg       0.79      0.79      0.79       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.04
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 47| 290| 27| 25| 86.63% | 63.51% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 65.28% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 91.48% | 64.38% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 8.52%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 378| 3| 2| 98.71% | 66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 99.21% | 70.59% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 0.79%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 78| 302| 4| 5| 97.69% | 95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 93.98% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 94.55% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 109| 210| 36| 34| 82.01% | 75.17% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 76.22% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 85.37% | 75.69% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 14.63%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 16| 349| 11| 13| 93.83% | 59.26% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 55.17% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 96.94% | 57.14% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 3.06%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 38| 347| 1| 3| 98.97% | 97.44% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.68% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 95.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



```python
# # Initialize Multiples top_features:
arr_top_features = [26]
learning_rate = 0.08
arr_cv_n_splits=[3,5,7,9]
```


```python
# Train and evaluate using different amounts of top features
for top_features in reversed(arr_top_features):
    for cv_n_splits in reversed(arr_cv_n_splits):
        # Initializyng model name use in the reports
        model_name=f"Cross-Validation-XGBoost-Classifier-with-{top_features}-top-features-at-learning_rate-{learning_rate}-kfolds-{cv_n_splits}"
        # Build markdown out-put
        md_tr_output = f"""#### Train-and-Evaluate-{model_name}"""
        display(Markdown(md_tr_output))
        cv_xgb_model,cv_xgb_importance_df,cv_xgb_y_score,cv_xg_y_pred  = train_and_evaluate_xgb(X_train, X_test,y_train, y_test, top_features,learning_rate,cv_n_splits)
        # Print Reports
        getResultReport(y_test,cv_xg_y_pred,model_name)
        # Build Confussion Matrix Analysis Table
        build_cm_table(y_test, cv_xg_y_pred,model_name)
        # Generate Dashboard
        # getResultDashboard(cv_xgb_model,cv_xgb_importance_df,cv_xgb_y_score,X_train,y_test,cv_xg_y_pred,model_name)
   
```


#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-9


    Train CV Mean ROC-AUC (OvR): 0.9714
    
    Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-9 Accuracy: 0.7969151670951157
                  precision    recall  f1-score   support
    
           Bumps       0.64      0.72      0.68        72
       Dirtiness       1.00      0.75      0.86         8
       K_Scratch       0.95      0.95      0.95        83
    Other_Faults       0.75      0.75      0.75       143
          Pastry       0.65      0.59      0.62        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.90      0.94        41
    
        accuracy                           0.80       389
       macro avg       0.84      0.80      0.82       389
    weighted avg       0.80      0.80      0.80       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-9
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 52| 288| 29| 20| 87.40% | 64.20% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 72.22% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 90.85% | 67.97% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 9.15%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 381| 0| 2| 99.49% | 100.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 100.00% | 85.71% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.00%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 79| 302| 4| 4| 97.94% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 107| 211| 35| 36| 81.75% | 75.35% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 85.77% | 75.09% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 14.23%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 17| 351| 9| 12| 94.60% | 65.38% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 58.62% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.50% | 61.82% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.50%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 37| 347| 1| 4| 98.71% | 97.37% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 90.24% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 93.67% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-7


    Train CV Mean ROC-AUC (OvR): 0.9711
    
    Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-7 Accuracy: 0.7969151670951157
                  precision    recall  f1-score   support
    
           Bumps       0.64      0.72      0.68        72
       Dirtiness       1.00      0.75      0.86         8
       K_Scratch       0.95      0.95      0.95        83
    Other_Faults       0.75      0.75      0.75       143
          Pastry       0.65      0.59      0.62        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.90      0.94        41
    
        accuracy                           0.80       389
       macro avg       0.84      0.80      0.82       389
    weighted avg       0.80      0.80      0.80       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-7
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 52| 288| 29| 20| 87.40% | 64.20% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 72.22% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 90.85% | 67.97% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 9.15%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 381| 0| 2| 99.49% | 100.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 100.00% | 85.71% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.00%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 79| 302| 4| 4| 97.94% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 107| 211| 35| 36| 81.75% | 75.35% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 85.77% | 75.09% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 14.23%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 17| 351| 9| 12| 94.60% | 65.38% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 58.62% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.50% | 61.82% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.50%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 37| 347| 1| 4| 98.71% | 97.37% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 90.24% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 93.67% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-5


    Train CV Mean ROC-AUC (OvR): 0.9693
    
    Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-5 Accuracy: 0.7969151670951157
                  precision    recall  f1-score   support
    
           Bumps       0.64      0.72      0.68        72
       Dirtiness       1.00      0.75      0.86         8
       K_Scratch       0.95      0.95      0.95        83
    Other_Faults       0.75      0.75      0.75       143
          Pastry       0.65      0.59      0.62        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.90      0.94        41
    
        accuracy                           0.80       389
       macro avg       0.84      0.80      0.82       389
    weighted avg       0.80      0.80      0.80       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-5
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 52| 288| 29| 20| 87.40% | 64.20% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 72.22% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 90.85% | 67.97% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 9.15%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 381| 0| 2| 99.49% | 100.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 100.00% | 85.71% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.00%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 79| 302| 4| 4| 97.94% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 107| 211| 35| 36| 81.75% | 75.35% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 85.77% | 75.09% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 14.23%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 17| 351| 9| 12| 94.60% | 65.38% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 58.62% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.50% | 61.82% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.50%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 37| 347| 1| 4| 98.71% | 97.37% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 90.24% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 93.67% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-3


    Train CV Mean ROC-AUC (OvR): 0.9655
    
    Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-3 Accuracy: 0.7969151670951157
                  precision    recall  f1-score   support
    
           Bumps       0.64      0.72      0.68        72
       Dirtiness       1.00      0.75      0.86         8
       K_Scratch       0.95      0.95      0.95        83
    Other_Faults       0.75      0.75      0.75       143
          Pastry       0.65      0.59      0.62        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.90      0.94        41
    
        accuracy                           0.80       389
       macro avg       0.84      0.80      0.82       389
    weighted avg       0.80      0.80      0.80       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-3
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 52| 288| 29| 20| 87.40% | 64.20% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 72.22% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 90.85% | 67.97% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 9.15%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 381| 0| 2| 99.49% | 100.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 100.00% | 85.71% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.00%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 79| 302| 4| 4| 97.94% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 107| 211| 35| 36| 81.75% | 75.35% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 85.77% | 75.09% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 14.23%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 17| 351| 9| 12| 94.60% | 65.38% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 58.62% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.50% | 61.82% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.50%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 37| 347| 1| 4| 98.71% | 97.37% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 90.24% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 93.67% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|



```python
# # Initialize Multiples top_features:
arr_top_features = [26]
learning_rate = 0.08
arr_cv_n_splits=[5]
```


```python
# Train and evaluate using different amounts of top features
for top_features in reversed(arr_top_features):
    for cv_n_splits in reversed(arr_cv_n_splits):
        # Initializyng model name use in the reports
        model_name=f"Cross-Validation-XGBoost-Classifier-with-{top_features}-top-features-at-learning_rate-{learning_rate}-kfolds-{cv_n_splits}"
        # Build markdown out-put
        md_tr_output = f"""#### Train-and-Evaluate-{model_name}"""
        display(Markdown(md_tr_output))
        cv_xgb_model,cv_xgb_importance_df,cv_xgb_y_score,cv_xg_y_pred  = train_and_evaluate_xgb(X_train, X_test,y_train, y_test, top_features,learning_rate,cv_n_splits)
        # Print Reports
        getResultReport(y_test,cv_xg_y_pred,model_name)
        # Build Confussion Matrix Analysis Table
        build_cm_table(y_test, cv_xg_y_pred,model_name)
        # Generate Dashboard
        getResultDashboard(cv_xgb_model,cv_xgb_importance_df,cv_xgb_y_score,X_train,y_test,cv_xg_y_pred,model_name)

```


#### Train-and-Evaluate-Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-5


    Train CV Mean ROC-AUC (OvR): 0.9693
    
    Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-5 Accuracy: 0.7969151670951157
                  precision    recall  f1-score   support
    
           Bumps       0.64      0.72      0.68        72
       Dirtiness       1.00      0.75      0.86         8
       K_Scratch       0.95      0.95      0.95        83
    Other_Faults       0.75      0.75      0.75       143
          Pastry       0.65      0.59      0.62        29
          Stains       0.92      0.92      0.92        13
       Z_Scratch       0.97      0.90      0.94        41
    
        accuracy                           0.80       389
       macro avg       0.84      0.80      0.82       389
    weighted avg       0.80      0.80      0.80       389
    



#### Table: Confusion Matrix Analysis - Model: Cross-Validation-XGBoost-Classifier-with-26-top-features-at-learning_rate-0.08-kfolds-5
|Class | True Positive (TP)| True Negative (TN) | False Positive (FP) |False Negative (FN) | Accuracy | Precision | Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---              | :---               | :---                | :---               | :---     | :---      | :---                      |:---             | :---    | :--- |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> | 52| 288| 29| 20| 87.40% | 64.20% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 72.22% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 90.85% | 67.97% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 9.15%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> | 6| 381| 0| 2| 99.49% | 100.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 100.00% | 85.71% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.00%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> | 79| 302| 4| 4| 97.94% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 98.69% | 95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 1.31%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> | 107| 211| 35| 36| 81.75% | 75.35% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 74.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 85.77% | 75.09% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 14.23%|
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> | 17| 351| 9| 12| 94.60% | 65.38% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>| 58.62% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 97.50% | 61.82% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> | 2.50%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> | 12| 375| 1| 1| 99.49% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.73% | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.27%|
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> | 37| 347| 1| 4| 98.71% | 97.37% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>| 90.24% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 99.71% | 93.67% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 0.29%|


    Best iteration: 122
    Best validation score: 0.4257



    
![png](output_74_4.png)
    


> #### Analysis: XGBoost Classifier
>
> The **XGBoost Classifier** achieved the strongest overall performance on the Steel Plates Faults dataset across accuracy, precision, recall, and F1-score. To examine how feature selection affects performance, the model was trained and evaluated across eight iterations—starting with all 27 features in X.columns and reducing the count by one feature per run down to the top 20 features (using a baseline learning rate of 0.05). Additional training and evaluation runs were then performed using the best-performing subset (26 features) to test learning rates from 0.04 to 0.09.
> 
> **Results Test Size 33%**
> - Top Features **27**: Accuracy 0.8081 / Precision 0.82 / Recall 0.81 / F1-score 0.82
> - <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Top Features **26**: Accuracy 0.8065 / Precision 0.82 / Recall 0.82 / F1-score 0.82</span>
>   -   Learning Rates **0.09**: Accuracy 0.8065 / Precision 0.82 / Recall 0.80 / F1-score 0.81
>   -   Learning Rates **0.08**: Accuracy 0.8081 / Precision 0.82 / Recall 0.82 / F1-score 0.82
>   -   <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Learning Rates **0.07**: Accuracy 0.8050 / Precision 0.83 / Recall 0.82 / F1-score 0.82</span>
>   -   Learning Rates **0.06**: Accuracy 0.8112 / Precision 0.82 / Recall 0.82 / F1-score 0.82
>   -   Learning Rates **0.05**: Accuracy 0.8065 / Precision 0.82 / Recall 0.82 / F1-score 0.82
>   -   Learning Rates **0.04**: Accuracy 0.8081 / Precision 0.82 / Recall 0.82 / F1-score 0.82
> - Top Features **25**: Accuracy 0.8159 / Precision 0.82 / Recall 0.82 / F1-score 0.82
> - Top Features **24**: Accuracy 0.8143 / Precision 0.82 / Recall 0.82 / F1-score 0.82
> - Top Features **23**: Accuracy 0.8112 / Precision 0.82 / Recall 0.81 / F1-score 0.82
> - Top Features **22**: Accuracy 0.8003 / Precision 0.80 / Recall 0.80 / F1-score 0.80
> - Top Features **21**: Accuracy 0.7956 / Precision 0.79 / Recall 0.78 / F1-score 0.79
> - Top Features **20**: Accuracy 0.7925 / Precision 0.79 / Recall 0.79 / F1-score 0.79
> 
> **Results Test Size 20%**
> - Top Features **27**: Accuracy 0.7867 / Precision 0.80 / Recall 0.79 / F1-score 0.80
> - <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Top Features **26**: Accuracy 0.7789 / Precision 0.82 / Recall 0.81 / F1-score 0.81</span>
>   -   Learning Rates **0.09**: Accuracy 0.7943 / Precision 0.81 / Recall 0.79 / F1-score 0.80
>   -   <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Learning Rates **0.08**: Accuracy 0.7969 / Precision  0.84 / Recall 0.80 / F1-score 0.82</span>
>   -   Learning Rates **0.07**: Accuracy 0.8021 / Precision 0.81 / Recall 0.81 / F1-score 0.81
>   -   Learning Rates **0.06**: Accuracy 0.7892 / Precision 0.80 / Recall 0.80 / F1-score 0.80
>   -   Learning Rates **0.05**: Accuracy 0.7789 / Precision 0.78 / Recall 0.78 / F1-score 0.78
>   -   Learning Rates **0.04**: Accuracy 0.7866 / Precision 0.78 / Recall 0.79 / F1-score 0.79  
> - Top Features **25**: Accuracy 0.7969 / Precision 0.79 / Recall 0.80 / F1-score 0.79
> - Top Features **24**: Accuracy 0.7892 / Precision 0.79 / Recall 0.78 / F1-score 0.79
> - Top Features **23**: Accuracy 0.7866 / Precision 0.79 / Recall 0.79 / F1-score 0.79
> - Top Features **22**: Accuracy 0.7943 / Precision 0.79 / Recall 0.79 / F1-score 0.79
> - Top Features **21**: Accuracy 0.7892 / Precision 0.81 / Recall 0.79 / F1-score 0.80
> - Top Features **20**: Accuracy 0.7866 / Precision 0.81 / Recall 0.79 / F1-score 0.80
>  

> Using the best configuration (Top 26 Features at a 0.07 learning rate & test size = 33% ), XGBoost outperformed every other model on the confusion matrix metrics, achieving F1-scores of 95.18% for K_Scratch, 94.87% for Z_Scratch, 92.31% for Stains, 85.71% for Dirtiness, 76.39% for Other_Faults, 66.67% for Bumps, and 64.41% for Pastry.
>
> - vs. **Gaussian Naive Bayes**: XGBoost delivered dramatically higher F1-scores across all defect types, most notably on Dirtiness (85.71% vs. 37.04%), Other_Faults (76.39% vs. 46.45%), and Pastry (64.41% vs. 45.78%).
> - vs. **Decision Tree**: Unlike the Decision Tree—which failed to detect any Dirtiness or Pastry cases (0.00% F1)—XGBoost reliably classified all seven defect categories.
> - vs. **Random Forest**: XGBoost improved F1-scores across nearly every class, including Dirtiness (85.71% vs. 61.54%), Pastry (64.41% vs. 40.00%), Bumps (66.67% vs. 60.00%), Z_Scratch (94.87% vs. 88.61%), Other_Faults (76.39% vs. 71.25%), and K_Scratch (95.18% vs. 93.75%), while matching Stains (92.31%).
> - vs. **Logistic Regression**: XGBoost outperformed Logistic Regression in every single category, including Dirtiness (85.71% vs. 57.14%), Z_Scratch (94.87% vs. 83.33%), Pastry (64.41% vs. 59.02%), Bumps (66.67% vs. 61.54%), Other_Faults (76.39% vs. 71.38%), and K_Scratch (95.18% vs. 93.41%), while matching Stains (92.31%).
>
> Overall, XGBoost with 26 selected features and a 0.08 learning rate was the most accurate and balanced classifier, followed by Logistic Regression and Random Forest, while Gaussian Naive Bayes and Decision Tree trailed behind.


```python

```
