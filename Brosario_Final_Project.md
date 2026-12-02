> ## Berto Rosario-Serrano
> # Machine Learning for Steel Plate Fault Classification
> 
> DATA 780 – Machine Learning | Final Project 
> 
> December 2026

# Abstract

> Steel plate fault detection is an important quality-control process in the steel manufacturing industry. The Steel Plates Faults dataset contains seven defect classes Bumps, Dirtiness, K-Scratch, Other Faults, Pastry, Stains, and Z-Scratch across imbalanced class distributions, making minority-class detection difficult. This study benchmarks Gaussian Naive Bayes, Decision Tree, Logistic Regression, Random Forest, and XG Boost using accuracy, precision, recall, F1-score, and confusion matrices to identify an effective fault-classification model. XG Boost achieved the highest overall accuracy at 80.21% (macro F1: 0.81), outperforming Logistic Regression, while per-class F1-scores varied substantially between frequent and rare defect categories. These results quantify how class imbalance affects multi-class defect prediction and guide model selection for automated steel quality control.
>
# Introduction
> Class imbalance is a common challenge in multi-class classification because models tend to favor majority classes, often reducing performance for minority classes. As a result, overall accuracy alone may not provide a complete picture of model effectiveness.
> 
> This project evaluates five machine learning algorithms, **Gaussian Naive Bayes, Decision Tree, Logistic Regression, Random Forest, and XG Boost**, using the **Steel Plates Faults** dataset. The dataset contains seven defect classes: **Bumps, Dirtiness, K-Scratch, Other Faults, Pastry, Stains, and Z-Scratch**. Model performance is evaluated using accuracy, precision, recall, F1-score, and confusion matrices to compare classification effectiveness across all fault categories.
>
> Class-level performance is also examined to identify strengths and weaknesses for each defect type, particularly minority classes that are more difficult to detect. By comparing both overall and class-specific metrics, this study determines which machine learning model provides the best balance of **accuracy, precision, recall, and F1-score** for steel plate fault classification and identifies opportunities for future performance improvements.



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
# from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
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

# Logistic Regression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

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

warnings.filterwarnings("ignore", category=ConvergenceWarning)
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_style("whitegrid")
pd.set_option("display.width", 140)

IMPORTANCE_FEATURES = 15
```


```python
# Markdown Legend
# Low: < 50% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span>'
# Medium: >50% && < 80% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>'
# High > 80%: <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>'

```


```python
from ucimlrepo import fetch_ucirepo 
  
# fetch dataset 
steel_plates_faults = fetch_ucirepo(id=198) 
print(steel_plates_faults.type)
```

    None


> # Dataset Description and Exploratory Analysis
> #### 2.1 Dataset Structure
> The Steel Plates Faults dataset with a shape (1941, 34) and consists of 1,941observations collected from stainless steel plates inspected during an industrial production process.  Each observation contains 27 predictor features and corresponds to one of seven exclusive target classes representing different types of defects.

## Class-Distribution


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


> #### 2.2 Exploratory Analysis:
> The correlation heatmap shows that most features have weak or moderate relationships, while only a few features are strongly related. The distribution plots show that many features have uneven values and different ranges. The target classes are also unbalanced, with Other_Faults having many more samples than Dirtiness and Stains. Overall, the analysis helps explain the data and supports the need for data preparation before building classification models.


```python
df_steel_plates_faults.hist(figsize=(14, 8))
plt.tight_layout()
plt.show()
```


    
![png](output_11_0.png)
    



```python
corr_matrix = df_steel_plates_faults.corr(numeric_only=True)

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, cmap="coolwarm")
plt.title("Data ExploratorSteel Plates Faults")
plt.show()
```


    
![png](output_12_0.png)
    


> ### 3 Methodology
>
> #### 3.1 Data Preparation
> Prior to model training, exploratory data analysis will be performed to assess feature distributions, class balance, and data quality issues such as missing values or anomalies.
> 1.	**Target Variable Transformation:** Seven separate binary indicator columns will be consolidated into a single multi-class label comprising seven distinct classes.
> 2.	**Target and Features Separation:** The processed dataset will be separated into a feature matrix (X) containing predictor variables and a target vector (y) holding the multi-class label.
> 3.    **Train-Test Split:** The data will be divided into an 80% training set and a 20% test set, a fixed random seed will be used for reproducibility, and stratified sampling will be considered to preserve class proportions across the seven classes.
>  ### 3.2 Candidate Models
> Five supervised classification algorithms will be trained on the 80% training set and evaluated on the 20% test set to identify the best-performing model across the seven target classes:
> 1.	Gaussian Naive Bayes (GaussianNB): Provides a fast probabilistic baseline assuming conditional independence and continuous features.  The likelihood of the features is assumed to be Gaussian:
> 2.	Decision Tree Classifier: Offers an interpretable non-linear model that splits features into hierarchical decision rules.
> 3.	Logistic Regression Classifier: Serves as a linear multi-class baseline to benchmark how well linear boundaries separate the seven classes.
> 4.	Random Forest Classifier: Builds an ensemble of decision trees to reduce overfitting and capture non-linear feature interactions.
> 5.	XGBoost Classifier: Applies gradient-boosted trees for strong performance on structured or tabular multi-class data.




```python
# data (as pandas dataframes) 
X = steel_plates_faults.data.features 
y = steel_plates_faults.data.targets 
```


```python
# Convert fault columns to single class
y = y.idxmax(axis=1)

# Encode Labels

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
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
def getAccuracyScore(ytest,y_pred):
    return accuracy_score(y_test, y_pred)
```


```python
def getClassificationReport(y_test,y_pred,model_name):
    print(f"\n{model_name} Classification Report:")
    print(classification_report(y_test,y_pred,target_names=label_encoder.classes_,zero_division=0))
```


```python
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


```python
def getROC_Data(y_test):
    # ROC Data
    return label_binarize(
        y_test,
        classes=np.arange(len(label_encoder.classes_)) 
)
```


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
    ax3.set_title(f"Top {IMPORTANCE_FEATURES} Important Features")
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
    # finally:
        # ALWAYS runs, whether an error occurred or not (ideal for cleanup)
        # print("ax5: Execution complete.")
    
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
            # plt.figure(figsize=(8, 5))
            ax6.plot(x_axis, results['validation_0']['mlogloss'], label='Train')
            ax6.plot(x_axis, results['validation_1']['mlogloss'], label='Validation')
            ax6.axvline(model.best_iteration, color='red', linestyle='--', label='Best Iteration')
            ax6.set_xlabel('Boosting Rounds')
            ax6.set_ylabel('Log Loss')
            ax6.set_title('XGBoost Overfitting Monitor')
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
            ax6.set_title('Learning Curve')
        ax6.legend()
        ax6.grid(True)
    except Exception as e:
        # Catches any other unexpected error and stores its details in 'e'
        print(f"ax6: Unexpected error: {e}")
        return
        # Overall Title
    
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


```python
def getResultReport(y_test,y_pred,model_name):
    print(f"\n{model_name} Accuracy: {getAccuracyScore(y_test,y_pred)}")
    getClassificationReport(y_test,y_pred,model_name)
    # getConfussionMatrix(y_test,y_pred,model_name)
```


```python
# GaussianNB Classifier
def getGaussianNBClassifier(X_train, X_test, y_train, y_test):
   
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
    ).head(IMPORTANCE_FEATURES)
    
    return nb_model,importance_df,y_score,nb_model.predict(X_test)
```


```python
# Initializyng model name use in the reports
model_name="GaussianNB Classifier"
nb_model,nb_importance_df,nb_y_score,nb_y_pred  = getGaussianNBClassifier(X_train_scaled, X_test_scaled, y_train, y_test)
# Print Reports
getResultReport(y_test,nb_y_pred,model_name)
```

    
    GaussianNB Classifier Accuracy: 0.6169665809768637
    
    GaussianNB Classifier Classification Report:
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
# Print dashboard
getResultDashboard(nb_model,nb_importance_df,nb_y_score,X,y_test,nb_y_pred,model_name)
```


    
![png](output_26_0.png)
    


## GaussianNB Classifier:
### Analysis: 
- #### Formulas:

  - $Accuracy:\; \frac{TP + TN}{TP + TN + FP + FN}\;$
  - $Precision:\; \frac{TP}{TP + FP}\;$
  - $Recall (Sensitivity / TPR):\; \frac{TP}{TP + FN}\;$
  - $Specificity (TNR):\; \frac{TN}{TN + FP}\;$
  - $F1 Score:\; \frac{2 x Precision x Recall}{Precision + Recall}\;$
  - $False Positive Rate (FPR):\; \frac{FP}{FP + TN}\;$


- #### Table:  Confusion Matrix Analysis:

|Class                     |True Positive (TP)|False Positive (FP) |False Negative (FN)|True Negative (TN)  |Accuracy               |Precision |Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score |False Positive Rate (FPR)|
| :---                     | :---             | :---               | :---              | :---              | :---                  | :---     | :---                     |:---             | :---     | :---                    | 
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> |50	              |65	               |22	               |252	               |77.63%	               |43.48% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> |69.44% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |79.50%	       |53.48% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |20.50%                  |
|<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> |5	              |14	               |3	               |367	               |95.63%	               |26.32% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> |62.50% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |96.33%	       |37.04% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> |3.67%                   |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> |70	              |5	               |13	               |301	               |95.37%                 | 93.33% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |84.34% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |98.37%	       |88.61% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |1.63%                   |
|<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span>              |49	              |19	               |94	               |227	               |70.95%	               |72.06% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |34.27% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> |92.28%	       |46.45% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> |7.72%                   |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> |19	              |35	               |10	               |325	               |88.43%	               |35.19% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |65.52% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |90.28%	       |45.78% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |9.72%                   |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span> |12	              |2	               |1	               |374	               |99.23% |85.71% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |99.47%	       |88.89% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |0.53%                   |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> |35	              |9	               |6	               |339	               |96.14%                 |79.55% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |85.37% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |97.41%	       |82.35% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |2.59%                   |

> Based on the confusion matrix results for the Steel Plates Faults dataset, the Gaussian Naive Bayes model performs well for K_Scratch (88.61%), Stains (88.89%), and Z_Scratch (82.35%), all of which have F1-scores above 80%. These results indicate that the model can accurately identify these fault types with relatively few classification errors.
>
> However, the model struggles with Bumps, Dirtiness, Other_Faults, and Pastry, which have lower precision, recall, and F1-scores. Dirtiness shows the weakest performance, while Other_Faults has many missed predictions due to its low recall. Overall, the model works best for clearly distinct fault types and has difficulty classifying faults with similar characteristics.



```python
# Decision Tree Classifier
def getDecisionTreeClassifier(X_train, X_test, y_train, y_test):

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
    ).head(IMPORTANCE_FEATURES)

    return dt_model,importance_df,y_score,dt_model.predict(X_test_scaled)
```


```python
# Initializyng model name use in the reports
model_name="Decision Tree Classifier"
# Training & Predict Model
dt_model,dt_importance_df,dt_y_score,dt_y_pred = getDecisionTreeClassifier(X_train_scaled, X_test_scaled, y_train, y_test)
```


```python
# Print Reports
getResultReport(y_test,dt_y_pred,model_name)
```

    
    Decision Tree Classifier Accuracy: 0.6503856041131105
    
    Decision Tree Classifier Classification Report:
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
# DaSHBOARD
getResultDashboard(dt_model,dt_importance_df,dt_y_score,X,y_test,dt_y_pred,model_name)
```


    
![png](output_31_0.png)
    


## Decision Tree Classifier:
### Analysis: 
- #### Formulas:

  - $Accuracy:\; \frac{TP + TN}{TP + TN + FP + FN}\;$
  - $Precision:\; \frac{TP}{TP + FP}\;$
  - $Recall (Sensitivity / TPR):\; \frac{TP}{TP + FN}\;$
  - $Specificity (TNR):\; \frac{TN}{TN + FP}\;$
  - $F1 Score:\; \frac{2 x Precision x Recall}{Precision + Recall}\;$
  - $False Positive Rate (FPR):\; \frac{FP}{FP + TN}\;$


- #### Table:  Confusion Matrix Analysis:

|Class                     |True Positive (TP)|False Positive (FP) |False Negative (FN)|True Negative (TN)  |Accuracy               |Precision         |Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score|False Positive Rate (FPR)|
| :---                     | :---             | :---               | :---              | :---              | :---                  | :---              | :---                     |:---             | :---    | :---                    | 
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> |51	              |66	               |21	               |251	               |77.63%	               |43.59% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |70.83% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |79.18%	       |53.48% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |20.50% |
|<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> |0	              |0	               |8	               |381	               |97.94%	              |<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">undefined</span> |0.00% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> |100.00%	       |37.04% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> |3.67%   |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> |65	              |0	               |18	               |306	               |95.37%                |100.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |78.31% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |100.00%	       |88.61% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |1.63%                    |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> |88	              |63	               |55	               |183	               |69.67%	              |58.28% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |61.54% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |74.39%	       |46.45% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span>|7.72%                    |
|<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> |0	              |0	               |29	               |360	               |92.54%	              |<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">undefined</span>|0.00% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> |100.00%	       |45.78% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> |9.72%                    |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span>   |12	              |0	               |1	               |376	               |99.74% |100.00%	<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |100.0%  |88.89% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |0.53%                    |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span>|37	              |7	               |4	               |341	               |97.17%|84.09% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |90.24% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |97.99%	       |82.35% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>	|2.59%                    |

> Based on the confusion matrix results for the Steel Plates Faults dataset, both the Decision Tree and Gaussian Naive Bayes models performed well for K_Scratch, Stains, and Z_Scratch, with F1-scores above 80%. However, the Gaussian Naive Bayes model gave more balanced results across all fault classes. The Decision Tree model performed better for some faults but did not correctly identify any Dirtiness or Pastry cases. Overall, Gaussian Naive Bayes was more reliable because it was able to detect all fault types.


```python
# Logistic Regression Classifier
def getLogisticRegressionPreds(X_train, X_test, y_train, y_test):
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
    ).head(IMPORTANCE_FEATURES)

    y_score = pipeline.predict_proba(X_test)
    # Predictions
    return lr_model,importance_df,y_score,pipeline.predict(X_test)
```


```python
model_name="Logistic Regression Classifier"
# Get Predictions 
lr_model,lr_importance_df,lr_y_score,lr_y_pred = getLogisticRegressionPreds(X_train_scaled, X_test_scaled,y_train, y_test)
# Print Reports
getResultReport(y_test,lr_y_pred,model_name)
```

    
    Logistic Regression Classifier Accuracy: 0.7506426735218509
    
    Logistic Regression Classifier Classification Report:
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
# Generate Dashboard
getResultDashboard(lr_model,lr_importance_df,lr_y_score,X,y_test,lr_y_pred,model_name)
```


    
![png](output_35_0.png)
    


## Logistic Regression Classifier:
### Analysis: 
- #### Formulas:

  - $Accuracy:\; \frac{TP + TN}{TP + TN + FP + FN}\;$
  - $Precision:\; \frac{TP}{TP + FP}\;$
  - $Recall (Sensitivity / TPR):\; \frac{TP}{TP + FN}\;$
  - $Specificity (TNR):\; \frac{TN}{TN + FP}\;$
  - $F1 Score:\; \frac{2 x Precision x Recall}{Precision + Recall}\;$
  - $False Positive Rate (FPR):\; \frac{FP}{FP + TN}\;$


- #### Table:  Confusion Matrix Analysis:

|Class                     |True Positive (TP)|False Positive (FP) |False Negative (FN)|True Negative (TN)  |Accuracy               |Precision |Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score|False Positive Rate (FPR)|
| :---                     | :---             | :---               | :---              | :---              | :---                  | :---     | :---                     |:---             | :---    | :---                    | 
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span>                     |44	              |27	               |28	               |290	               |85.86%	               |61.97% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |61.11% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |91.48%	       |61.54% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |8.52%                   |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span>                 |4	              |2	               |4	               |379	               |98.46%	               |66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |50.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |99.48%		   |57.14% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |0.52%                    |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span> |78	              |6	               |5	               |300	               |97.17%                 |92.86% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |93.98% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |98.04%	       |93.41% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |1.96%                    |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> |101	              |39	               |42	               |207	               |79.18%	               |72.14% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |70.63% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |84.15%	       |71.38% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |15.85%                    |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> |18	              |14	               |11	               |346	               |93.57%	               |56.25% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |62.07% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |96.11%	       |59.02% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |3.89%                    |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span>  |12	              |1	               |1	               |375	               | 99.49%                |92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |99.73%		   |92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |0.27%                    |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> |35	              |8	               |6	               |340	               | 96.40%                |81.40% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> | 85.37% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |97.70%	       |83.33% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |2.30%                    |


> Based on the confusion matrix results for the Steel Plates Faults dataset, the Logistic Regression model performed better than both Gaussian Naive Bayes and Decision Tree. It achieved F1-scores above 80% for K_Scratch (93.41%), Stains (92.31%), and Z_Scratch (83.33%), while also showing improved results for Bumps (61.54%), Dirtiness (57.14%), Other_Faults (71.38%), and Pastry (59.02%).
>
> Compared to the Decision Tree, Logistic Regression successfully identified all fault classes, including Dirtiness and Pastry, which the Decision Tree failed to detect. Compared to Gaussian Naive Bayes, Logistic Regression achieved higher precision, recall, and F1-scores for most classes, especially Other_Faults, Dirtiness, and Pastry.
>
> Overall, Logistic Regression was the best-performing model of the three, providing the most balanced and reliable results across all fault types in the dataset.



```python
# RandomForest Classifier
def getRandomForestClassifier(X_train, X_test, y_train, y_test):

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
        n_jobs=-2,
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
    ).head(IMPORTANCE_FEATURES)

    return rf_model,importance_df,y_score,rf_model.predict(X_test)
    
```


```python
# Initializyng model name use in the reports
model_name="Random Forest Classifier"
rf_model,rf_importance_df,rf_y_score,rf_y_pred = getRandomForestClassifier(X_train_scaled, X_test_scaled, y_train, y_test)
# Print Reports
getResultReport(y_test,rf_y_pred,model_name)
```

    
    Random Forest Classifier Accuracy: 0.7455012853470437
    
    Random Forest Classifier Classification Report:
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
# Generate Dashboard
getResultDashboard(rf_model,rf_importance_df,rf_y_score,X,y_test,rf_y_pred,model_name)
```


    
![png](output_39_0.png)
    


## Random Forest Classifier:
### Analysis: 
- #### Formulas:

  - $Accuracy:\; \frac{TP + TN}{TP + TN + FP + FN}\;$
  - $Precision:\; \frac{TP}{TP + FP}\;$
  - $Recall (Sensitivity / TPR):\; \frac{TP}{TP + FN}\;$
  - $Specificity (TNR):\; \frac{TN}{TN + FP}\;$
  - $F1 Score:\; \frac{2 x Precision x Recall}{Precision + Recall}\;$
  - $False Positive Rate (FPR):\; \frac{FP}{FP + TN}\;$


- #### Table:  Confusion Matrix Analysis:

|Class                     |True Positive (TP)|False Positive (FP) |False Negative (FN)|True Negative (TN)  |Accuracy               |Precision |Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score|False Positive Rate (FPR)|
| :---                     | :---             | :---               | :---              | :---              | :---                  | :---     | :---                     |:---             | :---    | :---                   | 
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> |42	             |24	              |30	              |291                |85.60%	              |61.76% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |58.33% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |91.80%	          |60.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>|8.20%                   |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span> |4	             |1                   |4	              |380                |98.71%	              |80.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |50.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |99.74%	          |61.54% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>|0.26%                   |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span>  |75	             |2	                  |8	              |304                |97.43%                 |97.40% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |90.36% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |99.35%	          |93.75% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>|0.65%                   |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span> |114               |63                  |29	              |183                |76.35%	              |64.41% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |79.72% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |74.39%	          |71.25% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>|25.61%                  |
|<span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span>                    |8	             |3	                  |21	              |357                |93.83%	              |72.73% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>|27.59% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span> |99.17%	          |40.00% <span style="background-color: #ffcccc; color: #990000; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Low</span>|0.83%                   |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span>                    |12	             |1	                  |1	              |375                |99.49%                 | 92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |99.73%	          |92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>|0.27%                   |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> |35	             |3	                  |6	              |345                |97.69%                 |92.11% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |85.37% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |99.14%	          |88.61% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>|0.86%                   |


> Based on the confusion matrix results for the Steel Plates Faults dataset, the Random Forest model performed well for K_Scratch (93.75%), Stains (92.31%), and Z_Scratch (88.61%), with F1-scores above 80%.
>
> Compared to Decision Tree, Random Forest was better because it correctly identified Dirtiness (61.54% F1-score), while Decision Tree failed to detect any Dirtiness cases. Compared to Gaussian Naive Bayes, Random Forest achieved higher F1-scores for Dirtiness (61.54% vs. 37.04%), Other_Faults (71.25% vs. 46.45%), and Z_Scratch (88.61% vs. 82.35%).
>
> Compared to Logistic Regression, Random Forest performed slightly better for Dirtiness (61.54% vs. 57.14%), K_Scratch (93.75% vs. 93.41%), and Z_Scratch (88.61% vs. 83.33%). However, Logistic Regression performed much better for Pastry (59.02% vs. 40.00%) and slightly better for Other_Faults (71.38% vs. 71.25%).
>
> Overall, Logistic Regression and Random Forest were the strongest models. Logistic Regression provided the most balanced results across all fault classes, while Random Forest achieved the highest scores for some classes but struggled with Pastry. Gaussian Naive Bayes performed moderately well, and Decision Tree was the weakest because it failed to identify Dirtiness and Pastry.



```python
# XGBClassifier
def getXGBClassifier(X_train, X_test, y_train, y_test):

    xgb = XGBClassifier(
        n_estimators=2000,          # Set high; early stopping will find the optimal count
        learning_rate=0.05,         # Lower learning rate works best with early stopping
        max_depth=5,                # Controls tree complexity (3 to 8 is typical)
        subsample=0.8,              # Row subsampling to prevent overfitting
        colsample_bytree=0.8,       # Feature subsampling per tree
        reg_alpha=0.1,              # L1 regularization (Lasso) - drives weak feature weights to 0
        reg_lambda=1.0,             # L2 regularization (Ridge) - smooths leaf weights
        gamma=0.1,                  # Minimum loss reduction required to make a split
        # min_child_weight=1,       # Minimum sum of instance weight needed in a child
        num_class=7,                # Replace with your number of classes
        eval_metric="mlogloss",     # Metric to monitor ('auc', 'mlogloss', 'error', etc.)
        early_stopping_rounds=5,    # Stop if validation metric doesn't improve for 50 rounds
        # booster='gbtree',
        random_state=RANDOM_STATE
    )

    xgb.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=100                  # Print metrics every 50 rounds (use False to silence)
        )
    
    # Calculate prediction probabilistic 
    y_score = xgb.predict_proba(X_test)

     # Calculate permutation importance on the test set
    result = permutation_importance(
        xgb, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, scoring="accuracy"
    )

    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': result.importances_mean
    }).sort_values(
        by='Importance',
        ascending=False
    ).head(IMPORTANCE_FEATURES)
    
    return xgb,importance_df,y_score,xgb.predict(X_test)
```


```python
# Initializyng model name use in the reports
model_name="XG Boost Classifier"
xgb_model,xgb_importance_df,xgb_y_score,xg_y_pred  = getXGBClassifier(X_train, X_test, y_train, y_test)

print(f"Checking type: {type(xgb_model).__name__=='XGBClassifier'}")

# xgb_importance_df.head(2)

print(xgb_y_score)

# Print Reports
getResultReport(y_test,xg_y_pred,model_name)
```

    [0]	validation_0-mlogloss:1.59239	validation_1-mlogloss:1.56143
    [100]	validation_0-mlogloss:0.26345	validation_1-mlogloss:0.50711
    [156]	validation_0-mlogloss:0.16500	validation_1-mlogloss:0.48156
    Checking type: True
    [[6.4189070e-01 1.1959973e-03 5.0949496e-03 ... 6.9453861e-03
      1.2954589e-03 5.4649203e-03]
     [8.7255919e-03 9.8634651e-04 2.5882728e-03 ... 5.6955717e-03
      4.3505162e-04 2.6888035e-03]
     [2.4509278e-01 3.4050604e-03 8.5847648e-03 ... 8.1475891e-02
      2.0931475e-03 6.2308013e-03]
     ...
     [9.3117665e-04 1.5004327e-04 9.9341714e-01 ... 2.7951848e-04
      1.3997246e-04 1.0112773e-03]
     [1.5847818e-03 1.7663500e-04 9.8902857e-01 ... 4.5840151e-04
      2.1220572e-04 1.0001821e-03]
     [2.6467575e-02 1.6510040e-02 1.4514072e-02 ... 3.8063273e-01
      3.0076336e-03 5.2375846e-02]]
    
    XG Boost Classifier Accuracy: 0.8020565552699229
    
    XG Boost Classifier Classification Report:
                  precision    recall  f1-score   support
    
           Bumps       0.64      0.68      0.66        72
       Dirtiness       0.75      0.75      0.75         8
       K_Scratch       0.95      0.95      0.95        83
    Other_Faults       0.76      0.76      0.76       143
          Pastry       0.67      0.62      0.64        29
          Stains       1.00      0.92      0.96        13
       Z_Scratch       1.00      0.95      0.97        41
    
        accuracy                           0.80       389
       macro avg       0.82      0.81      0.81       389
    weighted avg       0.80      0.80      0.80       389
    



```python
# plot_xgb_results(xgb_model)
```


```python
# Generate Dashboard
getResultDashboard(xgb_model,xgb_importance_df,xgb_y_score,X_train,y_test,xg_y_pred,model_name)
```

    Best iteration: 151
    Best validation score: 0.4813



    
![png](output_44_1.png)
    


## XGB Classifier:
### Analysis: 
- #### Formulas:

  - $Accuracy:\; \frac{TP + TN}{TP + TN + FP + FN}\;$
  - $Precision:\; \frac{TP}{TP + FP}\;$
  - $Recall (Sensitivity / TPR):\; \frac{TP}{TP + FN}\;$
  - $Specificity (TNR):\; \frac{TN}{TN + FP}\;$
  - $F1 Score:\; \frac{2 x Precision x Recall}{Precision + Recall}\;$
  - $False Positive Rate (FPR):\; \frac{FP}{FP + TN}\;$


- #### Table:  Confusion Matrix Analysis:

|Class                     |True Positive (TP)|False Positive (FP) |False Negative (FN)|True Negative (TN)  |Accuracy               |Precision |Recall (Sensitivity / TPR)|Specificity (TNR)|F1 Score|False Positive Rate (FPR)|
| :---                     | :---             | :---               | :---              | :---              | :---                  | :---     | :---                     |:---                | :---    | :---                   | 
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Bumps</span> |49	              |27	               |23	               |290                |87.15%	               |64.47% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>|68.06% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>|91.48%	          |66.22% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>|8.52%                   |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Dirtiness</span>  |6	              |2                   |2	               |379                |98.97%	               |75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |99.48%	          |75.00% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>|0.52%                   |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">K_Scratch</span>  |79	              |4	               |4	               |302                |97.94%                 |95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |98.69%	          |95.18% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>|1.31%                   |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Other_Faults</span>     |109               |35                  |34	               |211                |82.26%	               |75.69% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span> |76.22% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>|85.77%	          |75.96% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>|14.23%                  |
|<span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Pastry</span> |18       |9      |11	     |351     |94.86%	|66.67% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>|62.07% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>|97.50%	|64.29% <span style="background-color: #fff3cd; color: #856404; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Medium</span>|2.50%  |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Stains</span>|12	              |0	               |1	               |376                | 99.74%                |100.00%	<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |92.31% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |100.00%	          |96.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>|0.00%                   |
|<span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">Z_Scratch</span> |39	              |0	               |2	               |348                | 99.49%                |100.00% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span> |95.12% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>|100.00%	          |97.50% <span style="background-color: #d4edda; color: #155724; padding: 2px 8px; border-radius: 10px; font-weight: bold;">High</span>|0.00%                   |


> Based on the confusion matrix results for the Steel Plates Faults dataset, the XGBoost (XGB) Classifier was the best-performing model overall. It achieved the highest F1-scores for K_Scratch (95.18%), Stains (96.00%), Z_Scratch (97.50%), Dirtiness (75.00%), Other_Faults (75.96%), Pastry (64.29%), and Bumps (66.22%).
>
> Compared to Gaussian Naive Bayes, XGBoost produced much higher F1-scores for all fault classes, especially Dirtiness (75.00% vs. 37.04%), Other_Faults (75.96% vs. 46.45%), and Pastry (64.29% vs. 45.78%). Compared to the Decision Tree, XGBoost correctly identified all fault classes and greatly improved the results for Dirtiness and Pastry, which the Decision Tree struggled to detect.
>
> Compared to Random Forest, XGBoost achieved higher F1-scores for Bumps (66.22% vs. 60.00%), Dirtiness (75.00% vs. 61.54%), Other_Faults (75.96% vs. 71.25%), Pastry (64.29% vs. 40.00%), Stains (96.00% vs. 92.31%), and Z_Scratch (97.50% vs. 88.61%). Compared to Logistic Regression, XGBoost also performed better across all classes, including Dirtiness (75.00% vs. 57.14%), Other_Faults (75.96% vs. 71.38%), Pastry (64.29% vs. 59.02%), and Z_Scratch (97.50% vs. 83.33%).
>
> Overall, XGBoost was the strongest model, providing the highest and most balanced performance across all fault classes. It was followed by Logistic Regression and Random Forest, while Gaussian Naive Bayes and Decision Tree showed weaker overall performance.



```python

```
