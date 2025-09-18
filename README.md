# Bank Loan Granting Prediction

## Repository Outline
1. `README.md` - General overview of the project   
2. `notebook.ipynb` - Notebook containing data processing, feature engineering, model training, and model evaluation with Python.  
3. `notebook_inference.ipynb` - Notebook for testing new data on the trained model.  
4. `file.csv` - Raw dataset obtained from kaggle.com  
5. `model deployment file` - Python file for model deployment
6. `model_deployment_url.txt` - model deployment url  

## Problem Background
Banks are currently facing intense competition in acquiring new customers for their financial products. On the other hand, there is a clear challenge: potential customers are highly diverse. If promotions are carried out in a generic way, several negative impacts may occur, such as:  
* excessive allocation of resources that may not be well-targeted,  
* customers who do not need the product may consider the promotion as spam.  

Considering that **Personalized Banking** is the future trend in the banking industry, banks need a predictive machine learning model that can help predict whether a customer should be granted credit or not. This will help business units implement more effective Personalized Banking. The model is also expected to provide insights into which factors play an important role in its decision-making process.  

## Project Output
A machine learning model and a deployment URL on **huggingface.co**  

## Data
- Dataset used: `Bank_Loan_Granting.csv`, obtained from kaggle.com  
- Contains 5000 rows and 14 columns  
- 0 Missing Values  
- 9 categorical features: ZIP Code, Family, CCAvg, Education, Personal Loan, Securities Account, CD Account, Online, and Credit Card  
- 5 numerical features: ID, Age, Experience, Income, Mortgage  

## Method
**Supervised Classification Machine Learning**  
List of Algorithms:  
- KNN Classifier  
- SVM Classifier  
- Decision Tree Classifier  
- Random Forest Classifier  
- XGBoost Classifier  

## Stacks
```
pandas
numpy
scipy.stats → statistical tests & correlation (Pearson, etc.).
statsmodels → calculate VIF for multicollinearity.
seaborn → statistical visualization (countplot, scatterplot, etc.).
matplotlib → basic plotting & chart customization.

Feature Engineering & Preprocessing:

sklearn.preprocessing:
RobustScaler → scaling
OneHotEncoder → encoding categorical variables.
feature_engine.outliers.Winsorizer → handling outliers.
sklearn.impute.SimpleImputer → imputing missing values.

sklearn.model_selection:
train_test_split → split train/test data.
cross_val_score, RandomizedSearchCV → evaluation & tuning.
sklearn.compose.ColumnTransformer → transform different column types.
sklearn.pipeline.Pipeline → preprocessing pipeline.
imblearn.over_sampling.SMOTENC → oversampling imbalanced data.
imblearn.pipeline.ImbPipeline → pipeline with imbalance handling support.

Machine Learning Models:
KNeighborsClassifier → KNN algorithm.
SVC → Support Vector Classifier.
DecisionTreeClassifier → decision tree.
RandomForestClassifier → ensemble bagging.
XGBClassifier → gradient boosting (XGBoost).

Model Evaluation:
classification_report → precision, recall, f1-score.
confusion_matrix → prediction evaluation.

Saving & Deployment:
pickle
```

## Reference
Model Deployment:

https://huggingface.co/spaces/emiliobagus/bank-data-approval-rmt45

---