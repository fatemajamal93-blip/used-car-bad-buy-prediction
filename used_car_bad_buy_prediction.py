"""Used-Car Auction "Bad Buy" Prediction
StackFuel Data Science capstone project (exported from used_car_bad_buy_prediction.ipynb).
Run from the repository root so the data/ paths resolve.
"""


# ======================================================================
# Abschlussprojekt: Gebrauchtwagenkäufe
# Modul 3 | Kapitel 4 | Notebook 1
# 
# Du hast in den letzten Kapiteln und Modulen zahlreiche Data-Science-Methoden kennengelernt. Nachdem du im Übungsprojekt eine Regression auf Daten mit relativ wenigen Features durchgeführt hast, kannst du dich nun im Abschlussprojekt der Klassifizierung widmen. Dazu erhältst du ein Datenset, welches Gebrauchtwagenkäufe und unausgeglichene Zielkategorien beinhaltet.
# 
# ***
# Am Ende der Übung hast du:
# * Daten eingelesen und bereinigt,
# * Feature Engineering betrieben,
# * ein Modell an die Daten angepasst,
# * die einzelnen Schritte zu einer Datenpipeline kombiniert,
# * dein Modell interpretiert.
# ***
# ======================================================================

# ======================================================================
# Preparation
# ======================================================================

# ======================================================================
# Define Metric
# ======================================================================

# ======================================================================
# Gather Data
# ======================================================================

# In[11]:
# import modules 
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

# In[12]:
# read data
df = pd.read_csv('data/data_train.csv')
df_copy= df.copy()

#check head
df.head()

# ======================================================================
# EDA
# ======================================================================

# ======================================================================
# Understand Data
# ======================================================================

# In[16]:
# Convert 'PurchDate' column to datetime
df.loc[:,'PurchDate'] = pd.to_datetime(df.loc[:, 'PurchDate'], unit='s')
df['PurchYear'] = df['PurchDate'].dt.year.astype('int')
df['PurchMonth'] = df['PurchDate'].dt.month.astype('category')

# Drop original date column
df = df.drop(columns=['PurchDate'])

display(df.head())
print(df.shape)

#check describe
display(df.describe())

# In[17]:
# Der Anteil der Montagsautos (IsBadBuy = 1) beträgt ca. 12,35 %
# Einige Merkmale enthalten fehlende Werte
# Mehrere MMR-Preisvariablen enthalten Nullwerte


#check for datatypes
df.dtypes
df.info()

# In[18]:
# Convert object columns to category

cat_cols = df.select_dtypes(include='object')
for col in cat_cols:
    df.loc[:,col]= df.loc[:,col].astype('category')
df.loc[:,'BYRNO']= df.loc[:,'BYRNO'].astype('category')
df.loc[:,'IsOnlineSale']= df.loc[:,'IsOnlineSale'].astype('category')
df.loc[:,'WheelTypeID']= df.loc[:,'WheelTypeID'].astype('category')

df.dtypes

# In[19]:
#check nans, size, duplicates
print('duplicated: ',df.duplicated().sum(), '\n')
print('is NaN:','\n', df.isna().sum().sort_values(ascending=False),'\n')
print('Ratio: ', '\n', df.isna().mean().sort_values(ascending=False))

# In[20]:
# Drop columns with a very high of missing values
df = df.drop('PRIMEUNIT', axis=1)
df = df.drop('AUCGUART', axis=1)

fig,ax= plt.subplots(figsize = (16,12))
sns.heatmap(df.corr(),ax=ax,annot= True)
ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha='right');

# In[21]:
# dropping redundant attributes ('VehYear','VehicleAge') 
#Die Korrelationsmatrix zeigt eine sehr starke negative Korrelation zwischen VehYear und VehicleAge 
df = df.drop('VehYear', axis=1)

#Zwischen den verschiedenen MMR-Preismerkmalen bestehen ebenfalls sehr starke positive Korrelationen, 
#   auch mit(VehBCost) mit einem Korrelationskoeffizienten von mindestens 0,74 miteinander
#Die Korrelationen der numerischen Merkmale mit der Zielvariable IsBadBuy sind insgesamt schwach. 
#Die stärksten linearen Zusammenhänge zeigen VehicleAge und VehYear .

# In[22]:
# Check number of unique values in categorical features
for col in df.select_dtypes('category').columns:
   print(col,': ' ,df.loc[:,col].nunique())

# In[23]:
# Check distribution of numerical features
num_cols = [
    'VehicleAge',
    'VehOdo',
    'MMRAcquisitionAuctionAveragePrice',
    'MMRAcquisitionAuctionCleanPrice',
    'MMRAcquisitionRetailAveragePrice',
    'MMRAcquisitonRetailCleanPrice',
    'MMRCurrentAuctionAveragePrice',
    'MMRCurrentAuctionCleanPrice',
    'MMRCurrentRetailAveragePrice',
    'MMRCurrentRetailCleanPrice',
    'VehBCost',
    'WarrantyCost']

df[num_cols].hist(
    bins=30,
    figsize=(15, 10),
)

plt.suptitle('Verteilung numerischer Merkmale')
plt.tight_layout()

# In[24]:
#check if outliers are realistic
for col in num_cols:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x='IsBadBuy', y=col, ax=ax)
    ax.set_title(f'{col} by IsBadBuy')
    plt.show()

# In[25]:
# Fahrzeuge mit IsBadBuy = 1 weisen ein höheres Fahrzeugalter und eine höhere Laufleistung auf.
# Die MMR sowie VehBCost zeigen bei schlechten Käufen niedrigere Medianwerte, 
#     die Werte der beiden Zielklassen überschneiden sich deutlich
# Bei mehreren Preismerkmalen sind zahlreiche Ausreißer erkennbar, insbesondere im oberen Wertebereich.
# Die Verteilungen von WarrantyCost sind ähnlich, 
#    wobei bei schlechten Käufen ein leicht höherer Median zu erkennen ist.

# In[26]:
# Check distribution of categorical features 
cat_cols = [
    'Auction',
    'Make',
    'Trim',
    'Color',
    'Transmission',
    'WheelType',
    'Nationality',
    'Size',
    'TopThreeAmericanName',
    'VNST',
    'IsOnlineSale'
]

for col in cat_cols:
    # calculate bad buy rate for all categories
    bad_buy_rate = (
        df.groupby(col)['IsBadBuy'].mean() * 100
    )

    plt.figure(figsize=(12, 6))
    sns.barplot(
        x=bad_buy_rate.index,
        y=bad_buy_rate.values
    )

    plt.title(f'Bad Buy Rate by {col}')
    plt.xlabel(col)
    plt.ylabel('Bad Buy Rate (%)')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# In[27]:
# Die Bad-Buy-Rate unterscheidet sich zwischen verschiedenen Kategorien.
# Besonders bei Auction, Make, Size und VNST sind Unterschiede zu erkennen. 
#   Beispielsweise weist die Auktionsplattform ADESA eine höhere Bad-Buy-Rate auf als MANHEIM.
# Bei Trim treten teilweise sehr hohe Bad-Buy-Raten auf. 
# Bei Transmission wurden unterschiedliche Schreibweisen derselben Kategorie festgestellt (MANUAL und Manual). 
#    diese sollten bei der Datenbereinigung vereinheitlicht werden.
# Die Unterschiede bei Nationality und IsOnlineSale sind vergleichsweise gering.

# ======================================================================
# Train-Test-Split
# 
# In diesem Projekt brauchst du sowohl die Trainings- als auch die Test- und Zieldaten. 
# 
# Die Testdaten haben wir nicht vorgegeben. Deshalb empfehlen wir dir an dieser Stelle, die Daten in ein Trainings- und Testset zu teilen und mit dem Trainingsset so zu arbeiten, als wären dies alle Daten, die du zur Verfügung hast. Wenn du dein Modell dann fertig gebaut hast, kannst du mit dem Testset simulieren, was passiert, wenn neue Daten in deine Datenpipeline hereinkommen, also beispielsweise neue Autos auf Auktionsplattformen angeboten werden.
# 
# Denke immer daran: **Always fit on Train Set only!** Das gilt inbesondere auch für die Datenbereinigung und das *Feature Engineering*. Im Idealfal fasst du dein Testset nur einmal an, und zwar, wenn du ein für dich optimales Modell gebaut und evaluiert hast und wissen möchtest, wie gut es auf ungesehenen Daten performt. Stell dir einfach vor, du hättest das Testset gar nicht vorliegen.
# 
# Nutze `train_test_split` aus dem Submodul `sklearn.model_selection`, um die Daten in Test- und Trainingsset aufzuteilen. Übergebe die folgenden Parameter: `random_state=42` und `test_size=0.1`, damit du deine Vorhersagen später mit unserem Modell vergleichen kannst und eine erste Einschätzung erhältst. Speichere zusätzlich `features_test` als *features_test.csv* ab.
# ======================================================================

# In[30]:
# perform train-test-split
from sklearn.model_selection import train_test_split 

df_train  = pd.read_csv('data/data_train.csv')
features = df_train.drop('IsBadBuy', axis = 1)
target = df_train.loc[:,'IsBadBuy']
features_train, features_test, target_train, target_test = train_test_split(
    features, target, test_size=0.1, random_state=42)

# In[31]:
# save features_test as 'data/features_test.csv'
features_test.to_csv('data/features_test.csv')

# In[32]:
print(features_train.shape)
print(features_test.shape)

# ======================================================================
# Data Preparation
# ======================================================================

# ======================================================================
# Datatype Transformation
# ======================================================================

# In[37]:
features_train.dtypes

def cleaning(df):
    """
    Clean data and convert datatypes.
    
    Args:
        df (pd.DataFrame): Raw DataFrame.

    Returns:
        pd.DataFrame: Cleaned DataFrame with adjusted data types
        and unnecessary columns removed.
    """
    df = df.copy()

    # Convert PurchDate to datetime
    df['PurchDate'] = pd.to_datetime(df['PurchDate'], unit='s')
    df['PurchYear'] = df['PurchDate'].dt.year.astype('int')
    df['PurchMonth'] = df['PurchDate'].dt.month.astype('category')

    # Drop original date column
    df = df.drop(columns=['PurchDate'])
    
    
    # Convert object columns to category
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].astype('category')

    # Convert categorical IDs
    df['IsOnlineSale'] = df['IsOnlineSale'].astype('category')
    df['BYRNO'] = df['BYRNO'].astype('category')

    # Drop unnecessary and redundant features
    
    # VehYear: Starke Korrelation mit VehicleAge 
    # WheelTypeID: Redundante Information zu WheelType.
    # VNZIP1: Postleitzahl mit vielen unterschiedlichen Werten
    # Model: Sehr hohe Anzahl unterschiedlicher Kategorien 
    # SubModel: Sehr hohe Anzahl unterschiedlicher Kategorien
    #           und aufwendige Datenaufbereitung
    # PRIMEUNIT: Sehr hoher Anteil fehlender Werte, die nicht ersetzt werden kann (ca. 95 %) 
    # AUCGUART: Sehr hoher Anteil fehlender Werte,die nicht ersetzt werden kann (ca. 95 %).

    df = df.drop(columns=[
        'VehYear',
        'WheelTypeID',
        'VNZIP1',
        'Model',
        'SubModel',
        'PRIMEUNIT',
        'AUCGUART'
    ])
    
    # Standardize transmission values
    df['Transmission'] = df['Transmission'].replace('Manual', 'MANUAL')
    # Binary encoding for Transmission
    df.loc[:, 'Transmission'] = df.loc[:, 'Transmission'].replace({'AUTO':0, 'MANUAL':1})


    return df

# In[38]:
features_train_clean = cleaning(features_train)
print(features_train_clean.shape)
display(features_train_clean.dtypes)
display(features_train_clean.isna().sum().sort_values(ascending=False))

# ======================================================================
# Data Imputation
# ======================================================================

# In[41]:
# Calculate imputation values from training data only
impute_values = {}
for col in features_train_clean.select_dtypes('number'):
    impute_values[col] = features_train_clean[col].median()

for col in features_train_clean.select_dtypes('category'):
    impute_values[col] = features_train_clean[col].mode()[0]
    
    
def impute(df):
    """
    Imputes missing values in a DataFrame.

    Args:
        df (pd.DataFrame): Input dataset.

    Returns:
        pd.DataFrame: Imputed dataset.
    """
    df = df.copy()

    # Numerical columns: median (the middle value of sorted data)
    for col in df.select_dtypes('number'):
        df[col] = df[col].fillna(impute_values[col])

    # Categorical columns: mode (the most frequently occurring value)
    for col in df.select_dtypes('category'):
        df[col] = df[col].fillna(impute_values[col])

    return df


# Apply imputation to training data
features_train_prep = impute(features_train_clean)

# Check missing values
features_train_prep.isna().sum().sort_values(ascending=False)

# ======================================================================
# Deal with outliers
# ======================================================================

# In[44]:
features_train_prep.select_dtypes('number').agg(['min', 'max']).T

# In[45]:
# Anhand der Minimal- und Maximalwerte wurden keine eindeutig unmöglichen Werte gefunden.
# VehBCost = 1 kann ein symbolischer Kaufpreis für ein defektes Auto sein.
# Nullwerte in den MMR-Features könnten auf fehlende Preisinformationen hinweisen.
# Daher werden in diesem Schritt keine Zeilen entfernt.


# Count zero values in MMR columns
mmr_cols = ['MMRAcquisitionAuctionAveragePrice',
                          'MMRAcquisitionAuctionCleanPrice',
                          'MMRAcquisitionRetailAveragePrice',
                          'MMRAcquisitonRetailCleanPrice',
                          'MMRCurrentAuctionAveragePrice',
                          'MMRCurrentAuctionCleanPrice',
                          'MMRCurrentRetailAveragePrice',
                          'MMRCurrentRetailCleanPrice']


# Check cars with zero MMR values
print((features_train_prep[mmr_cols] == 0).sum())
zero_mmr = (features_train_prep[mmr_cols] == 0).any(axis=1)

features_train_prep.loc[zero_mmr, ['VehBCost'] + mmr_cols].head(10)

# In[46]:
# Es wurden keine eindeutig unmöglichen Werte gefunden.
# Ein Kaufpreis von 1 $ kann auf ein defektes Auto hinweisen.
# Einige MMR-Preise sind 0 oder 1, was auf fehlende Werte hindeuten könnte.
# Da die Bedeutung dieser Werte unklar ist, werden sie beibehalten.

# ِ Außersem die Boxplots aus der EDA zeigen Ausreißer in mehreren numerischen Features, insbesondere bei MMR-Preisen, VehBCost, VehOdo und WarrantyCost.
# Diese Werte sind nicht unbedingt fehlerhaft und könnten wichtige Informationen für die Vorhersage von IsBadBuy enthalten.
# Es werden keine Trainingsdaten aufgrund von Ausreißern gelöscht.

# ======================================================================
# Resample
# ======================================================================

# In[53]:
# Die Zielklassen sind stark unausgeglichen (ca. 12 % Bad Buys).
# Verschiedene Resampling-Methoden sowie class_weight
# werden auf Basis des Baseline-Modells verglichen.
# Das Resampling wird daher zunächst zurückgestellt.

# ======================================================================
# Modeling
# ======================================================================

# ======================================================================
# Build a simple Baselinemodel
# ======================================================================

# In[58]:
# define num_cols and cat_cols
num_cols = features_train_clean.select_dtypes(include='number').columns.tolist()
cat_cols = features_train_clean.select_dtypes(include='category').columns.tolist()
print("Numerical features:", num_cols)
print("Categorical features:", cat_cols)

# In[59]:
# instantiate model
from sklearn.linear_model import LogisticRegression

# Instantiate baseline model
model_lr = LogisticRegression(max_iter=1000,
                              class_weight='balanced',
                              random_state=42)

# In[60]:
# build pipeline
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Imputation und Skalierung für numerische Features
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())])

# Imputation mit Modus und One-Hot-Encoding
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('OHE', OneHotEncoder(handle_unknown='ignore'))])

# Vorverarbeitung aller Features
std_ohe = ColumnTransformer([
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols)])

# Pipeline mit logistischer Regression
pipe_lr = Pipeline([
    ('preprocessor', std_ohe),
    ('model_lr', model_lr)])

# In[61]:
# fit pipeline on cleaned (and filtered) training set
pipe_lr.fit(features_train_clean, target_train)

# In[62]:
# predict and evaluate on test set
# Das Testset bleibt für die abschließende Evaluation des finalen Modells unberührt.
from sklearn.model_selection import cross_val_score

# Die Evaluation des Baseline-Modells wurde mittels Cross-Validation auf den Trainingsdaten durchgeführt
for metric in ['precision', 'recall', 'f1']:
    cv_results = cross_val_score(pipe_lr,
                                features_train_clean,
                                target_train,
                                cv=5,
                                scoring= metric,
                                n_jobs= -1)

    # Calculate mean scores
    print(metric,': ' ,cv_results.mean())

# In[63]:
# Die Imputation erfolgt nun innerhalb der Pipeline.
# Das Baseline-Modell erreicht einen Recall von 63,2 %, (Von 100 tatsächlichen Bad Buys 
#    erkennt das Modell etwa 63 richtig)
# eine Precision von 20,1 % (Von 100 als Bad Buy vorhergesagten Autos sind nur etwa 20 
#     tatsächlich Bad Buys.)
# und einen F1-Score von 30,5 % (zeigt das Verhältnis zwischen Precision und Recall.)
# Das Modell erkennt einen Teil der schlechten Käufe, erzeugt jedoch viele Fehlalarme.

# In[64]:
#Compare Resampling Methods
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

oversampler = RandomOverSampler(random_state=42)
undersampler = RandomUnderSampler(random_state=42)

samplers = [
    ('oversampling', oversampler),
    ('undersampling', undersampler),
    ('no_resampling', 'passthrough')]

for name, sampler in samplers:

    pipe_resampling = ImbPipeline([
        ('preprocessor', std_ohe),
        ('sampler', sampler),
        ('model', LogisticRegression(
            max_iter=1000,
            random_state=42))])

    print(name)

    for metric in ['precision', 'recall', 'f1']:
        cv_results = cross_val_score(
                    pipe_resampling,
                    features_train_clean,
                    target_train,
                    cv=5,
                    scoring=metric)

        print((metric,': ' ,cv_results.mean()))

# In[65]:
# Oversampling und Undersampling liefern ähnliche Ergebnisse wie das Baseline-Modell mit class_weight='balanced'.
# class_weight='balanced' den besten F1-Score (30,48 %) erzielt.
# Ohne Resampling ist der Recall sehr niedrig (1,06 %), da die Minderheitsklasse kaum erkannt wird. 
# Daher wird class_weight='balanced' vorerst beibehalten.

# ======================================================================
# Feature Engineering
# ======================================================================

# In[69]:
print(features_train_clean[cat_cols].nunique().sort_values(ascending=False))

# In[70]:
# Besonders Trim erzeugen viele zusätzliche Spalten.
# Eine mögliche Reduktion dieser Features wird untersucht.
# Exclude high-cardinality features
# Kategoriale Features ohne Trim
cat_cols_new = [col for col in cat_cols if col != 'Trim']

# Vorverarbeitung ohne Trim
preprocessor_new = ColumnTransformer([
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols_new)
])

# Logistic Regression ohne Trim
pipe_lr_new = Pipeline([
    ('preprocessor', preprocessor_new),
    ('model_lr', model_lr)
])

# Modell bewerten
for metric in ['precision', 'recall', 'f1']:
    cv_results = cross_val_score(
        pipe_lr_new,
        features_train_clean,
        target_train,
        cv=5,
        scoring=metric
    )

    print(metric, ':', cv_results.mean())

# In[71]:
# Der Ausschluss von Trim verbessert den Recall und den F1-Score geringfügig.
# Die Precision sinkt dabei leicht.
# Daher wird vorerst das Modell ohne Trim bevorzugt.

# In[73]:
def engineer_features(df):
    """
    Create new features from vehicle age, mileage and MMR prices.

    Args:
        df (pd.DataFrame): Input DataFrame.

    Returns:
        pd.DataFrame: DataFrame with new features.
    """
    df = df.copy()

    # Ungefähre jährliche Fahrleistung (Division durch Null vermeiden)
    df['MileagePerYear'] = df['VehOdo'] / (df['VehicleAge'] + 1)

    # Durchschnittlicher MMR-Preis
    mmr_cols = ['MMRAcquisitionAuctionAveragePrice',
                'MMRAcquisitionAuctionCleanPrice',
                'MMRAcquisitionRetailAveragePrice',
                'MMRAcquisitonRetailCleanPrice',
                'MMRCurrentAuctionAveragePrice',
                'MMRCurrentAuctionCleanPrice',
                'MMRCurrentRetailAveragePrice',
                'MMRCurrentRetailCleanPrice']
    df['AvgPrice'] = df[mmr_cols].mean(axis=1)
    
    # Differenz zwischen Kaufpreis und durchschnittlichem MMR-Preis
    df['PriceDifference'] = df['VehBCost'] - df['AvgPrice']
    return df

features_train_new = engineer_features(features_train_clean)

print(features_train_new.shape)
features_train_new[['MileagePerYear', 'AvgPrice', 'PriceDifference']].describe()

# ======================================================================
# Data Scaling
# ======================================================================

# In[77]:
# Im Baseline-Modell wurde StandardScaler bereits verwendet.
# Nach dem Feature Engineering wurden drei neue Features hinzugefügt: MileagePerYear, AvgPrice und PriceDifference.
# Diese werden nun ebenfalls skaliert, anschließend wird die Modellleistung mit der Baseline verglichen.

# Update numerical columns
num_cols_new = features_train_new.select_dtypes(include='number').columns.tolist()

# Vorverarbeitung mit neuen Features und ohne Trim
std_ohe_new = ColumnTransformer([
    ('num', num_pipeline, num_cols_new),
    ('cat', cat_pipeline, cat_cols_new)])

# Pipeline mit Logistic Regression
pipe_lr_new_features = Pipeline([
    ('preprocessor', std_ohe_new),
    ('model_lr', model_lr)])


# Evaluate model after Feature Engineering
for metric in ['precision', 'recall', 'f1']:
    cv_results = cross_val_score(
        pipe_lr_new_features,
        features_train_new,
        target_train,
        cv=5,
        scoring=metric)

    print(metric,': ', cv_results.mean())

# In[78]:
# Durch das Feature Engineering steigt der Recall leicht an.
# Precision und F1-Score verschlechtern sich jedoch geringfügig.
# Das Modell ohne Trim und ohne zusätzliche Features erzielt, den höchsten F1-Score und 
#   wird vorerst bevorzugt.

# ======================================================================
# Dimensionality Reduction
# ======================================================================

# In[81]:
from sklearn.decomposition import PCA

mmr_cols = ['MMRAcquisitionAuctionAveragePrice',
                'MMRAcquisitionAuctionCleanPrice',
                'MMRAcquisitionRetailAveragePrice',
                'MMRAcquisitonRetailCleanPrice',
                'MMRCurrentAuctionAveragePrice',
                'MMRCurrentAuctionCleanPrice',
                'MMRCurrentRetailAveragePrice',
                'MMRCurrentRetailCleanPrice']
# Fehlende Werte ersetzen und MMR-Features skalieren
mmr_imputed = SimpleImputer(strategy='median').fit_transform(
    features_train_clean[mmr_cols])

mmr_scaled = StandardScaler().fit_transform(mmr_imputed)

# Apply PCA
pca = PCA(n_components=0.95)
pca.fit(mmr_scaled)

print("Number of components:", pca.n_components_)
print("Explained variance:", pca.explained_variance_ratio_.sum())

# In[82]:
# Die acht stark korrelierten MMR-Features können mit PCA
# auf zwei Hauptkomponenten reduziert werden.
# Dabei bleiben 95,75 % der Varianz erhalten.
# Der Einfluss auf die Modellleistung wird anschließend getestet.


# Numerical columns without MMR features
num_cols_other = [col for col in num_cols if col not in mmr_cols]

# Imputation, Skalierung und PCA für die MMR-Features
mmr_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=0.95))])

# Vorverarbeitung der verschiedenen Feature-Gruppen
pca_col_transformer = ColumnTransformer([
    ('PCA_MMR', mmr_pipeline, mmr_cols),
    ('num', num_pipeline, num_cols_other),
    ('cat', cat_pipeline, cat_cols_new)])

# Pipeline mit PCA und logistischer Regression
pipe_lr_pca = Pipeline([
    ('preprocessor', pca_col_transformer),
    ('model_lr', model_lr)
])

# Modell mit PCA durch Cross-Validation bewerten
for metric in ['precision', 'recall', 'f1']:
    scores = cross_val_score(
        pipe_lr_pca,
        features_train_clean,
        target_train,
        cv=5,
        scoring=metric
    )

    print(metric, ':', scores.mean())

# In[83]:
# PCA reduziert die acht MMR-Features auf zwei Komponenten
# Dabei bleiben ca. 95,75 % der Varianz erhalten
# Precision, Recall und F1-Score verschlechtern sich jedoch leicht.
# Die Modellleistung verbessert sich dadurch jedoch nicht

# Die Logistic Regression ohne Trim, ohne die drei zusätzlich erstellten Features 
#   und ohne PCA erzielt bisher die besten Ergebnisse.
# Der höchste F1-Score liegt bei 0,30509 (5-Fold Cross-Validation).
# Daher wird dieses Modell vorerst bevorzugt.

# ======================================================================
# Features Selection
# ======================================================================

# In[86]:
# Eine erste Feature Selection wurde bereits durch den experimentellen
#   Ausschluss von Trim durchgeführt und mittels Cross-Validation bewertet.
# Nach dem Training von Decision Tree und Random Forest wird zusätzlich die Feature Importance untersucht, 
#   um den Einfluss einzelner Features auf die Modellleistung besser zu verstehen.

# ======================================================================
# Train model
# ======================================================================

# In[91]:
from sklearn.exceptions import DataConversionWarning
import warnings
warnings.filterwarnings(action='ignore', category=DataConversionWarning)

# In[93]:
#useful imports
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score, confusion_matrix, classification_report

# In[95]:
# build unoptimized model
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer

# Entscheidungsbaum ohne Hyperparameter-Optimierung
model_dt = DecisionTreeClassifier(random_state=42, class_weight='balanced')

# Imputation für numerische Features (Median)
num_pipeline_dt = Pipeline([
    ('imputer', SimpleImputer(strategy='median'))])

# Imputation für kategoriale Features (Modus)
cat_pipeline_dt = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))])


# Vorverarbeitung ohne Trim
preprocessor_dt = ColumnTransformer([
    ('num', num_pipeline_dt, num_cols),
    ('cat', cat_pipeline_dt, cat_cols_new)])

# Pipeline für den Decision Tree
pipe_dt = Pipeline([
    ('preprocessor', preprocessor_dt),
    ('model_dt', model_dt)])

# Verschiedene Baumtiefen testen
# Hyperparameter-Optimierung
search_grid_dt = {
    'model_dt__max_depth': range(1, 10)}

# GridSearch mit 5-Fold Cross-Validation
grid_dt = GridSearchCV(pipe_dt,
                        param_grid=search_grid_dt,
                        cv=5,
                        scoring='f1',
                        n_jobs=-1)


grid_dt.fit(features_train_clean, target_train)

# Beste Ergebnisse anzeigen
print("Best parameters:", grid_dt.best_params_)  #.best_estimator_
print("Best F1-score:", grid_dt.best_score_)

# In[96]:
# Bestes Decision-Tree-Modell bewerten
for metric in ['precision', 'recall', 'f1']:
    cv_results = cross_val_score(
        grid_dt.best_estimator_,  # Beste Pipeline mit den durch GridSearchCV ermittelten Hyperparametern
        features_train_clean,
        target_train,
        cv=5,
        scoring=metric
    )
    print(metric, ':', cv_results.mean())

# In[97]:
# Mit GridSearchCV wurde max_depth=5 als beste Baumtiefe ermittelt.
# Der Decision Tree erreicht einen F1-Score von ca. 0,293.
# Im Vergleich zur Logistic Regression ist der Recall leicht höher,
#   während Precision und F1-Score niedriger ausfallen.

# In[99]:
# Hyperparameter-Tuning für den Decision Tree 
#   mit GridSearchCV werden verschiedene Werte für max_depth von 1 bis 9 getestet.
# Die Bewertung erfolgt mittels 5-Fold Cross-Validation anhand des F1-Scores.
# Ziel ist es, eine geeignete Baumtiefe zu finden und die Modellleistung zu optimieren.

# GridSearchCV hat max_depth=5 als beste Baumtiefe ermittelt.
# Der beste mittlere F1-Score liegt bei ca. 0,293.
# Die Ergebnisse werden mit anderen Modellen verglichen.
# Das Hyperparameter-Tuning des final ausgewählten Modells
# erfolgt nach dem Modellvergleich.

# In[100]:
# other Model(random forest)
from sklearn.ensemble import RandomForestClassifier

model_rf = RandomForestClassifier( n_estimators=100,
                                  class_weight="balanced", 
                                  random_state=42,
                                  n_jobs=-1)

# Pipeline mit Random Forest
pipe_rf = Pipeline([
    ('preprocessor', preprocessor_dt),
    ('model_rf', model_rf)])

# Random Forest mit Cross-Validation bewerten
for metric in ['precision', 'recall', 'f1']:
    cv_results = cross_val_score(
        pipe_rf,
        features_train_clean,
        target_train,
        cv=5,
        scoring=metric,
        n_jobs=-1
    )

    print(metric, ':', cv_results.mean())

# In[101]:
# Die Ergebnisse des Random-Forest-Modells sind bisher nicht zufriedenstellend.
# Besonders der Recall und der F1-Score sind sehr niedrig.
# Daher wird versucht, die Modellleistung durch Hyperparameter-Tuning
# mit GridSearchCV zu verbessern.

search_grid_rf = {
    'model_rf__max_depth': [5, 10, 15]
}

grid_rf = GridSearchCV(
    pipe_rf,
    param_grid=search_grid_rf,
    cv=5,
    scoring='f1',
    n_jobs=-1
)

# Modell optimieren
grid_rf.fit(features_train_clean, target_train)

# Beste Ergebnisse anzeigen
print("Best parameters:", grid_rf.best_params_)
print("Best F1-score:", grid_rf.best_score_)

# In[102]:
# Durch das Hyperparameter-Tuning mit GridSearchCV konnte
# der F1-Score des Random Forest deutlich verbessert werden.
# Die beste getestete Baumtiefe ist max_depth=15.
# Der mittlere F1-Score steigt von ca. 0,034 auf 0,324.


# Bestes Random-Forest-Modell mit Cross-Validation bewerten
for metric in ['precision', 'recall', 'f1']:
    cv_results = cross_val_score(
        grid_rf.best_estimator_,  # Beste Pipeline mit den optimalen Hyperparametern
        features_train_clean,
        target_train,
        cv=5,
        scoring=metric
    )

    print(metric, ':', cv_results.mean())

# In[103]:
# Der optimierte Random Forest (max_depth=15) erzielt mit ca. 0,324
# den höchsten F1-Score der bisher getesteten Modelle.
# Auch die Precision ist höher als bei der Logistic Regression.
# Allerdings ist der Recall deutlich niedriger.
# Die endgültige Modellauswahl hängt daher von der
# Gewichtung zwischen Precision und Recall ab.

# In[104]:
#Features Selection

import matplotlib.pyplot as plt

# Bestes Random-Forest-Modell
best_model_rf = grid_rf.best_estimator_.named_steps['model_rf']

# Feature Importance der numerischen Features
feature_importance = pd.Series(
    best_model_rf.feature_importances_[:len(num_cols)],
    index=num_cols).sort_values()

# Feature Importance darstellen
plt.style.use('fivethirtyeight')
fig, ax = plt.subplots(figsize=(8, 6))
feature_importance.plot(kind='barh', ax=ax)

ax.set_title('Feature Importance – Random Forest')
ax.set_xlabel('Importance')
plt.show()

# In[105]:
# Die Feature Importance wurde für die 14 numerischen Features untersucht.
# Besonders die MMR-Preise, VehBCost, VehicleAge und VehOdo
# zeigen eine hohe Bedeutung für das Random-Forest-Modell.
# Transmission und PurchYear haben eine geringere Bedeutung.
# Da nur die numerischen Features betrachtet wurden,
# wird vorerst keine weitere Feature Selection durchgeführt.

# ======================================================================
# Model selection
# ======================================================================

# In[108]:
# select model


# Ziel des Projekts ist es, möglichst viele Fehlkäufe (IsBadBuy = 1)
# zu erkennen, ohne dabei zu viele gute Kaufangebote auszuschließen.
# Daher werden Recall, Precision und F1-Score bei der Modellauswahl berücksichtigt.
#
# Recall: Anteil der tatsächlich schlechten Autos, die als Fehlkauf erkannt werden.
# Precision: Anteil der vorhergesagten Fehlkäufe, die tatsächlich schlechte Autos sind.
# F1-Score: Kombiniert Precision und Recall zu einem gemeinsamen Bewertungsmaß.
#
# Die Logistic Regression erzielt einen höheren Recall (0,639),
# während der optimierte Random Forest eine höhere Precision (0,281)
# und einen höheren F1-Score (0,324) erreicht.
#
# Da der F1-Score einen Ausgleich zwischen Precision und Recall bietet
# und keine konkreten Kosten für Fehlentscheidungen vorliegen,
# wird der optimierte Random Forest als finales Modell ausgewählt.
# Dabei wird der niedrigere Recall (0,382) bewusst berücksichtigt.

final_model = grid_rf.best_estimator_

# ======================================================================
# Die finale Datenpipeline
# 
# Du hast die Daten bereinigt, aufbereitet und ein Modell darauf trainiert. Kombiniere nun die jeweiligen Schritte in einer Funktion oder einer Pipeline, die ein Datenset einliest und Vorhersagen dafür erzeugt. Lösche keine Datenpunkte aus den Testdaten. Das könnte die Abschätzung der Vorhersagegüte, die das Modell im Einsatz hätte, verfälschen.
# ======================================================================

# In[111]:
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report


# Testdaten mit derselben Cleaning-Funktion vorbereiten
features_test_clean = cleaning(features_test)

# Vorhersagen mit dem finalen Modell
pred_test = final_model.predict(features_test_clean)

# Modellleistung auf dem Testset bewerten

print("Confusion Matrix:")
print(confusion_matrix(target_test, pred_test))
print("Classification Report:")
print(classification_report(target_test, pred_test))

# In[112]:
# Das finale Random-Forest-Modell wurde auf dem Testset evaluiert.
# Für die Klasse IsBadBuy=1 erreicht es einen F1-Score von ca. 0,34,
# eine Precision von 0,28 und einen Recall von 0,42.
# Von 846 tatsächlichen Fehlkäufen wurden 354 korrekt erkannt.
# Allerdings wurden 492 Fehlkäufe übersehen und
# 900 gute Kaufangebote fälschlicherweise ausgeschlossen.
# Das Modell kann die Einkäufer unterstützen,
# sollte aber nicht allein über Kaufentscheidungen entscheiden.

# ======================================================================
# Model Interpretation
# ======================================================================

# In[116]:
# Wie bereits im Abschnitt Feature Selection dargestellt,
# gehören die MMR-Preise, VehBCost, VehicleAge und VehOdo
# zu den wichtigsten numerischen Features des Random Forest.
# Transmission und PurchYear weisen eine geringere Bedeutung auf.
# Die Analyse bezieht sich auf die 14 numerischen Features.

# In[118]:
from pdpbox import pdp

# Partial Dependence für VehOdo
pdp_vehodo = pdp.pdp_isolate(
    model=final_model,
    dataset=features_train_clean,
    model_features=features_train_clean.columns.tolist(),
    feature='VehOdo')

# PDP darstellen
pdp.pdp_plot(
    pdp_isolate_out=pdp_vehodo,
    feature_name='VehOdo',
    center=False,
    plot_pts_dist=True);

# Partial Dependence für VehicleAge
pdp_vehicleage = pdp.pdp_isolate(
    model=final_model,
    dataset=features_train_clean,
    model_features=features_train_clean.columns.tolist(),
    feature='VehicleAge')

# PDP darstellen
pdp.pdp_plot(
    pdp_isolate_out=pdp_vehicleage,
    feature_name='VehicleAge',
    center=False,
    plot_pts_dist=True);

# In[119]:
# Die Partial Dependence Plots zeigen, dass die durchschnittliche vorhergesagte Wahrscheinlichkeit für IsBadBuy=1 sowohl mit
# steigendem Kilometerstand (VehOdo) als auch mit zunehmendem Fahrzeugalter (VehicleAge) leicht ansteigt.
# Bei höheren Werten bleibt die Wahrscheinlichkeit weitgehend stabil.
# Dieses Verhalten ist plausibel, da ältere Fahrzeuge und Fahrzeuge mit höherer Laufleistung häufiger technische Probleme 
# aufweisen können.

# ======================================================================
# Abschluss des Projekts
# ======================================================================

# In[122]:
features_aim = pd.read_csv('data/features_aim.csv')
features_aim_clean = cleaning(features_aim)

# Vorhersagen mit dem finalen Random-Forest-Modell
predictions_aim = final_model.predict(features_aim_clean)
pd.DataFrame({'IsBadBuy': predictions_aim}).to_csv('data/predictions_aim.csv', index=False)

# Anzahl der vorhergesagten Fehlkäufe anzeigen
print("Anzahl der vorhergesagten Fehlkäufe:", (predictions_aim == 1).sum())

# Anzahl der Vorhersagen kontrollieren
print("Anzahl der Vorhersagen:", len(predictions_aim))

# In[123]:
# Das finale Random-Forest-Modell wurde auf die Zieldaten angewendet.
# Von insgesamt 7.292 Fahrzeugen wurden 1.358 als mögliche Fehlkäufe (IsBadBuy = 1) klassifiziert.
