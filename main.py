"""
Titanic Survival Predictor
Predicts passenger survival using advanced feature engineering and XGBoost.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')


def generate_titanic_data(n=891, seed=42):
    """Generate realistic Titanic-like dataset."""
    np.random.seed(seed)
    pclass      = np.random.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
    sex         = np.random.choice(['male', 'female'], n, p=[0.647, 0.353])
    age         = np.where(
        np.random.random(n) < 0.2, np.nan,
        np.clip(np.random.normal(29.7, 14, n), 0.5, 80)
    )
    sibsp       = np.random.choice([0,1,2,3,4], n, p=[0.68, 0.23, 0.06, 0.02, 0.01])
    parch       = np.random.choice([0,1,2,3], n, p=[0.76, 0.13, 0.09, 0.02])
    fare        = np.where(pclass == 1, np.random.lognormal(4.5, 0.8, n),
                  np.where(pclass == 2, np.random.lognormal(3.0, 0.5, n),
                                        np.random.lognormal(2.2, 0.6, n)))
    embarked    = np.random.choice(['S', 'C', 'Q', np.nan], n, p=[0.72, 0.19, 0.086, 0.004])
    titles      = np.random.choice(['Mr', 'Mrs', 'Miss', 'Master', 'Dr'], n, p=[0.58, 0.20, 0.15, 0.05, 0.02])

    # Survival based on realistic Titanic patterns
    surv_prob = (
        0.15
        + 0.40 * (sex == 'female')
        + 0.15 * (pclass == 1)
        + 0.05 * (pclass == 2)
        + 0.08 * (np.where(np.isnan(age), 29, age) < 16)
        - 0.05 * (sibsp > 2)
        + 0.03 * (titles == 'Mrs')
    )
    surv_prob = np.clip(surv_prob, 0.05, 0.95)
    survived  = np.random.binomial(1, surv_prob, n)

    cabin = np.where(np.random.random(n) < 0.3,
                     np.array(['A'] * n), np.array([np.nan] * n))
    return pd.DataFrame({
        'Pclass': pclass, 'Sex': sex, 'Age': age, 'SibSp': sibsp,
        'Parch': parch, 'Fare': fare, 'Embarked': embarked,
        'Title': titles, 'Cabin': cabin, 'Survived': survived
    })


def feature_engineering(df):
    """Rich feature engineering for Titanic."""
    df = df.copy()
    # Family size
    df['FamilySize']   = df['SibSp'] + df['Parch'] + 1
    df['IsAlone']      = (df['FamilySize'] == 1).astype(int)
    # Fare per person
    df['FarePerPerson']= df['Fare'] / df['FamilySize']
    # Age bands
    df['Age'] = df['Age'].fillna(df.groupby(['Pclass', 'Sex'])['Age'].transform('median'))
    df['AgeBand'] = pd.cut(df['Age'], bins=[0,12,18,35,60,100],
                            labels=[0,1,2,3,4]).astype(float)
    df['IsChild']      = (df['Age'] < 16).astype(int)
    df['IsSenior']     = (df['Age'] > 60).astype(int)
    # Cabin
    df['HasCabin']     = df['Cabin'].notna().astype(int)
    # Embarked
    df['Embarked']     = df['Embarked'].fillna('S')
    # Encode categoricals
    df['Sex']          = (df['Sex'] == 'female').astype(int)
    df['Embarked']     = LabelEncoder().fit_transform(df['Embarked'])
    df['Title']        = LabelEncoder().fit_transform(df['Title'])
    # Fare log
    df['LogFare']      = np.log1p(df['Fare'])
    # Interaction
    df['Pclass_Sex']   = df['Pclass'] * df['Sex']
    df['Age_Pclass']   = df['Age'] * df['Pclass']
    return df


def train_models(X_train, X_test, y_train, y_test):
    models = {
        'LogisticRegression': LogisticRegression(C=0.1, max_iter=500, random_state=42),
        'RandomForest':       RandomForestClassifier(n_estimators=200, max_depth=7, random_state=42),
        'GradientBoosting':   GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42),
        'XGBoost':            XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                             use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    best_acc, best_model, best_name = 0, None, ''
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        cv  = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        print(f"{name}: Test={acc:.4f}, CV={cv.mean():.4f}±{cv.std():.4f}")
        if acc > best_acc:
            best_acc, best_model, best_name = acc, model, name
    return best_model, best_name


def plot_survival_analysis(df, save_path='survival_analysis.png'):
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    # By sex
    df.groupby('Sex')['Survived'].mean().rename({0:'Male', 1:'Female'}).plot.bar(
        ax=axes[0,0], color=['#3498DB', '#E74C3C'], rot=0)
    axes[0,0].set_title('Survival Rate by Sex')
    axes[0,0].set_ylabel('Survival Rate')
    # By class
    df.groupby('Pclass')['Survived'].mean().plot.bar(
        ax=axes[0,1], color=['gold','silver','brown'], rot=0)
    axes[0,1].set_title('Survival Rate by Class')
    # Age dist
    df[df['Survived']==1]['Age'].hist(ax=axes[0,2], alpha=0.6, color='green', label='Survived', bins=20)
    df[df['Survived']==0]['Age'].hist(ax=axes[0,2], alpha=0.6, color='red', label='Died', bins=20)
    axes[0,2].set_title('Age Distribution')
    axes[0,2].legend()
    # Family size
    df.groupby('FamilySize')['Survived'].mean().plot.bar(ax=axes[1,0], color='purple', rot=0)
    axes[1,0].set_title('Survival by Family Size')
    # Fare
    df[df['Survived']==1]['Fare'].hist(ax=axes[1,1], alpha=0.6, color='green', bins=30)
    df[df['Survived']==0]['Fare'].hist(ax=axes[1,1], alpha=0.6, color='red', bins=30)
    axes[1,1].set_title('Fare Distribution')
    axes[1,1].set_xlim(0, 300)
    # Embarked
    df.groupby('Embarked')['Survived'].mean().plot.bar(ax=axes[1,2], color='teal', rot=0)
    axes[1,2].set_title('Survival by Embarked')
    plt.suptitle('Titanic Survival Analysis', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    print("=" * 60)
    print("TITANIC SURVIVAL PREDICTOR")
    print("=" * 60)

    df = generate_titanic_data(891)
    print(f"Dataset: {len(df)} passengers, survival rate: {df['Survived'].mean():.1%}")

    df_eng = feature_engineering(df)
    plot_survival_analysis(df_eng)

    drop_cols = ['Survived', 'Cabin', 'Fare', 'Age']
    feat_cols = [c for c in df_eng.columns if c not in drop_cols]
    X = df_eng[feat_cols].values
    y = df_eng['Survived'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    print("\n--- Training Models ---")
    best_model, best_name = train_models(X_train, X_test, y_train, y_test)

    y_pred = best_model.predict(X_test)
    print(f"\nBest: {best_name}")
    print(classification_report(y_test, y_pred, target_names=['Did Not Survive', 'Survived']))

    # Feature importance
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        feat_imp = pd.Series(importances, index=feat_cols).sort_values(ascending=False)
        plt.figure(figsize=(10, 5))
        feat_imp.head(15).plot.bar(color='steelblue')
        plt.title('Feature Importances — Titanic')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=150)
        plt.close()

    joblib.dump({'model': best_model, 'features': feat_cols}, 'titanic_model.pkl')
    print("Model saved to titanic_model.pkl")
    print("\n✓ Titanic Survival Predictor complete!")


if __name__ == '__main__':
    main()
