# -*- coding: utf-8 -*-
"""
Custom-workflow analysis file:
- SimpleLogisticRegression (manual gradient descent)
- SimpleRandomForestClassifier (manual bootstrap + voting)
- SimpleLGBMClassifier (manual gradient boosting over trees)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix
)
import joblib

try:
    from config import FEATURE_NAMES_ARMENIAN
except Exception:
    FEATURE_NAMES_ARMENIAN = {}


plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12


class LogisticRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None

    def _sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0

        for _ in range(self.n_iterations):
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self._sigmoid(linear_model)
            dw = (1.0 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1.0 / n_samples) * np.sum(y_pred - y)
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p1 = self._sigmoid(np.dot(X, self.weights) + self.bias)
        return np.column_stack((1.0 - p1, p1))

    def predict(self, X, threshold=0.5):
        p1 = self.predict_proba(X)[:, 1]
        return (p1 >= threshold).astype(int)


class RandomForestClassifier:
    def __init__(self, n_estimators=60, max_depth=10, max_features="sqrt", random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []
        self.feature_importances_ = None
        self.n_features_in_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        n_samples, n_features = X.shape
        self.n_features_in_ = n_features
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        importances = np.zeros(n_features, dtype=float)

        for i in range(self.n_estimators):
            sample_idx = rng.choice(n_samples, size=n_samples, replace=True)
            X_boot = X[sample_idx]
            y_boot = y[sample_idx]
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                max_features=self.max_features,
                random_state=self.random_state + i
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
            if hasattr(tree, "feature_importances_"):
                importances += tree.feature_importances_

        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        probs = np.zeros((X.shape[0], 2), dtype=float)
        for tree in self.trees:
            probs += tree.predict_proba(X)
        probs /= max(len(self.trees), 1)
        return probs

    def predict(self, X, threshold=0.5):
        p1 = self.predict_proba(X)[:, 1]
        return (p1 >= threshold).astype(int)


class LGBMClassifier:
    """
    LightGBM-style simplified gradient boosting:
    - fits trees on logistic-loss gradients
    - accumulates logits and converts to probability with sigmoid
    """
    def __init__(self, n_estimators=80, learning_rate=0.08, max_depth=3, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.trees = []
        self.base_score_ = 0.0
        self.feature_importances_ = None
        self.n_features_in_ = None

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape
        self.n_features_in_ = n_features
        self.trees = []

        p = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        self.base_score_ = np.log(p / (1 - p))
        logits = np.full(n_samples, self.base_score_, dtype=float)
        importances = np.zeros(n_features, dtype=float)

        for i in range(self.n_estimators):
            pred = self._sigmoid(logits)
            gradients = y - pred
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                random_state=self.random_state + i
            )
            tree.fit(X, gradients)
            update = tree.predict(X)
            logits += self.learning_rate * update
            self.trees.append(tree)
            if hasattr(tree, "feature_importances_"):
                importances += tree.feature_importances_

        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        logits = np.full(X.shape[0], self.base_score_, dtype=float)
        for tree in self.trees:
            logits += self.learning_rate * tree.predict(X)
        p1 = self._sigmoid(logits)
        return np.column_stack((1.0 - p1, p1))

    def predict(self, X, threshold=0.5):
        p1 = self.predict_proba(X)[:, 1]
        return (p1 >= threshold).astype(int)


def train_logistic_regression(X_train_preprocessed, y_train, X_test_preprocessed):
    model = SimpleLogisticRegression(learning_rate=0.01, n_iterations=1200)
    model.fit(X_train_preprocessed, y_train)
    y_pred = model.predict(X_test_preprocessed)
    y_proba = model.predict_proba(X_test_preprocessed)[:, 1]
    return model, y_pred, y_proba


def train_random_forest(X_train_preprocessed, y_train, X_test_preprocessed):
    model = SimpleRandomForestClassifier(n_estimators=60, max_depth=10, max_features="sqrt", random_state=42)
    model.fit(X_train_preprocessed, y_train)
    y_pred = model.predict(X_test_preprocessed)
    y_proba = model.predict_proba(X_test_preprocessed)[:, 1]
    return model, y_pred, y_proba


def train_lightgbm(X_train_preprocessed, y_train, X_test_preprocessed):
    model = SimpleLGBMClassifier(n_estimators=80, learning_rate=0.08, max_depth=3, random_state=42)
    model.fit(X_train_preprocessed, y_train)
    y_pred = model.predict(X_test_preprocessed)
    y_proba = model.predict_proba(X_test_preprocessed)[:, 1]
    return model, y_pred, y_proba


def run_analysis(csv_path, target_column, feature_columns, columns_to_drop=None,
                 sample_size=150001, test_size=0.2, log_callback=None):
    def log(msg):
        if log_callback:
            log_callback(msg + "\n")
        else:
            print(msg)

    if columns_to_drop is None:
        columns_to_drop = []

    try:
        df = pd.read_csv(csv_path)
        log("✓ Տվյալները հաջողությամբ բեռնված են")
    except Exception as e:
        log("✗ Սխալ բեռնման ժամանակ: " + str(e))
        return None

    for col in columns_to_drop:
        if col in df.columns:
            df = df.drop(col, axis=1)

    if target_column not in df.columns:
        log("✗ Թիրախային սյունակը չի գտնվել: " + target_column)
        return None

    if not feature_columns:
        features = [c for c in df.columns if c != target_column]
    else:
        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            log("✗ Այս սյունակները չկան ֆայլում: " + ", ".join(missing))
            return None
        features = list(feature_columns)

    X = df[features].copy()
    y = df[target_column].copy()

    if sample_size and sample_size > 0 and len(X) > sample_size:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=sample_size, random_state=42)
        for _, sample_idx in sss.split(X, y):
            X = X.iloc[sample_idx].copy()
            y = y.iloc[sample_idx].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    preprocessor = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])
    X_train_preprocessed = preprocessor.fit_transform(X_train)
    X_test_preprocessed = preprocessor.transform(X_test)

    model_names_armenian = {
        'Logistic Regression': 'Լոգիստիկ ռեգրեսիա',
        'Random Forest': 'Պատահական անտառ',
        'LightGBM': 'LightGBM'
    }

    model_builders = [
        ("Logistic Regression", train_logistic_regression),
        ("Random Forest", train_random_forest),
        ("LightGBM", train_lightgbm),
    ]

    models, predictions, probabilities = {}, {}, {}
    for model_name, train_fn in model_builders:
        try:
            model, y_pred, y_proba = train_fn(X_train_preprocessed, y_train, X_test_preprocessed)
            models[model_name] = model
            predictions[model_name] = y_pred
            probabilities[model_name] = y_proba
            log(f"✓ {model_names_armenian.get(model_name, model_name)}")
        except Exception as e:
            log(f"✗ {model_name}: {e}")

    if not models:
        log("❌ Ոչ մի մոդել չի հաջողվել ուսուցել")
        return None

    results = []
    for name in models.keys():
        y_pred = predictions[name]
        y_proba = probabilities[name]
        results.append({
            'Model': name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'F1-Score': f1_score(y_test, y_pred, zero_division=0),
            'AUC-ROC': roc_auc_score(y_test, y_proba),
        })

    results_df = pd.DataFrame(results).set_index('Model')
    results_df_armenian = results_df.copy()
    results_df_armenian.index = [model_names_armenian.get(i, i) for i in results_df_armenian.index]

    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(10, 8))
    colors = ['#2563eb', '#059669', '#dc2626']
    for name, color in zip(models.keys(), colors):
        fpr, tpr, _ = roc_curve(y_test, probabilities[name])
        auc_val = results_df.loc[name, 'AUC-ROC']
        label = model_names_armenian.get(name, name)
        plt.plot(fpr, tpr, color=color, lw=2, label=f'{label} (AUC = {auc_val:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('FPR')
    plt.ylabel('TPR')
    plt.title('ROC curves (custom logic models)')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curves_custom_logic.png'), dpi=150, bbox_inches='tight')
    plt.close()

    for name, model in models.items():
        if hasattr(model, 'feature_importances_') and model.feature_importances_ is not None:
            importances = model.feature_importances_
            feature_labels = [FEATURE_NAMES_ARMENIAN.get(f, f) for f in features]
            importance_df = pd.DataFrame({
                'Feature': feature_labels,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            n_show = min(10, len(importance_df))
            fig, ax = plt.subplots(figsize=(11, max(5, n_show * 0.55)))
            y_pos = range(n_show)
            ax.barh(y_pos, importance_df['Importance'].head(n_show)[::-1], color='#2563eb', alpha=0.85)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(importance_df['Feature'].head(n_show)[::-1], fontsize=10)
            ax.set_xlabel('Importance')
            ax.set_title(f"Top {n_show} feature importances — {model_names_armenian.get(name, name)}")
            plt.tight_layout()
            safe_name = model_names_armenian.get(name, name).replace(" ", "_")
            plt.savefig(os.path.join(output_dir, f'feature_importance_{safe_name}_custom_logic.png'), dpi=150, bbox_inches='tight')
            plt.close()

    best_model_eng = results_df['AUC-ROC'].idxmax()
    best_model = models[best_model_eng]
    joblib.dump(best_model, os.path.join(output_dir, 'best_credit_risk_model_custom_logic.pkl'))
    joblib.dump(preprocessor, os.path.join(output_dir, 'preprocessor_custom_logic.pkl'))
    joblib.dump({'features': features, 'target': target_column}, os.path.join(output_dir, 'model_config_custom_logic.pkl'))

    log(f"Լավագույն մոդել (AUC-ROC): {model_names_armenian.get(best_model_eng, best_model_eng)}")
    return {
        'models': models,
        'results_df': results_df_armenian,
        'preprocessor': preprocessor,
        'features': features,
        'output_dir': output_dir
    }
