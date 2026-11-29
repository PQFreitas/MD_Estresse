"""Transformadores e classificadores customizados sem vazamento de dados (scikit-learn).

Todos os componentes implementam a interface padrao fit/transform ou fit/predict_proba do
scikit-learn para serem inseridos dentro de Pipelines e ajustados exclusivamente sobre o
conjunto de treino de cada particao de validacao cruzada.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Remove atributos altamente correlacionados usando apenas a correlacao do treino."""

    def __init__(self, threshold: float = 0.95) -> None:
        self.threshold = threshold

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> CorrelationFilter:
        X_arr = np.asarray(X, dtype=np.float64)
        n_features = X_arr.shape[1]
        if n_features <= 1:
            self.support_ = np.ones(n_features, dtype=bool)
            return self

        corr = np.abs(np.corrcoef(X_arr, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)
        keep = np.ones(n_features, dtype=bool)
        for i in range(n_features):
            if not keep[i]:
                continue
            for j in range(i + 1, n_features):
                if keep[j] and corr[i, j] >= self.threshold:
                    keep[j] = False

        self.support_ = keep
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "support_")
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr[:, self.support_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        check_is_fitted(self, "support_")
        if indices:
            return np.flatnonzero(self.support_)
        return self.support_.copy()


class RFImportanceSelector(BaseEstimator, TransformerMixin):
    """Seleciona atributos por importancia de um Random Forest ajustado no treino."""

    def __init__(
        self,
        n_estimators: int = 100,
        min_features: int = 8,
        threshold: str | float = "median",
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.min_features = min_features
        self.threshold = threshold
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> RFImportanceSelector:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        n_features = X_arr.shape[1]

        rf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=1,
        )
        rf.fit(X_arr, y_arr)
        importances = rf.feature_importances_
        self.feature_importances_ = importances

        if self.threshold == "median":
            thr = float(np.median(importances))
        elif self.threshold == "mean":
            thr = float(np.mean(importances))
        else:
            thr = float(self.threshold)

        support = importances >= thr
        min_k = min(self.min_features, n_features)
        if int(np.sum(support)) < min_k:
            top_idx = np.argsort(importances)[::-1][:min_k]
            support = np.zeros(n_features, dtype=bool)
            support[top_idx] = True

        self.support_ = support
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "support_")
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr[:, self.support_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        check_is_fitted(self, "support_")
        if indices:
            return np.flatnonzero(self.support_)
        return self.support_.copy()


class BalancedXGBClassifier(ClassifierMixin, BaseEstimator):
    """Wrapper scikit-learn sobre XGBClassifier com scale_pos_weight calculado por fold."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = 1,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: np.ndarray, y: np.ndarray) -> BalancedXGBClassifier:
        y_arr = np.asarray(y, dtype=np.int32)
        n_pos = int(np.sum(y_arr == 1))
        n_neg = int(np.sum(y_arr == 0))
        scale_pos_weight = float(n_neg / n_pos) if n_pos > 0 and n_neg > 0 else 1.0

        self.classes_ = np.unique(y_arr)
        self.scale_pos_weight_ = scale_pos_weight
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.model_.fit(X, y_arr)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "model_")
        return self.model_.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(X)

    @property
    def feature_importances_(self) -> np.ndarray:
        check_is_fitted(self, "model_")
        return self.model_.feature_importances_

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags
