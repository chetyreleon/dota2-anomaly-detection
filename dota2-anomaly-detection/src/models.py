from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM

from src.preprocessing import SEED, FEATURES, scale_features, negative_transform

QUANTILE = 0.95
K = 15

MODEL_LABELS = {
    "Negative KNN": "Направленный KNN",
    "Isolation Forest": "Изолирующий лес",
    "Negative IF": "Направленный IF",
    "One-Class SVM": "Одноклассовый SVM",
    "Negative SVM": "Направленный SVM",
    "Negative LOF": "Направленный LOF",
    "Autoencoder": "Автоэнкодер",
    "Negative AE V1": "Направленный автоэнкодер V1",
    "Negative AE V2": "Направленный автоэнкодер V2",
    "Asymmetric AE": "Асимметричный автоэнкодер",
    "Rule-Based V1": "Правило V1",
    "Rule-Based V2": "Правило V2",
}


@dataclass
class Detection:
    train_scores: np.ndarray
    test_scores: np.ndarray
    threshold: float

    @property
    def flags(self):
        return self.test_scores > self.threshold

    @classmethod
    def from_quantile(cls, train_scores, test_scores):
        return cls(np.asarray(train_scores), np.asarray(test_scores),
                   float(np.quantile(train_scores, QUANTILE)))


def knn_detector(train_x, test_x):
    model = NearestNeighbors(n_neighbors=K, metric="euclidean").fit(train_x)
    train_scores = model.kneighbors()[0].mean(axis=1)
    test_scores = model.kneighbors(test_x)[0].mean(axis=1)
    return Detection.from_quantile(train_scores, test_scores)


def isolation_detector(train_x, test_x):
    model = IsolationForest(n_estimators=100, max_samples="auto",
                            contamination=0.05, random_state=SEED).fit(train_x)
    return Detection(-model.score_samples(train_x), -model.score_samples(test_x),
                     float(-model.offset_))


def lof_detector(train_x, test_x):
    model = LocalOutlierFactor(n_neighbors=K, contamination=0.05,
                               metric="euclidean", novelty=True).fit(np.asarray(train_x))
    return Detection(-model.negative_outlier_factor_, -model.score_samples(np.asarray(test_x)),
                     float(-model.offset_))


def svm_detector(train_x, test_x):
    model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(train_x)
    return Detection(-model.score_samples(train_x), -model.score_samples(test_x),
                     float(-model.offset_[0]))


def classical_experiments(train, test):
    scaled_train, scaled_test, _ = scale_features(train, test, FEATURES)
    neg_train, neg_test = negative_transform(scaled_train), negative_transform(scaled_test)
    return {
        "KNN": knn_detector(scaled_train, scaled_test),
        "Negative KNN": knn_detector(neg_train, neg_test),
        "Isolation Forest": isolation_detector(train[FEATURES], test[FEATURES]),
        "Negative IF": isolation_detector(neg_train, neg_test),
        "LOF": lof_detector(scaled_train, scaled_test),
        "Negative LOF": lof_detector(neg_train, neg_test),
        "One-Class SVM": svm_detector(scaled_train, scaled_test),
        "Negative SVM": svm_detector(neg_train, neg_test),
    }


def rule_detectors(test):
    rule1 = (test["deaths"] > 1.5 * test["assists"]) & (test["kills"] <= 2) & (test["deaths"] >= 10)
    return pd.DataFrame({
        "Rule-Based V1": rule1,
        "Rule-Based V2": rule1 | (test["deaths"] >= 19),
    }, index=test.index)


def predictions_frame(detections, index):
    return pd.DataFrame({name: d.flags for name, d in detections.items()}, index=index)


def summary_frame(predictions):
    return pd.DataFrame({"Число аномалий": predictions.sum().astype(int),
                         "Доля аномалий (%)": predictions.mean() * 100})


def threshold_frame(detections):
    return pd.DataFrame({
        "Порог": {name: d.threshold for name, d in detections.items()},
        "Аномалии в обучающей выборке": {name: int((d.train_scores > d.threshold).sum()) for name, d in detections.items()},
        "Аномалии в тестовой выборке": {name: int(d.flags.sum()) for name, d in detections.items()},
    })
