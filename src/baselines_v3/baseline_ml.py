import copy

import numpy as np
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import sys
from pathlib import Path

# dùng chung data.py của mô hình: cùng dữ liệu, cùng cách chia, cùng cách chấm
sys.path.append(str(Path(__file__).resolve().parents[1] / "hgsdp_v3"))
from data import SEEDS, load_data, save_prediction


def train_linear(loss, score, x_train, y_train, x_val, y_val, seed):
    x_train = x_train.astype(np.float64)
    best_auc, best_model = -1, None
    for alpha in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
        # L = (1/n) · Σ loss(y, w·x + b) + (α/2)·‖w‖²
        model = SGDClassifier(loss=loss, alpha=alpha, random_state=seed)
        rng = np.random.default_rng(seed)
        alpha_auc, stale = -1, 0
        for epoch in range(200):
            # mỗi epoch xáo trộn lại các dòng train
            order = rng.permutation(len(y_train))
            model.partial_fit(x_train[order], y_train[order], classes=[0, 1])

            # giữ α và epoch có AUC validation cao nhất
            auc = roc_auc_score(y_val, score(model, x_val))
            if auc > best_auc:
                best_auc, best_model = auc, copy.deepcopy(model)

            # dừng sớm nếu 10 epoch liền không tốt hơn
            stale = 0 if auc > alpha_auc else stale + 1
            alpha_auc = max(alpha_auc, auc)
            if stale >= 10:
                break
    return best_model


def lr(x_train, y_train, x_val, y_val, x_test, seed):
    # p = σ(w·x + b), loss = log(1 + exp(−y·(w·x + b)))
    score = lambda model, x: model.predict_proba(x.astype(np.float64))[:, 1]
    return score(train_linear("log_loss", score, x_train, y_train, x_val, y_val, seed), x_test)


def svm(x_train, y_train, x_val, y_val, x_test, seed):
    # p = σ(w·x + b), loss = max(0, 1 − y·(w·x + b))
    score = lambda model, x: 1 / (1 + np.exp(-model.decision_function(x.astype(np.float64))))
    return score(train_linear("hinge", score, x_train, y_train, x_val, y_val, seed), x_test)


def knn(x_train, y_train, x_val, y_val, x_test, seed):
    # nhãn của 101 hàng xóm gần nhất, xếp từ gần đến xa
    neighbors = NearestNeighbors(n_neighbors=101, n_jobs=-1).fit(x_train)
    labels_val = y_train[neighbors.kneighbors(x_val, return_distance=False)]
    labels_test = y_train[neighbors.kneighbors(x_test, return_distance=False)]

    # k = argmax AUC validation
    k = max([5, 11, 25, 51, 101], key=lambda k: roc_auc_score(y_val, labels_val[:, :k].mean(axis=1)))

    # p = số hàng xóm bỏ học / k
    return labels_test[:, :k].mean(axis=1)


def dt(x_train, y_train, x_val, y_val, x_test, seed):
    best_auc, best_model = -1, None
    for depth in [4, 6, 8, 10, 12, 14]:
        model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=seed)
        model.fit(x_train, y_train)

        # giữ độ sâu có AUC validation cao nhất
        auc = roc_auc_score(y_val, model.predict_proba(x_val)[:, 1])
        if auc > best_auc:
            best_auc, best_model = auc, model

    # p = tỉ lệ bỏ học trong lá chứa x
    return best_model.predict_proba(x_test)[:, 1]


def best_stage(models, x_train, y_train, x_val, y_val, x_test):
    best_auc, best_model, best_m = -1, None, 0
    for model in models:
        model.fit(x_train, y_train)

        # F_m = F_{m−1} + η·f_m: giữ số cây m có AUC validation cao nhất
        for m, prob in enumerate(model.staged_predict_proba(x_val)):
            auc = roc_auc_score(y_val, prob[:, 1])
            if auc > best_auc:
                best_auc, best_model, best_m = auc, model, m

    # p của mô hình tốt nhất khi dùng đúng m cây
    for m, prob in enumerate(best_model.staged_predict_proba(x_test)):
        if m == best_m:
            return prob[:, 1]


def adaboost(x_train, y_train, x_val, y_val, x_test, seed):
    models = [AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=500, learning_rate=rate,
                                 random_state=seed) for rate in [0.5, 1.0]]
    return best_stage(models, x_train, y_train, x_val, y_val, x_test)


def gbdt(x_train, y_train, x_val, y_val, x_test, seed):
    models = [GradientBoostingClassifier(n_estimators=500, learning_rate=0.1, max_depth=depth, subsample=0.8,
                                         random_state=seed) for depth in [3, 5]]
    return best_stage(models, x_train, y_train, x_val, y_val, x_test)


def xgboost(x_train, y_train, x_val, y_val, x_test, seed):
    best_auc, best_model = -1, None
    for depth in [3, 4, 6, 8, 10]:
        # p = σ(Σ_m η·f_m(x)), dừng sớm nếu 50 cây liền không tốt hơn
        model = XGBClassifier(n_estimators=3000, learning_rate=0.05, max_depth=depth, subsample=0.8,
                              colsample_bytree=0.8, tree_method="hist", eval_metric="auc",
                              early_stopping_rounds=50, random_state=seed, n_jobs=-1)
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)

        # giữ độ sâu có AUC validation cao nhất
        if model.best_score > best_auc:
            best_auc, best_model = model.best_score, model
    return best_model.predict_proba(x_test)[:, 1]


# không muốn chạy mô hình nào thì xóa dòng của nó
MODELS = {
    "LR": lr,
    "SVM": svm,
    "KNN": knn,
    "DT": dt,
    "AdaBoost": adaboost,
    "GBDT": gbdt,
    "XGBoost": xgboost,
}

if __name__ == "__main__":
    for seed in SEEDS:
        x, y, _, _, train, val, test = load_data(seed)
        x, y = x.numpy(), y.numpy().astype(int)
        for name, run in MODELS.items():
            prob = run(x[train], y[train], x[val], y[val], x[test], seed)
            save_prediction(name, seed, test.numpy(), y[test], prob)
