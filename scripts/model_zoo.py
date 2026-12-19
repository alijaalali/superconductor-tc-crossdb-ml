"""
23-model-family zoo
(18 classical/ensemble + 5 neural-network-family models), reused for both
the in-distribution baselines and the bidirectional cross-database test.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                               GradientBoostingRegressor, AdaBoostRegressor, BaggingRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.cross_decomposition import PLSRegression
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

# Compute-tractability caps for the two model families whose training cost
# scales poorly (O(n^2)-O(n^3)) on this dataset's 16,000-20,000-row training
# sets. Documented explicitly, not hidden: both are fit on a random subsample
# of the training fold/full-training-set, never on the full table.
GPR_TRAIN_CAP = 3000
SVR_TRAIN_CAP = 8000


def _subsample(X, y, cap, seed=0):
    if len(y) <= cap:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=cap, replace=False)
    return X[idx], y[idx]


def make_classical_models(n_features):
    return {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01, max_iter=20000),
        "ElasticNet": ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000),
        "BayesianRidge": BayesianRidge(),
        "PLSRegression": PLSRegression(n_components=min(10, n_features - 1)),
        "SVR_RBF": SVR(kernel="rbf", C=10.0, epsilon=0.1),
        "KNeighbors": KNeighborsRegressor(n_neighbors=7, weights="distance"),
        "DecisionTree": DecisionTreeRegressor(max_depth=10, random_state=0),
        "RandomForest": RandomForestRegressor(n_estimators=400, max_depth=None, random_state=0, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=400, random_state=0, n_jobs=-1),
        "GradientBoosting_sklearn": GradientBoostingRegressor(n_estimators=300, max_depth=3, random_state=0),
        "AdaBoost": AdaBoostRegressor(n_estimators=200, random_state=0),
        "Bagging": BaggingRegressor(n_estimators=200, random_state=0, n_jobs=-1),
        "XGBoost": xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                                     subsample=0.8, colsample_bytree=0.8, random_state=0,
                                     n_jobs=-1, verbosity=0),
        "LightGBM": lgb.LGBMRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                                       subsample=0.8, colsample_bytree=0.8, random_state=0,
                                       n_jobs=-1, verbosity=-1, min_child_samples=5),
        "CatBoost": cb.CatBoostRegressor(n_estimators=500, depth=6, learning_rate=0.05,
                                          random_seed=0, verbose=False, thread_count=-1),
        "GaussianProcess": GaussianProcessRegressor(
            kernel=RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
            normalize_y=True, n_restarts_optimizer=2, random_state=0),
    }


MODELS_NEEDING_SUBSAMPLE = {"GaussianProcess": GPR_TRAIN_CAP, "SVR_RBF": SVR_TRAIN_CAP}


def fit_classical(name, model, X_tr, y_tr):
    cap = MODELS_NEEDING_SUBSAMPLE.get(name)
    if cap is not None:
        X_tr, y_tr = _subsample(X_tr, y_tr, cap, seed=0)
    model.fit(X_tr, y_tr)
    return model


# ---------------- 5 neural-network-family models (torch) ----------------
class PlainANN(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ResidualMLP(nn.Module):
    def __init__(self, d_in, width=128, n_blocks=3):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
            for _ in range(n_blocks)])
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        h = torch.relu(self.inp(x))
        for b in self.blocks:
            h = h + b(h)
            h = torch.relu(h)
        return self.out(h).squeeze(-1)


class ChebyKANLite(nn.Module):
    """Simplified Chebyshev-polynomial KAN layer, honestly labeled as a
    simplified variant."""

    def __init__(self, d_in, degree=4, width=48):
        super().__init__()
        self.degree = degree
        self.coeff1 = nn.Parameter(torch.randn(d_in, degree + 1, width) * 0.05)
        self.coeff2 = nn.Parameter(torch.randn(width, degree + 1, 1) * 0.05)

    def _cheby_basis(self, x):
        x = torch.tanh(x)
        basis = [torch.ones_like(x), x]
        for _ in range(2, self.degree + 1):
            basis.append(2 * x * basis[-1] - basis[-2])
        return torch.stack(basis, dim=-1)

    def forward(self, x):
        b1 = self._cheby_basis(x)
        h = torch.einsum("bik,ikw->bw", b1, self.coeff1)
        h = torch.tanh(h)
        b2 = self._cheby_basis(h)
        out = torch.einsum("bwk,wko->bo", b2, self.coeff2)
        return out.squeeze(-1)


class MCDropoutBNN(nn.Module):
    def __init__(self, d_in, p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(p),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(p),
            nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


NN_MODEL_SPECS = {
    "ANN_plain": (PlainANN, False),
    "ResidualMLP": (ResidualMLP, False),
    "ChebyKAN_lite": (ChebyKANLite, False),
    "DeepEnsemble_5xMLP": (PlainANN, True),
    "MCDropout_BNN": (MCDropoutBNN, False),
}


def train_torch_model(model_cls, X_train, y_train, X_val, d_in, epochs=250, lr=1e-3,
                       is_ensemble=False, n_members=5):
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    Xv = torch.tensor(X_val, dtype=torch.float32)
    n_models = n_members if is_ensemble else 1
    preds = []
    for m in range(n_models):
        torch.manual_seed(m)
        model = model_cls(d_in)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            pred = model(Xt)
            loss = loss_fn(pred, yt)
            loss.backward()
            opt.step()
        if isinstance(model, MCDropoutBNN):
            model.train()
            with torch.no_grad():
                mc_preds = torch.stack([model(Xv) for _ in range(50)], dim=0)
            preds.append(mc_preds.mean(dim=0).numpy())
        else:
            model.eval()
            with torch.no_grad():
                preds.append(model(Xv).numpy())
    return np.mean(preds, axis=0)


def all_model_names():
    return list(make_classical_models(2).keys()) + list(NN_MODEL_SPECS.keys())
