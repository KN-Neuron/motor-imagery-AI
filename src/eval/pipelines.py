"""
Pipelines with a common interface: fit(X_tr, y_tr, X_val, y_val) / predict_proba(X).
Checkpoint selection uses ONLY (X_val, y_val), which are validation subjects
drawn from the training pool.
"""

from __future__ import annotations

import copy
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models.eegnet import EEGNet

logger = logging.getLogger(__name__)


def _device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def set_deterministic() -> None:
    """Bit-reproducible training on GPU (same seed, same device and library versions): deterministic
    cuDNN and cuBLAS, and ``torch.use_deterministic_algorithms`` (warn only: a few CUDA ops have no
    deterministic variant). Slower. Call before the first CUDA use of the process; batches come from
    a seeded ``torch.Generator`` in ``TorchPipeline.fit``, so no DataLoader seeding is needed."""
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def balanced_accuracy(y, pred) -> float:
    """Mean per-class recall over the classes present in ``y``."""
    y, pred = np.asarray(y), np.asarray(pred)
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


class TorchPipeline:
    """Generic CNN trainer. Best epoch: lowest validation loss (acc as tiebreak), or with
    ``select="bal_acc"`` the highest validation balanced accuracy (loss as tiebreak); use the latter
    when training and validation class priors differ (e.g. SMOTE-balanced training, imbalanced validation)."""

    def __init__(self, build, epochs=50, lr=1e-3, batch_size=64, seed=0, weight_decay=0.0,
                 device=None, max_norm=False, select="loss", log_every=0, patience=None):
        if select not in ("loss", "bal_acc"):
            raise ValueError(f"select must be 'loss' or 'bal_acc', got {select!r}")
        if patience is not None and patience < 1:
            raise ValueError(f"patience must be >= 1 or None, got {patience}")
        self.select = select
        self.log_every = log_every   # >0: log training progress every log_every epochs
        self.build, self.epochs, self.lr, self.bs = build, epochs, lr, batch_size
        self.seed, self.wd, self.max_norm = seed, weight_decay, max_norm
        # early stopping: stop after ``patience`` epochs without a better validation key; the
        # restored weights are still those of the best epoch. None = train all ``epochs`` (old behaviour).
        self.patience = patience
        self.device = device or _device()
        self.model = None

    @staticmethod
    def _t(X):
        return torch.as_tensor(np.ascontiguousarray(X), dtype=torch.float32)

    def _eval(self, X, y):
        """``X`` and ``y`` may be arrays or tensors already on the device (fit passes tensors)."""
        self.model.eval()
        Xd = X if torch.is_tensor(X) else self._t(X)
        with torch.no_grad():
            logits = torch.cat([self.model(xb.to(self.device)) for xb in Xd.split(256)])
        yt = (y if torch.is_tensor(y) else torch.as_tensor(y)).to(self.device)
        self._last_bal = balanced_accuracy(yt.cpu().numpy(), logits.argmax(1).cpu().numpy())
        return nn.functional.cross_entropy(logits, yt).item(), (logits.argmax(1) == yt).float().mean().item()

    def fit(self, X_tr, y_tr, X_val, y_val):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        n_chans, n_times = X_tr.shape[1], X_tr.shape[2]
        n_classes = int(max(y_tr.max(), y_val.max())) + 1
        self.classes_ = np.arange(n_classes)   # logits columns are the labels 0..K-1
        self.model = self.build(n_chans, n_classes, n_times).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        # data moved to the device once (same values and order as per-batch copies, fewer transfers)
        Xt = self._t(X_tr).to(self.device)
        yt = torch.as_tensor(y_tr, dtype=torch.long).to(self.device)
        Xv = self._t(X_val).to(self.device)
        yv = torch.as_tensor(y_val, dtype=torch.long).to(self.device)
        g = torch.Generator().manual_seed(self.seed)
        best, best_state, best_key = (np.inf, 0.0), None, None
        hist = []
        self.stopped_epoch_ = None
        for ep in range(self.epochs):
            self.model.train()
            tl, tc, tn = 0.0, 0, 0
            for idx in torch.randperm(len(Xt), generator=g).split(self.bs):
                if len(idx) < 2:
                    continue
                idx = idx.to(self.device)
                out = self.model(Xt[idx])
                yb = yt[idx]
                loss = nn.functional.cross_entropy(out, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if hasattr(self.model, "apply_max_norm"):
                    self.model.apply_max_norm()
                tl += loss.item() * len(idx); tc += (out.argmax(1) == yb).sum().item(); tn += len(idx)
            lr = opt.param_groups[0]["lr"]
            sched.step()
            vl, va = self._eval(Xv, yv)
            vb = self._last_bal
            hist.append(dict(epoch=ep, train_loss=tl / max(tn, 1), train_acc=tc / max(tn, 1),
                             val_loss=vl, val_acc=va, val_bal_acc=vb, lr=lr))
            if self.log_every and ((ep + 1) % self.log_every == 0 or ep + 1 == self.epochs):
                logger.info("epoch %d/%d train_loss=%.3f train_acc=%.2f val_loss=%.3f val_acc=%.2f lr=%.1e",
                            ep + 1, self.epochs, tl / max(tn, 1), tc / max(tn, 1), vl, va, lr)
            key = (vl, -va) if self.select == "loss" else (-vb, vl)
            if best_key is None or key < best_key:
                best_key, best, best_state = key, (vl, va), copy.deepcopy(self.model.state_dict())
                self.best_epoch_ = ep
            elif self.patience is not None and ep - self.best_epoch_ >= self.patience:
                self.stopped_epoch_ = ep
                if self.log_every:
                    logger.info("early stop at epoch %d: no better validation for %d epochs",
                                ep + 1, self.patience)
                break
        if self.log_every:
            logger.info("best epoch %d (val_loss=%.3f, val_acc=%.2f)", self.best_epoch_ + 1, *best)
        self.model.load_state_dict(best_state)
        self.val_loss_, self.val_acc_ = best
        self.history_ = pd.DataFrame(hist)  # per-epoch curves (train metrics are running means over the epoch)
        return self

    def predict_proba(self, X):
        self.model.eval()
        with torch.no_grad():
            out = torch.cat([self.model(xb.to(self.device)) for xb in self._t(X).split(256)])
        return out.softmax(1).cpu().numpy()


def eegnet(max_norm: bool, f1=8, d=2, temp_kernel=80, dropout_rate=0.5, **kw):
    def build(c, k, t):
        return EEGNet(chans=c, classes=k, time_points=t, use_max_norm=max_norm, f1=f1, f2=f1 * d, d=d,
                      temp_kernel=temp_kernel, dropout_rate=dropout_rate)
    return lambda seed: TorchPipeline(build, seed=seed, **kw)


def eegnet_transformer(F1=8, D=2, d_model=32, nhead=4, num_layers=2, dropout=0.5, **kw):
    from src.models.eegnet_transformer import SpatialEEGNetTransformer
    return lambda seed: TorchPipeline(
        lambda c, k, t: SpatialEEGNetTransformer(n_classes=k, channels=c, samples=t, F1=F1, D=D, d_model=d_model,
                                                 nhead=nhead, num_layers=num_layers, dropout=dropout),
        seed=seed, **kw)


def shallow(n_filters=40, drop_prob=0.5, **kw):
    from braindecode.models import ShallowFBCSPNet
    return lambda seed: TorchPipeline(
        lambda c, k, t: ShallowFBCSPNet(n_chans=c, n_outputs=k, n_times=t, final_conv_length="auto",
                                        n_filters_time=n_filters, n_filters_spat=n_filters, drop_prob=drop_prob),
        seed=seed, **kw)


def deep(**kw):
    from braindecode.models import Deep4Net
    return lambda seed: TorchPipeline(
        lambda c, k, t: Deep4Net(n_chans=c, n_outputs=k, n_times=t, final_conv_length="auto"),
        seed=seed, **kw)


class SklearnPipeline:
    """CSP+LDA or tangent space + LR. Validation data is unused (no checkpoints)."""

    uses_val = False

    def __init__(self, kind: str, seed: int = 0, n_components: int = 6, C: float = 1.0):
        self.kind, self.seed, self.n_components, self.C = kind, seed, n_components, C

    def fit(self, X_tr, y_tr, X_val=None, y_val=None):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        if self.kind == "csp_lda":
            from mne.decoding import CSP
            self.clf = make_pipeline(CSP(n_components=self.n_components, reg="ledoit_wolf", log=True),
                                     LinearDiscriminantAnalysis())
        elif self.kind == "ts_lr":
            from pyriemann.estimation import Covariances
            from pyriemann.tangentspace import TangentSpace
            self.clf = make_pipeline(Covariances(estimator="oas"), TangentSpace(metric="riemann"),
                                     LogisticRegression(C=self.C, max_iter=2000, random_state=self.seed))
        else:
            raise ValueError(self.kind)
        self.clf.fit(X_tr.astype(np.float64), y_tr)
        return self

    @property
    def classes_(self):   # labels of the predict_proba columns (classes seen in training)
        return self.clf.classes_

    def predict_proba(self, X):
        return self.clf.predict_proba(X.astype(np.float64))


class HeogLDA:
    """Horizontal-EOG proxy: (ch0 - ch1) averaged in ``n_bins`` time bins -> shrinkage LDA.
    Meant for X restricted to [F7, F8]."""

    uses_val = False

    def __init__(self, n_bins: int = 8, seed: int = 0):
        self.n_bins = n_bins

    def _feat(self, X):
        assert X.shape[1] == 2, "heog_lda expects exactly two channels (F7, F8)"
        d = (X[:, 0] - X[:, 1]).astype(np.float64)
        return np.stack([b.mean(1) for b in np.array_split(d, self.n_bins, axis=1)], axis=1)

    def fit(self, X_tr, y_tr, X_val=None, y_val=None):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        self.clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(self._feat(X_tr), y_tr)
        return self

    @property
    def classes_(self):
        return self.clf.classes_

    def predict_proba(self, X):
        return self.clf.predict_proba(self._feat(X))


# Filter bank of Ang et al. 2008 (nine 4 Hz bands, 4-40 Hz); the mu/beta variant keeps the bands
# inside the 7-30 Hz pass band of the default unified configs.
FBCSP_BANDS = tuple((lo, lo + 4.0) for lo in range(4, 40, 4))
FBCSP_BANDS_MU_BETA = tuple((lo, lo + 4.0) for lo in range(8, 32, 4))


class FBCSP:
    """
    Filter Bank CSP (Ang et al. 2008, IJCNN, doi:10.1109/IJCNN.2008.4634130; on BCI IV 2a/2b:
    Ang et al. 2012, Front Neurosci 6, doi:10.3389/fnins.2012.00039): each epoch is band-pass
    filtered per band (Butterworth, zero phase, within the epoch only, so no information crosses
    trials), CSP per band (MNE, Ledoit-Wolf, log-variance), the ``k_best`` features with the highest
    mutual information with the class (MIBIF without the CSP-pair rule, since MNE orders components
    by mutual information), shrinkage LDA. Validation data is unused. Multi-class through MNE CSP.
    """

    uses_val = False

    def __init__(self, seed: int = 0, sfreq: float = 160.0, bands=FBCSP_BANDS,
                 n_components: int = 6, k_best: int = 8, order: int = 4):
        # n_components=6 like csp_lda: with 4 of 6 channels MNE's multi-class CSP lost class
        # information on synthetic 4-class data (30% vs 100%), see tests/test_fbcsp_and_history.py
        self.seed, self.sfreq, self.bands = seed, sfreq, tuple(bands)
        self.n_components, self.k_best, self.order = n_components, k_best, order

    def _bank(self, X):
        from scipy.signal import butter, sosfiltfilt
        nyq = self.sfreq / 2
        out = []
        for lo, hi in self.bands:
            sos = butter(self.order, [lo, min(hi, 0.99 * nyq)], btype="band", fs=self.sfreq,
                         output="sos")
            out.append(sosfiltfilt(sos, X.astype(np.float64), axis=-1))
        return out

    def _features(self, X):
        return np.hstack([csp.transform(xb) for csp, xb in zip(self.csps_, self._bank(X))])

    def fit(self, X_tr, y_tr, X_val=None, y_val=None):
        from mne.decoding import CSP
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.feature_selection import mutual_info_classif
        k = min(self.n_components, X_tr.shape[1])
        self.csps_ = [CSP(n_components=k, reg="ledoit_wolf", log=True).fit(xb, y_tr)
                      for xb in self._bank(X_tr)]
        F = np.hstack([c.transform(xb) for c, xb in zip(self.csps_, self._bank(X_tr))])
        mi = mutual_info_classif(F, y_tr, random_state=self.seed)
        self.selected_ = np.argsort(mi)[::-1][:min(self.k_best, F.shape[1])]
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.clf_ = lda.fit(F[:, self.selected_], y_tr)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba(self, X):
        return self.clf_.predict_proba(self._features(X)[:, self.selected_])


def make_registry(epochs: int = 50, device=None, log_every: int = 0, patience: int | None = None,
                  weight_decay: float = 0.0, sfreq: float = 160.0) -> dict:
    """Deep pipelines get ``epochs`` (maximum), early-stopping ``patience`` and L2 ``weight_decay``
    (Adam); defaults reproduce the earlier runs (all epochs, no weight decay)."""
    kw = dict(epochs=epochs, device=device, log_every=log_every, patience=patience,
              weight_decay=weight_decay)
    return {
        "eegnet": eegnet(False, **kw),
        "eegnet_maxnorm": eegnet(True, **kw),
        "shallow": shallow(**kw),
        "eegnet_transformer": eegnet_transformer(**kw),
        "deep": deep(**kw),
        "csp_lda": lambda seed: SklearnPipeline("csp_lda", seed),
        "ts_lr": lambda seed: SklearnPipeline("ts_lr", seed),
        # fewer CSP filters: 2 for 3-channel montages (bipolar3), 4 for common22 (docs/datasets.md)
        "csp_lda_k2": lambda seed: SklearnPipeline("csp_lda", seed, n_components=2),
        "csp_lda_k4": lambda seed: SklearnPipeline("csp_lda", seed, n_components=4),
        "heog_lda": lambda seed: HeogLDA(seed=seed),
        # filter bank CSP: all nine bands (wide-band configs) or the mu/beta bands (7-30 Hz)
        "fbcsp": lambda seed: FBCSP(seed=seed, sfreq=sfreq),
        "fbcsp_mu_beta": lambda seed: FBCSP(seed=seed, sfreq=sfreq, bands=FBCSP_BANDS_MU_BETA),
    }


class ShuffledLabels:
    """Null control: the wrapped pipeline is fitted on randomly permuted training and validation
    labels; test labels and predictions are untouched. Any accuracy clearly above chance then comes
    from the evaluation itself (test information reaching training, selection or preprocessing), not
    from the EEG. The permutation depends only on ``seed`` and the labels given to ``fit``, so a
    resumed (fold, seed) unit gets the same one. Everything else is delegated to the wrapped
    pipeline (classes_, history_, model, uses_val, ...)."""

    def __init__(self, pipe, seed: int = 0):
        self.pipe, self.seed = pipe, seed

    def fit(self, X_tr, y_tr, X_val=None, y_val=None):
        rng = np.random.RandomState(self.seed + 7919)
        y_tr = rng.permutation(np.asarray(y_tr))
        if y_val is not None and len(y_val):
            y_val = rng.permutation(np.asarray(y_val))
        self.pipe.fit(X_tr, y_tr, X_val, y_val)
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)

    def __getattr__(self, name):
        if name == "pipe":   # not yet set (e.g. during unpickling)
            raise AttributeError(name)
        return getattr(self.pipe, name)


def shuffled_registry(reg: dict) -> dict:
    """Every factory of ``reg`` wrapped in ShuffledLabels (same seed as the model)."""
    return {k: (lambda f: (lambda seed: ShuffledLabels(f(seed), seed)))(f) for k, f in reg.items()}
