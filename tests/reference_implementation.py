"""The adapter as it was implemented in the experiment scripts of the paper (verbatim, only
generalized in input/output dimension). ``tests/test_reference_equivalence.py`` checks that the
released implementation reproduces it bit for bit."""

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def determine_K_max(z_train, threshold=0.99, min_K=8, max_K=120):
    n_components = min(z_train.shape[0], z_train.shape[1], max_K)
    pca = PCA(n_components=n_components, random_state=42); pca.fit(z_train)
    K = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), threshold) + 1)
    return max(min_K, min(K, max_K)), pca


class AblationAdapter(nn.Module):
    def __init__(self, d_in=192, K_max=50, bottleneck=128, pca=None, z_train_for_init=None):
        super().__init__()
        self.K_max = K_max
        self.pre_norm = nn.LayerNorm(d_in)
        self.shared = nn.Sequential(  # configurable bottleneck width
            nn.Linear(d_in, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, bottleneck), nn.GELU(),
        )
        self.col_heads = nn.ModuleList([nn.Linear(bottleneck, 1) for _ in range(K_max)])
        self.conf_net = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 1))
        self.s_min = 0.1
        if pca is not None and z_train_for_init is not None:
            self._pca_init(pca, z_train_for_init)

    @torch.no_grad()
    def _pca_init(self, pca, z_train):
        n_init = min(self.K_max, pca.components_.shape[0])
        self.eval()
        z_t = torch.tensor(z_train.astype('float32'))
        h_list = [self.shared(self.pre_norm(z_t[i:i+1024])).cpu() for i in range(0, len(z_t), 1024)]
        h_train = torch.cat(h_list, dim=0).numpy()
        zc = z_train - z_train.mean(axis=0, keepdims=True)
        lam = 1e-3
        bottleneck = h_train.shape[1]
        for k in range(n_init):
            sk = zc @ pca.components_[k]
            wk = np.linalg.solve(h_train.T @ h_train + lam * np.eye(bottleneck), h_train.T @ sk)
            wk = wk / (np.linalg.norm(wk) + 1e-8) * 0.1
            self.col_heads[k].weight.data = torch.tensor(wk, dtype=torch.float32).view(1, -1)
            self.col_heads[k].bias.data.zero_()

    def forward(self, z):
        h = self.shared(self.pre_norm(z))
        raw = torch.cat([head(h) for head in self.col_heads], dim=-1)
        cm, cs = raw.mean(0, keepdim=True), raw.std(0, keepdim=True) + 1e-8
        cols = (raw - cm) / cs
        qn = torch.norm(cols, dim=-1, keepdim=True)
        qn = qn / (qn.max() + 1e-8)
        conf = self.s_min + (1.0 - self.s_min) * torch.sigmoid(self.conf_net(qn))
        return torch.cat([conf * cols, conf], dim=-1), cols, conf * cols


def train_round(model, decoder, z_tr, epochs, orth_alpha=0.5):
    zt = torch.tensor(z_tr.astype('float32'))
    loader = DataLoader(TensorDataset(zt), batch_size=128, shuffle=True)
    opt = optim.AdamW(list(model.parameters()) + list(decoder.parameters()),
                      lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train(); decoder.train(); K = model.K_max
    for ep in range(epochs):
        for (z_b,) in loader:
            z_b = z_b.to('cpu').clone(); B = z_b.shape[0]
            _, cols, _ = model(z_b)
            ci = torch.zeros(B, K, device='cpu'); ci[:, :K] = cols
            zh = decoder(ci)
            Lr = (1 - (F.normalize(zh, dim=-1) * F.normalize(z_b, dim=-1)).sum(-1)).mean()
            if orth_alpha > 0 and K >= 2:
                cs = (cols - cols.mean(0)) / (cols.std(0) + 1e-8)
                corr = (cs.T @ cs) / (cs.shape[0] - 1)
                eye = torch.eye(K, device='cpu')
                L_decorr = ((corr - eye) ** 2).mean()
                loss = Lr + orth_alpha * L_decorr
            else:
                loss = Lr
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()


def run_reference(z_train, z_eval, d_in, epochs):
    """Train and evaluate exactly as ``scripts/run_ablation.py`` does."""
    set_seed(42)
    dyn_K, pca = determine_K_max(z_train)
    model = AblationAdapter(d_in=d_in, K_max=dyn_K, bottleneck=128, pca=pca, z_train_for_init=z_train)
    decoder = nn.Sequential(
        nn.Linear(dyn_K, 256), nn.GELU(),
        nn.Linear(256, 256), nn.GELU(),
        nn.Linear(256, d_in),
    )
    train_round(model, decoder, z_train, epochs)
    model.eval()
    with torch.no_grad():
        features, _, _ = model(torch.tensor(z_eval, dtype=torch.float32))
    return dyn_K, model, np.nan_to_num(features.numpy(), nan=0.0, posinf=0.0, neginf=0.0)
