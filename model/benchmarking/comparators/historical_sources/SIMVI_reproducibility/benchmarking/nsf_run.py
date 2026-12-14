import gc
import numpy as np
import tensorflow as tf

from models import sfh
from utils import misc, training
from utils.preprocess import anndata_to_train_val, prepare_datasets_tf


def nsf_getfactors(
    adata,
    num_epochs=1000,
    lik="gau",
    inducing_pts=500,
    n_factors=16,
    batch_size=512,
):
    """
    Train NSF-hybrid model and return:
        nsf_z: nonspatial factors, shape (N, L-T)
        nsf_s: spatial factors,    shape (N, T)

    This wrapper is designed to match the SIMVI benchmarking notebook.
    """

    tf.keras.backend.clear_session()
    gc.collect()

    # 1) preprocess exactly through official NSF utilities
    Dtr, Dval = anndata_to_train_val(
        adata,
        layer=None,
        nfeat=None,
        train_frac=1.0,
        sz="constant",
        dtp="float32",
        flip_yaxis=False,
    )

    Dtrain_tf, Ntr, Dval_tf = prepare_datasets_tf(
        Dtr,
        Dval=Dval,
        shuffle=False,
        batch_size=batch_size,
    )

    X = Dtr["X"]
    Y = Dtr["Y"]
    sz = Dtr["sz"]
    idx = Dtr["idx"]

    N, J = Y.shape

    # 2) inducing points
    Z = misc.kmeans_inducing_pts(X, inducing_pts)

    # 3) hybrid dimensions
    L = n_factors
    T = int(np.ceil(L / 2))

    # 4) build model
    # keep lik='gau' and inducing_pts=500 as requested
    # increase nugget slightly for numerical stability
    fit = sfh.SpatialFactorizationHybrid(
        N=N,
        J=J,
        L=L,
        Z=Z,
        T=T,
        lik=lik,
        nonneg=True,
        nugget=1e-4,          # stability fix
        length_scale=0.1,
        disp="default",
        isotropic=True,
    )

    # 5) official init
    fit.init_loadings(
        Y,
        X=X,
        sz=sz,
        shrinkage=0.3,
    )

    # 6) trainer
    trainer = training.ModelTrainer(
        fit,
        lr=0.001,             # slightly smaller than benchmark default 0.01
    )

    trainer.train_model(
        Dtrain_tf,
        Ntr,
        Dval=None,
        S=3,
        verbose=True,
        num_epochs=num_epochs,
        ckpt_freq=50,
        kernel_hp_update_freq=10,
        status_freq=10,
        span=100,
        tol=5e-5,
        pickle_freq=None,
        lr_reduce=0.5,
        maxtry=10,
    )

    # 7) extract spatial factors
    F = fit.spat.sample_latent_GP_funcs(
        X,
        S=1,
        chol=False,
    ).numpy()[0]  # (T, N)

    nsf_s = np.exp(F.T).astype(np.float32)  # (N, T)

    # 8) extract nonspatial factors
    H = fit.nsp.sample_latent_factors(
        S=1,
        idx=idx,
        N=N,
    ).numpy()[0]  # (N, L-T)

    nsf_z = np.exp(H).astype(np.float32)    # (N, L-T)

    del trainer
    del fit
    gc.collect()

    return nsf_z, nsf_s