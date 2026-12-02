"""Elastic-net binary logistic regression on a preprocessed design matrix."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin


class ElasticLogit(ClassifierMixin, BaseEstimator):
    def __init__(self, C=1., l1_ratio=.5):
        self.C = C
        self.l1_ratio = l1_ratio

    def fit(self, X, y):
        X = np.ascontiguousarray(X)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        l1, l2 = self.l1_ratio / self.C, (1-self.l1_ratio) / self.C

        def objective(theta):
            # Write each coefficient as positive part minus negative part.
            # The L1 penalty is linear in the two nonnegative parts.
            w = theta[1:1+p] - theta[1+p:]
            z = X @ w + theta[0]
            residual = expit(z) - y
            loss = np.logaddexp(0, (1-2*y)*z).sum()
            grad = X.T @ residual + l2*w
            return ((loss + l1*theta[1:].sum() + .5*l2*(w@w))/n,
                    np.r_[residual.sum(),grad+l1,-grad+l1]/n)

        start = np.zeros(2*p+1)
        start[0] = np.log(y.mean()/(1-y.mean()))
        result = minimize(objective,start,jac=True,method="L-BFGS-B",
                          bounds=[(None,None)]+[(0,None)]*(2*p),
                          options={"ftol":1e-12,"gtol":1e-7,"maxiter":2500})
        if not result.success:
            raise RuntimeError(result.message)
        self.classes_ = np.array([0,1])
        self.n_features_in_ = p
        self.coef_ = (result.x[1:1+p]-result.x[1+p:])[None,:]
        self.intercept_ = result.x[:1]
        return self

    def predict_proba(self,X):
        prob = expit(X @ self.coef_[0] + self.intercept_[0])
        return np.column_stack([1-prob,prob])
