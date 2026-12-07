"""Artificial comparison models (Stage 2 onward): L2 logistic regression on pixels or on
non-numerical features, a total-luminance learner, and a rate-based mushroom-body
abstraction.  Stage 1's controls are within-circuit ablations and do not use these."""
from .logistic import LogisticL2, cv_logistic, fit_logistic, logistic_wald, predict_proba
from .rate_mb import RateMB

__all__ = ["LogisticL2", "cv_logistic", "fit_logistic", "logistic_wald", "predict_proba", "RateMB"]
