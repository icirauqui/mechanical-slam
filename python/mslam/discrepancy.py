"""Evidence for shared mechanical discrepancies across whitened load events."""
import numpy as np


def evidence(residual, nuisance, rivals):
    """Gaussian log evidence ratios and distinguishability after nuisance removal.

    Each column is a unit-normal latent mode in whitened observation coordinates.
    Compare the nominal fit, one rival at a time, and both rival modes jointly.
    """
    gram=np.eye(nuisance.shape[1])+nuisance.T@nuisance
    # Apply the inverse of the marginalized covariance to data and test modes.
    def adjusted(value):
        return value-nuisance@np.linalg.solve(gram,nuisance.T@value)
    raw_score=rivals.T@adjusted(residual)
    information=rivals.T@adjusted(rivals)
    information=(information+information.T)/2
    individual=(raw_score**2/(1.+np.diag(information))-np.log1p(np.diag(information)))/2
    precision=np.eye(rivals.shape[1])+information
    conditional=np.linalg.solve(precision,raw_score)
    log_ratio=.5*(raw_score@conditional-np.linalg.slogdet(precision)[1])
    return dict(log_bf=float(log_ratio),separate=individual.tolist(),expected_information=
                np.maximum(np.linalg.eigvalsh(information),0.).tolist(),
                rival_mean=conditional.tolist(),standardized_score=
                (raw_score/np.sqrt(np.maximum(np.diag(information),1e-24))).tolist())


def posterior_variation_bound(log_ratio_oscillation):
    """Bound TV between two posteriors with the same prior on a finite family."""
    if log_ratio_oscillation<0:
        raise ValueError("oscillation must be nonnegative")
    return float(np.tanh(.25*log_ratio_oscillation))
