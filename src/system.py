"""Fixed nonlinear system and centered residual policy for Publication 03.

The controller equations, float conversions, and deterministic SAC inference
match the original neural_lyapunov_initial_training.py definitions.
Load only the supplied, trusted model.
"""
from pathlib import Path
import numpy as np
from scipy.linalg import solve_discrete_are

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "residual_sac_nonlinear_100k.zip"
CHECKPOINT_PATH = ROOT / "models" / "neural_reoptimization_best.pt"
A = np.array([[1.0, 0.1], [0.0, 1.0]])
B = np.array([[0.0], [0.1]])
Q = np.diag([1.0, 0.1])
R = np.array([[0.01]])
ALPHA = 0.05
TOL = 1e-8
SEARCH_CAP = 900.0

def nonlinear_term_np(x):
    p = x[..., 0]
    out = np.zeros_like(x)
    out[..., 1] = 0.02 * p**3
    return out

class FixedResidualController:
    def __init__(self, model_path=MODEL_PATH):
        import torch
        from stable_baselines3 import SAC
        # Same initialization and numerical LQR design as the source script.
        np.random.seed(0)
        torch.manual_seed(0)
        self.A, self.B = A, B
        self.P = solve_discrete_are(A, B, Q, R)
        self.K = np.linalg.solve(R + B.T @ self.P @ B, B.T @ self.P @ A)
        self.residual = SAC.load(str(model_path), device="cpu")
        self.du_origin = self.residual_policy_np(np.array([0.0, 0.0], dtype=np.float32))

    def residual_policy_np(self, x):
        x = np.asarray(x, dtype=np.float32)
        action, _ = self.residual.predict(x, deterministic=True)
        if x.ndim == 1:
            return float(action[0])
        return action[:, 0].astype(np.float64)

    def centered_residual_policy_np(self, x):
        return self.residual_policy_np(x) - self.du_origin

    def closed_loop_np(self, x):
        x = np.asarray(x, dtype=np.float64)
        du = self.centered_residual_policy_np(x)
        if x.ndim == 1:
            u = float(-(self.K @ x)[0]) + du
            return A @ x + B[:, 0] * u + nonlinear_term_np(x)
        u = (-(x @ self.K.T))[:, 0] + du
        return x @ A.T + u[:, None] * B[:, 0][None, :] + nonlinear_term_np(x)

def load_controller():
    return FixedResidualController()

def load_checkpoint(path=CHECKPOINT_PATH):
    # The supplied checkpoint is trusted. Its dictionary contains a state dict
    # and shape/selection metadata. Never load untrusted pickle checkpoints.
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # versions before weights_only support
        return torch.load(path, map_location="cpu")
