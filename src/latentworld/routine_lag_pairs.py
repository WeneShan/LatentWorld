"""Learn candidate-pair compatibility from nearby inspections when simultaneous evidence is scarce."""
import torch
from torch import nn

from .routine_pair_flow import PairRoutineForecaster, SPARSE_MAX_PAIR_CHECKS


LAGS = (1, 2, 3)


def lag_features(frame, checked, periods):
    """Pool each time gap in both object orders, within one public redraw period."""
    features, counts = [], []
    for lag in LAGS:
        same_period = (periods[:, :-lag] == periods[:, lag:]) & (periods[:, :-lag] >= 0)
        newer = frame[..., :-lag, :] * same_period[:, None, None, :, None]
        cross = torch.einsum('biatd,bjctd->bijacd', newer, frame[..., lag:, :])
        cross = cross + cross.permute(0, 2, 1, 4, 3, 5)
        n = torch.einsum('bit,bjt->bij', checked[..., :-lag]*same_period[:, None], checked[..., lag:])
        n = n + n.transpose(1, 2)
        mean = cross / n.clamp_min(1)[..., None, None, None]
        features.extend((mean, n.log1p()[..., None, None, None].expand_as(mean[..., :1])))
        counts.append(n)
    return torch.cat(features, dim=-1), torch.stack(counts).sum(0)


class LaggedPairForecaster(PairRoutineForecaster):
    uses_inspection_periods = True

    def __init__(self, width, history, node_dim=48):
        super().__init__(width, history, node_dim)
        inputs = len(LAGS) * (1 + self.frame[-1].out_features)
        self.lag_score = nn.Sequential(nn.Linear(inputs, width//2), nn.SiLU(), nn.Linear(width//2, 1))
        nn.init.zeros_(self.lag_score[-1].weight)
        nn.init.zeros_(self.lag_score[-1].bias)

    def relation_scores(self, keys, frame, inspected, periods):
        base = super().relation_scores(keys, frame, inspected, periods)
        if periods is None:
            raise ValueError('Lagged inspection features require public redraw periods')
        features, count = lag_features(frame, inspected, periods)
        simultaneous = torch.einsum('bit,bjt->bij', inspected, inspected)
        available = (simultaneous <= SPARSE_MAX_PAIR_CHECKS) & (count > 0)
        return base + self.lag_score(features).squeeze(-1) * available[..., None, None]
