import joblib
import numpy as np
from pathlib import Path

# Folder holding this file and the saved scalers, regardless of where Python was started.
SCALER_DIR = Path(__file__).resolve().parent

PRODUCTS = ['FOODS_1', 'FOODS_2', 'FOODS_3', 'HOBBIES_1', 'HOBBIES_2', 'HOUSEHOLD_1', 'HOUSEHOLD_2']

# Fitted in ppo-order-model-pretrain.ipynb.
#   input : [fc_demand, stock, on_transit, low_price_0..2, prem_price_0..2]  PowerTransformer -> StandardScaler
#   action: [low_n_0..2, prem_n_0..2]  lots ordered per supplier and tier         MinMaxScaler -> [-1, 1]
#   reward: [-(purchase cost + price*wastage + price*unserved footfall)]          MinMaxScaler -> [-1, 0]
pkl_file = {
    product: {
        'input':  [SCALER_DIR/f'order_input_pt_{product}.pkl', SCALER_DIR/f'order_input_ss_{product}.pkl'],
        'action': [SCALER_DIR/f'order_action_mm_{product}.pkl'],
        'reward': [SCALER_DIR/f'order_output_mm_{product}.pkl'],
    }
    for product in PRODUCTS
}


class CustomScalerOrder:
    """Scale / re-scale the ordering agent's state, action and reward, per product.

    Each method takes one row (1-D) or a batch (2-D) and returns the same shape.
    inverse=False: raw -> scaled.  inverse=True: scaled -> raw.
    """

    def __init__(self, files=pkl_file, clip=5.0):
        self.clip = clip       # bound on scaled inputs (standardized, so +-5 sd)
        self.pkl = {
            product: {part: [joblib.load(f) for f in paths] for part, paths in parts.items()}
            for product, parts in files.items()
        }

    @staticmethod
    def _apply(transformers, x, inverse=False):
        x = np.asarray(x, dtype=np.float64)
        single = x.ndim == 1
        if single:
            x = x.reshape(1, -1)
        if inverse:
            for t in reversed(transformers):     # undo in the opposite order
                x = t.inverse_transform(x)
        else:
            for t in transformers:
                x = t.transform(x)
        return x[0] if single else x

    def input_scaler(self, product, x, inverse=False):
        """State x = [fc_demand, stock, on_transit, low_price_0..2, prem_price_0..2], shape (9,) or (n, 9).

        fc_demand = forecast total demand over the order window, forecast(window=W).sum(): in
        pretraining the logged policy's window (TBS surge 2*lead_min + 1, newsvendor decision
        period), in PPO training 14 days.

        Forward: PowerTransformer -> StandardScaler, clipped to +-clip. Inverse: back to raw units.
        """
        if inverse:
            return self._apply(self.pkl[product]['input'], x, inverse=True)
        out = self._apply(self.pkl[product]['input'], x)
        return np.clip(out, -self.clip, self.clip).astype(np.float32)

    def action_scaler(self, product, a, inverse=False):
        """Action a = [low_n_0..2, prem_n_0..2] (lots per supplier and tier), shape (6,) or (n, 6).

        Forward: lots -> [-1, 1] (0 lots -> -1). Inverse: actor output -> whole, non-negative lots.
        """
        if inverse:
            a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
            lots = self._apply(self.pkl[product]['action'], a, inverse=True)
            return np.rint(lots).clip(min=0).astype(int)
        return self._apply(self.pkl[product]['action'], a).astype(np.float32)

    def reward_scaler(self, product, r, inverse=False):
        """Reward r = -(purchase cost + price*wastage + price*unserved footfall): a scalar or array.

        Forward: worst logged day -> -1, zero cost -> 0. Inverse: back to currency.
        """
        r = np.asarray(r, dtype=np.float64)
        out = self._apply(self.pkl[product]['reward'], r.reshape(-1, 1), inverse=inverse).reshape(r.shape)
        return out if inverse else out.astype(np.float32)
