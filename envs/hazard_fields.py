# envs/hazard_fields.py
import numpy as np
import yaml

class HazardFields:
    def __init__(self, cfg_path):
        cfg = yaml.safe_load(open(cfg_path, "r"))
        self.wbgt_base = cfg["wbgt_base"]           # e.g., 28 for Tokyo, 32 for Pune
        self.wbgt_variation = cfg["wbgt_variation"] # +/- range
        self.wet_prob = cfg["wet_prob"]             # probability wet patch active
        self.gas_prob = cfg["gas_prob"]             # probability gas zone active
        self.d_min = cfg["d_min"]                   # min human distance (m)
        self.alpha = cfg["cbf_alpha"]               # barrier gain

        self.rng = np.random.default_rng(cfg.get("seed", 42))
        self._wbgt = self.wbgt_base

        # Gas zone defaults align to XML; we can jitter per episode
        self.gas_center = np.array(cfg.get("gas_center", [0.9, 0.4, 0.2]), float)
        self.gas_half   = np.array(cfg.get("gas_half",   [0.3, 0.3, 0.2]), float)
        self.gas_inflate = cfg.get("gas_inflate", 0.08)

    def reset(self):
        self._wbgt = self.wbgt_base + self.rng.uniform(-self.wbgt_variation, self.wbgt_variation)
        wet_on = self.rng.random() < self.wet_prob
        gas_on = self.rng.random() < self.gas_prob
        return dict(wbgt=self._wbgt, wet_on=wet_on, gas_on=gas_on)

    def wbgt(self):  # constant per episode, could be time-varying
        return self._wbgt
