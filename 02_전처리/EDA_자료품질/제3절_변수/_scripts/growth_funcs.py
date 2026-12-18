# 최종 코드(code_frozen/food2c_20261113/lst/wxfeat.py)의 생장식 함수·계수를 글자 그대로 옮김(그림용 곡선 계산만 - 바꾸지 않음).
import numpy as np

SILVA = {"Tmin": -1.273, "Topt": 37.26, "Tmax": 45.12,
         "pHmin": 4.303, "pHopt": 7.085, "pHmax": 9.483,
         "awmin": 0.894, "awopt": 0.995, "awmax": 1.00,
         "mu_opt": 0.409}
TIEN = {"scottA": {"b0": -6.023, "b1": 19.00, "b2": -3.049, "b3": 7514.0, "Tmin": 0.4164,
                   "b4": 4.635, "awmin": 0.9142, "b5": 141.0, "b6": 240.2, "pHmin": 3.350},
        "L5": {"b0": -25.36, "b1": 44.12, "b2": -7.022, "b3": 10257.0, "Tmin": -1.623,
               "b4": 8.951, "awmin": 0.9152, "b5": 291.8, "b6": 704.1, "pHmin": 3.350}}
TIEN_FIXED = {"d": 0.536, "Tmax": 48.0}
IVANEK = {"b0": -1.79, "b1": 0.13, "lag": 2}


def _cardinal(x, lo, opt, hi, square: bool):
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if square:
            f = (x - hi) * (x - lo) ** 2 / ((opt - lo) * ((opt - lo) * (x - opt) - (opt - hi) * (opt + lo - 2.0 * x)))
        else:
            f = (x - hi) * (x - lo) / ((opt - lo) * (x - opt) - (opt - hi) * (lo - x))
    f = np.where((x > lo) & (x < hi), f, 0.0)
    return np.where(np.isnan(x), np.nan, f)


def gamma_T(theta):
    return _cardinal(theta, SILVA["Tmin"], SILVA["Topt"], SILVA["Tmax"], square=True)


def gamma_aw(aw):
    return _cardinal(aw, SILVA["awmin"], SILVA["awopt"], SILVA["awmax"], square=True)


def gamma_pH(ph):
    return _cardinal(ph, SILVA["pHmin"], SILVA["pHopt"], SILVA["pHmax"], square=False)


def mu_max(theta, aw, ph):
    return SILVA["mu_opt"] * gamma_T(theta) * gamma_pH(ph) * gamma_aw(aw)


def _sigmoid(z):
    with np.errstate(over="ignore", invalid="ignore"):
        return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def tien_P(theta, aw, ph, strain: str):
    c = TIEN[strain]
    th, aw, ph = np.broadcast_arrays(np.asarray(theta, np.float64), np.asarray(aw, np.float64),
                                     np.asarray(ph, np.float64))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        a1 = th - c["Tmin"]
        a2 = 1.0 - np.exp(TIEN_FIXED["d"] * (th - TIEN_FIXED["Tmax"]))
        a3 = aw - c["awmin"]
        a4 = 1.0 - 10.0 ** (c["pHmin"] - ph)
        L = np.log(a1)
        v = np.log(a4)
        z = (c["b0"] + c["b1"] * L + c["b2"] * L ** 2 + c["b3"] * np.log(a2)
             + c["b4"] * np.log(a3) + c["b5"] * v + c["b6"] * v ** 2)
        p = _sigmoid(z)
    ok = (a1 > 0) & (a2 > 0) & (a3 > 0) & (a4 > 0)
    p = np.where(ok, p, 0.0)
    return np.where(np.isnan(th) | np.isnan(aw) | np.isnan(ph), np.nan, p)


def ivanek_P(rain_lag2):
    return _sigmoid(IVANEK["b0"] + IVANEK["b1"] * np.asarray(rain_lag2, dtype=np.float64))
