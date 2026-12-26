import math
def check_keys(data, required, optional=(), where="cure"):
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a TOML table")
    missing = set(required) - data.keys()
    unknown = data.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"{where}: missing={sorted(missing)}, unknown={sorted(unknown)}")

def real(value, label, *, positive=False):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{label}: expected a finite number")
    if positive and value <= 0:
        raise ValueError(f"{label}: expected a positive number")
    return float(value)
