mods = ["sklearn", "xgboost", "lightgbm", "pmdarima", "torch", "tensorflow"]
for m in mods:
    try:
        x = __import__(m)
        v = getattr(x, "__version__", "")
        print(f"{m:12} OK  {v}")
    except Exception:
        print(f"{m:12} MISSING")
