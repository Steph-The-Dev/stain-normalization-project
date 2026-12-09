# Check: does hospital 1 have dark gray instead of black areas (raised black level) that the filter at 30 misses?
# Run as a new cell in notebook 1 once the data are loaded (wds, meta). No training, about 1–2 minutes.
rng = np.random.default_rng(0)

# 1) How are the darkest pixels distributed? Share of pixels by brightest channel, 300 patches per hospital
rows = []
for h in range(5):
    idx = rng.choice(np.where(meta["hospital"] == h)[0], 300, replace=False)
    px = np.concatenate([tl.load_image(wds, i).reshape(-1, 3) for i in idx])
    mx = px.max(axis=1)
    dark_px = px[mx < 60]
    rows.append({"hospital": h,
                 "<30 (%)": 100 * (mx < 30).mean(), "30–45 (%)": 100 * ((mx >= 30) & (mx < 45)).mean(),
                 "45–60 (%)": 100 * ((mx >= 45) & (mx < 60)).mean(),
                 "RGB of pixels <60": str(dark_px.mean(axis=0).round(0)) if len(dark_px) else "–",
                 "colorfulness (max−min) <60": (dark_px.max(axis=1) - dark_px.min(axis=1)).mean().round(1) if len(dark_px) else None})
display(pd.DataFrame(rows).round(3))

# 2) H vector of the hospital 1 slides at different thresholds (same 32 patches per slide as in the notebook)
slides1 = np.unique(meta["slide"][meta["hospital"] == 1])
res = []
for t in [None, 30, 45, 60, 80]:
    params = tl.fit_slide_params(wds, meta, slides=slides1, k=32, verbose=False, dark_thresh=t)
    for s, p in params.items():
        res.append({"threshold": 0 if t is None else t, "slide": s,
                    "H_angle": p.angles_deg()[0], "Hmax": p.maxC[0]})
res = pd.DataFrame(res)
print("H angle (°) per slide and threshold – normal is 10–16°:")
display(res.pivot(index="slide", columns="threshold", values="H_angle").round(1))
print("H intensity per slide and threshold – normal is 1.5–2.5:")
display(res.pivot(index="slide", columns="threshold", values="Hmax").round(2))
res.to_csv("results/check_black_level_hospital1.csv", index=False)
