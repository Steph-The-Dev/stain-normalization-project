# Diagnosis: why does hospital 1 drop with the filter for black pixels?
# Run as a new cell in notebook 1, after the cells up to "Load and inspect the data" have run (wds, meta).
# Compares reference and stain parameters per slide without filter (stain_params.pkl) and with filter (stain_params_dark.pkl)
# and shows patches from hospital 1: raw, old Macenko, new Macenko.
old = tl.load_pickle("results/stain_params.pkl")
new = tl.load_pickle("results/stain_params_dark.pkl")
fmt = lambda p: f"H {p.angles_deg()[0]:5.1f}°  E {p.angles_deg()[1]:5.1f}°  Hmax {p.maxC[0]:.2f}  Emax {p.maxC[1]:.2f}"
print("Reference without filter:", fmt(old["ref"]))
print("Reference with filter:   ", fmt(new["ref"]))

rows = []
for s in sorted(new["slide_params"]):
    h = int(np.bincount(meta["hospital"][meta["slide"] == s]).argmax())
    po, pn = old["slide_params"].get(s), new["slide_params"].get(s)
    if po is None or pn is None:
        continue
    rows.append({"slide": s, "hospital": h,
                 "H_angle_old": po.angles_deg()[0], "H_angle_new": pn.angles_deg()[0],
                 "E_angle_old": po.angles_deg()[1], "E_angle_new": pn.angles_deg()[1],
                 "Hmax_old": po.maxC[0], "Hmax_new": pn.maxC[0],
                 "Emax_old": po.maxC[1], "Emax_new": pn.maxC[1]})
comp = pd.DataFrame(rows).round(2)
comp.to_csv("results/nb1_filter_comparison.csv", index=False)
display(comp.groupby("hospital").mean(numeric_only=True).drop(columns="slide").round(2))

# Share of very dark pixels (brightest channel < 30) per hospital, from 200 patches each
rng = np.random.default_rng(5)
dark = []
for h in range(5):
    idx = rng.choice(np.where(meta["hospital"] == h)[0], 200, replace=False)
    frac = np.mean([(tl.load_image(wds, i).reshape(-1, 3).max(axis=1) < 30).mean() for i in idx])
    dark.append({"hospital": h, "dark_pixel_share_%": round(100 * frac, 3)})
display(pd.DataFrame(dark))

# Images: hospital 1, 6 patches – top raw, middle Macenko without filter, bottom with filter
idx = rng.choice(np.where(meta["hospital"] == 1)[0], 6, replace=False)
fig, ax = plt.subplots(3, 6, figsize=(12, 6.4))
for j, i in enumerate(idx):
    img = tl.load_image(wds, i); s = int(meta["slide"][i])
    ax[0, j].imshow(img)
    ax[1, j].imshow(sl.macenko_apply(img, old["slide_params"][s], old["ref"]))
    ax[2, j].imshow(sl.macenko_apply(img, new["slide_params"][s], new["ref"]))
for a in ax.ravel():
    a.axis("off")
for r, t in enumerate(["raw", "no filter", "with filter"]):
    ax[r, 0].text(-20, 48, t, rotation=90, va="center")
plt.suptitle("Hospital 1"); plt.tight_layout(); plt.savefig("results/nb1_filter_hospital1.png", dpi=150); plt.show()
