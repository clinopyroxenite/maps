"""
build_data.py - builds every data file the scrolling page (index.html) needs.

WHAT THIS SCRIPT DOES, IN ORDER (read this first):
  1. Reads the census tract shapes (small neighbourhood-sized areas) and the census demographics.
  2. Reads the data center sites and works out which census tract each site sits in.
  3. Groups the sites into "regions" in THREE different ways, to show that the way you draw
     the boundary changes the answer:
        a) "Geographer"  - circles we drew by eye around big metro areas   (column rg)
        b) K-means       - forces every site into one of K groups          (column km)
        c) DBSCAN        - groups only where sites are crowded together,
                           and leaves isolated sites as "noise"            (columns db1, db2, db3)
  4. For each method, looks up who lives in the census tracts that contain its sites.
  5. Draws noise zones (400 ft up to 1 mile) around each site and estimates who lives inside them.
  6. Builds the tract cartogram (circles sized by capacity).
  7. Writes everything to data/*.geojson and data/stats.json for index.html to display.

Needs: numpy, pandas, scipy, scikit-learn, matplotlib (pip install them). No geopandas needed.

Folder layout it expects (set DATA_DIR below or run from that folder):
  data_center_update.csv, ACSDP5Y2024_DP02-Data.csv, ACSDP5Y2024_DP03-Data.csv,
  ACSDP5Y2024_DP05-Data.csv, cb_2025_us_tract_500k.shp/.dbf
Writes ./data/*.geojson and ./data/stats.json
"""
import os, json, struct
import numpy as np, pandas as pd
from matplotlib.path import Path
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans, DBSCAN

DATA_DIR = os.environ.get("DATA_DIR", ".")
OUT = os.path.join(os.environ.get("OUT_DIR", "."), "data")
os.makedirs(OUT, exist_ok=True)
P = lambda f: os.path.join(DATA_DIR, f)
R_EARTH = 6371.0088

# =============================================================================================
# SETTINGS WE CHOSE (these are judgment calls, not "correct" answers - changing them is the point!)
# =============================================================================================

# K-MEANS: how many groups to split the sites into.
#   K-means does not discover the number of groups, we have to tell it. We use 25.
#   Why 25? It is a judgment call, NOT the result of a statistical test. It is a little more than the
#   19 hand-drawn geographer regions below, so the two maps are comparable in size, with some extra
#   because K-means must also give every rural, isolated site a group.
KMEANS_K = 25

# DBSCAN: two numbers control it. We run it 3 times to show how unstable it is.
#   eps          = how close (in km) two sites must be to count as neighbours.
#   min_samples  = how many sites must be crowded together before DBSCAN calls it a cluster.
#   Any site that is not part of a crowded group is labelled "noise" (-1) and is not placed anywhere.
#
#   The three states, from testing a range of values on our data (4,399 sites):
#     (1 km, 10)   TOO STRICT. 80 clusters, but 2,454 sites (56%) become noise. Only the tightest
#                  knots survive. 1 km is about the size of a single large campus or a few city blocks.
#     (8 km, 10)   MIDDLE. 85 clusters, 1,247 sites (28%) noise. About the width of a metro suburb, so
#                  a campus cluster like Ashburn, VA counts as one group. This is our "reasonable"
#                  setting, used for the main DBSCAN map. It is not proven best, just a sensible middle.
#     (400 km, 5)  TOO LOOSE. The whole country collapses into 2 giant clusters and only 3 sites are
#                  left as noise. We use min_samples 5 here because at this distance almost every site
#                  has many neighbours anyway.
#   min_samples = 10 means a pair or trio of sites near each other is NOT a "cluster" - it takes at
#   least 10, so a cluster looks like a real data center market. Again a choice, not a rule.
#   Between 1 km and 10 km the NUMBER of clusters hardly changes (about 80), but the amount of noise
#   changes a lot: that is exactly why "how many clusters" alone hides how unstable the method is.
DBSCAN_STATES = [(1, 10), (8, 10), (400, 5)]   # (eps km, min_samples): too small / moderate / too large
# "GEOGRAPHER" REGIONS: what a person would draw by looking at the map.
#   We drew circles by eye around the obvious metro areas (name, centre latitude, centre longitude, radius in km).
#   Radii are 40-70 km: bigger (70) for huge metros like Dallas, Chicago and New York, smaller (40) for
#   small ones like Las Vegas. They are eyeballed placeholders, so redraw them if your group disagrees.
#   Any site inside a circle gets that region; sites outside every circle are "left out" (-1).
REGIONS = [
    ("Northern Virginia", 38.95, -77.45, 50), ("Dallas-Fort Worth", 32.85, -97.0, 70),
    ("Phoenix", 33.4, -112.0, 55), ("Silicon Valley", 37.4, -121.95, 55),
    ("Atlanta", 33.8, -84.4, 60), ("Chicago", 41.85, -88.0, 70), ("Columbus", 40.0, -83.0, 50),
    ("Portland-Hillsboro", 45.55, -122.85, 45), ("Houston", 29.8, -95.4, 60),
    ("Salt Lake City", 40.75, -111.95, 50), ("Las Vegas", 36.2, -115.1, 40),
    ("New York-New Jersey", 40.75, -74.3, 70), ("Los Angeles", 34.0, -118.2, 65),
    ("Denver", 39.7, -105.0, 50), ("Seattle", 47.5, -122.2, 45), ("San Antonio", 29.45, -98.5, 45),
    ("Quincy WA", 47.2, -119.85, 40), ("Charlotte", 35.2, -80.85, 45), ("Minneapolis", 44.95, -93.3, 45),
]
# NOISE-ZONE BUFFERS (distances come from our project plan, they are not a sound model):
#   inner zone = 400 ft (about 120 m) around every site.
#   outer zone = from 0.25 mile (small sites) up to 1 mile (the biggest sites), growing with capacity.
#   The middle ring is halfway between the two.
FT, MILE = 0.3048, 1609.344
R_INNER = 400 * FT

# ---------------------------------------------------------------- shapefile reader
def read_dbf(path):
    d = open(path, "rb").read()
    n, hl, rl = struct.unpack("<IHH", d[4:12])
    fields, i = [], 32
    while d[i] != 0x0D:
        fields.append((d[i:i + 11].split(b"\0")[0].decode(), d[i + 16])); i += 32
    rows, off = [], hl
    for _ in range(n):
        rec, p, row = d[off:off + rl], 1, {}
        for name, ln in fields:
            row[name] = rec[p:p + ln].decode("latin-1").strip(); p += ln
        rows.append(row); off += rl
    return pd.DataFrame(rows)

def read_shp(path):
    d = open(path, "rb").read()
    off, shapes = 100, []
    while off < len(d):
        clen = struct.unpack(">i", d[off + 4:off + 8])[0] * 2
        c = d[off + 8:off + 8 + clen]; off += 8 + clen
        t = struct.unpack("<i", c[:4])[0]
        if t == 0: shapes.append(None); continue
        npart, npts = struct.unpack("<ii", c[36:44])
        parts = np.frombuffer(c, "<i4", npart, 44).tolist() + [npts]
        pts = np.frombuffer(c, "<f8", npts * 2, 44 + 4 * npart).reshape(-1, 2)
        shapes.append([pts[parts[k]:parts[k + 1]] for k in range(npart)])
    return shapes

tr = read_dbf(P("cb_2025_us_tract_500k.dbf")); shapes = read_shp(P("cb_2025_us_tract_500k.shp"))
assert len(tr) == len(shapes)
tr["ALAND"] = pd.to_numeric(tr["ALAND"]).astype(float)
bbox = np.array([[s[0][:, 0].min(), s[0][:, 1].min(), max(r[:, 0].max() for r in s), max(r[:, 1].max() for r in s)]
                 if s else [1e9] * 4 for s in shapes])
bbox[:, 0] = [min(r[:, 0].min() for r in s) if s else 1e9 for s in shapes]
bbox[:, 1] = [min(r[:, 1].min() for r in s) if s else 1e9 for s in shapes]
gid_index = {g: i for i, g in enumerate(tr.GEOID)}
_paths = {}
def tract_path(i):
    if i not in _paths:
        v, c = [], []
        for ring in shapes[i]:
            v.append(ring); c += [Path.MOVETO] + [Path.LINETO] * (len(ring) - 2) + [Path.CLOSEPOLY]
        _paths[i] = Path(np.vstack(v), c)
    return _paths[i]
def candidates(x0, y0, x1, y1):
    return np.where((bbox[:, 0] <= x1) & (bbox[:, 2] >= x0) & (bbox[:, 1] <= y1) & (bbox[:, 3] >= y0))[0]
def centroid(i):
    r = max(shapes[i], key=len); x, y = r[:, 0], r[:, 1]
    a = x[:-1] * y[1:] - x[1:] * y[:-1]; A = a.sum() / 2
    if abs(A) < 1e-12: return r[:, 0].mean(), r[:, 1].mean()
    return ((x[:-1] + x[1:]) * a).sum() / (6 * A), ((y[:-1] + y[1:]) * a).sum() / (6 * A)

# ---------------------------------------------------------------- ACS
def num(s): return pd.to_numeric(s.astype(str).str.replace(r"[,+]", "", regex=True), errors="coerce")
def acs(file, wanted):
    hdr = pd.read_csv(P(file), nrows=1, encoding="utf-8-sig")
    cols = wanted(hdr)
    df = pd.read_csv(P(file), usecols=["GEO_ID"] + list(cols.values()), skiprows=[1], encoding="utf-8-sig", low_memory=False)
    out = pd.DataFrame({"GEOID": df.GEO_ID.str[-11:]})
    for k, c in cols.items(): out[k] = num(df[c])
    return out
d5 = acs("ACSDP5Y2024_DP05-Data.csv", lambda h: {"pop": "DP05_0001E", "nhw": "DP05_0096PE"})
d3 = acs("ACSDP5Y2024_DP03-Data.csv", lambda h: {"inc": "DP03_0062E", "pov": [c for c in h.columns
        if c.endswith("PE") and "PERCENTAGE OF FAMILIES AND PEOPLE" in str(h[c][0]) and "All people" in str(h[c][0])][0]})
d2 = acs("ACSDP5Y2024_DP02-Data.csv", lambda h: {"bach": "DP02_0068PE"})
demo = d5.merge(d3, on="GEOID", how="outer").merge(d2, on="GEOID", how="outer").merge(tr[["GEOID", "ALAND", "NAMELSADCO", "STUSPS"]], on="GEOID", how="left")
demo["nw"] = 100 - demo.nhw
demo["dens"] = demo["pop"] / (demo.ALAND / 1e6).replace(0, np.nan)   # people per km2
demo = demo.drop_duplicates("GEOID").set_index("GEOID")
US = {"inc": demo.inc.median(), "nw": demo.nw.median(), "bach": demo.bach.median(), "pov": demo.pov.median(), "dens": demo.dens.median()}

df = pd.read_csv(P(os.environ.get("DC_FILE", "data_center_update.csv")), low_memory=False)
df = df.dropna(subset=["data_center_latitude", "data_center_longitude"]).reset_index(drop=True)
print("sites:", len(df))
# the dataset has no stage column, so every site is treated as an existing site
for _c in ["max_capacity_mw", "max_space_sqft", "numgen_data_center", "plant_dist", "combined_score", "PLNOXAN", "PLCO2EQA"]:
    df[_c] = num(df[_c])        # some cells hold text such as "1,823,208"
df["cap"] = df.max_capacity_mw
df["cap_est"] = df.cap.isna()                     # no recorded capacity: drawn at the median of the known ones
cap_median = float(df.cap.median())
df["cap"] = df.cap.clip(lower=0.1).fillna(cap_median)
fuel_raw = df.power_plant_fuel.astype(str)
df["zb"] = fuel_raw.str.startswith("Zombie")
df["fuel"] = fuel_raw.str.replace("Zombie ", "", regex=False).replace({"nan": "Unknown"})
STATE = dict(zip(tr.GEOID, tr.STATE_NAME))
lon, lat = df.data_center_longitude.values, df.data_center_latitude.values
geoid = []
for x, y in zip(lon, lat):
    g = ""
    for i in candidates(x, y, x, y):
        if tract_path(i).contains_point((x, y)): g = tr.GEOID[i]; break
    geoid.append(g)
df["geoid"] = geoid
print("points without tract:", (df.geoid == "").sum())

# ---------------------------------------------------------------- clustering
# Turn each (latitude, longitude) into a point on a 3-D sphere (x, y, z).
# Why: K-means measures plain straight-line distance. Raw latitude/longitude degrees are NOT equal
# distances (a degree of longitude is much shorter in Minnesota than in Texas), so we first convert
# to 3-D points where straight-line distance is a fair proxy for real distance on the globe.
def xyz(la, lo):
    la, lo = np.radians(la), np.radians(lo)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
# ---- K-MEANS ------------------------------------------------------------------------------
# How it works, in plain words: drop K "centre" pins on the map at random, give every site to its
# nearest pin, move each pin to the middle of its sites, and repeat until nothing moves.
# Result: EVERY site belongs to exactly one of the K groups. There is no "none of these", so even a
# lone site in rural Montana is forced into a group. That is the key difference from DBSCAN.
#   n_init=10      -> run the whole thing 10 times from different random starts and keep the best, so
#                     one unlucky start does not give a bad map.
#   random_state=0 -> fixes the random choices so you get the SAME map every time you run the script.
# The group number (0 to K-1) is saved in column "km".
df["km"] = KMeans(KMEANS_K, n_init=10, random_state=0).fit_predict(xyz(lat, lon))
# ---- DBSCAN -------------------------------------------------------------------------------
# How it works, in plain words: for each site, count how many other sites are within eps km.
# If a site has at least min_samples neighbours it is a "core" site and starts a cluster; nearby sites
# join it, and the cluster keeps growing through chains of crowded neighbours. A site that is not
# crowded and not next to a crowded one is "noise" and gets the label -1 (shown grey on the map).
# Result: only crowded areas become clusters, and the number of clusters is found automatically.
# DBSCAN needs latitude/longitude in RADIANS to measure distance across the curved Earth.
rad = np.radians(np.c_[lat, lon])
# Run DBSCAN once for each of our 3 settings. Results go in columns db1, db2, db3 (cluster number, or -1 = noise).
#   eps / R_EARTH       -> converts our km distance into the radians DBSCAN expects (R_EARTH = Earth radius in km)
#   metric="haversine"  -> measures real great-circle distance on the globe
#   algorithm="ball_tree" -> the search method that supports haversine distance
for k, (eps, ms) in enumerate(DBSCAN_STATES, 1):
    df[f"db{k}"] = DBSCAN(eps=eps / R_EARTH, min_samples=ms, metric="haversine", algorithm="ball_tree").fit_predict(rad)
# ---- GEOGRAPHER REGIONS --------------------------------------------------------------------
# hav() = great-circle distance in km between two latitude/longitude points (haversine formula).
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))
# For every site, measure the distance to the centre of each hand-drawn circle; a site belongs to a circle if
# it is within that circle's radius. If it is in more than one, it goes to the nearest centre. Else -1 = left out.
dist = np.vstack([hav(lat, lon, r[1], r[2]) for r in REGIONS])
inside = dist <= np.array([r[3] for r in REGIONS])[:, None]
df["rg"] = np.where(inside.any(0), np.argmin(np.where(inside, dist, 1e9), axis=0), -1)

# ---- WHO LIVES IN THE "HOST" TRACTS? -------------------------------------------------------
# host_stats() takes a group of sites (a True/False mask), finds the census tracts that contain them (each tract
# counted once), and returns the MEDIAN income, % non-white, etc. of those tracts. We compare this with the median
# tract for the whole U.S. to see whether each method's "host communities" look different from average.
def host_stats(mask):
    t = df.loc[mask & (df.geoid != ""), "geoid"].unique()
    d = demo.reindex(t)
    return {"tracts": int(len(t)), **{k: (None if np.isnan(d[k].median()) else round(float(d[k].median()), 1)) for k in US}}
stats = {"us": {k: round(float(v), 1) for k, v in US.items()}, "methods": {}, "kept": int(len(df)), "k": KMEANS_K, "cap_missing": int(df.cap_est.sum()), "cap_median": round(cap_median, 1)}
for m in ["rg", "km", "db1", "db2", "db3"]:
    lab = df[m]; clustered = lab >= 0
    stats["methods"][m] = {"clusters": int(lab[clustered].nunique()), "noise": int((~clustered).sum()),
                           "host": host_stats(clustered), "outside": host_stats(~clustered)}
for k, (eps, ms) in enumerate(DBSCAN_STATES, 1):
    stats["methods"][f"db{k}"].update({"eps": eps, "min_samples": ms})
    print(f"db{k}", stats["methods"][f"db{k}"]["clusters"], "clusters,", stats["methods"][f"db{k}"]["noise"], "noise")
print("regions: ", int((df.rg >= 0).sum()), "points inside;", "kmeans k =", KMEANS_K)

# ---------------------------------------------------------------- write points
def clean(v): return None if pd.isna(v) or v in ("NA", "") else v
feats = []
for r in df.itertuples():
    p = dict(n=clean(r.data_center_name), c=clean(r.campus_name), s=STATE.get(r.geoid),
             cap=round(float(r.cap), 1), ce=bool(r.cap_est), fuel=r.fuel, zb=bool(r.zb),
             pl=clean(r.PNAME), pd=None if pd.isna(r.plant_dist) else round(float(r.plant_dist) / 1000, 1),
             ba=clean(r.SUBRGN), gen=None if pd.isna(r.numgen_data_center) else int(r.numgen_data_center),
             sq=None if pd.isna(r.max_space_sqft) else int(r.max_space_sqft), ty=clean(r.type_im3),
             sc=None if pd.isna(r.combined_score) else round(float(r.combined_score), 2),
             nox=None if pd.isna(r.PLNOXAN) else int(r.PLNOXAN), co2=None if pd.isna(r.PLCO2EQA) else int(r.PLCO2EQA),
             t=r.geoid, km=int(r.km), db1=int(r.db1), db2=int(r.db2), db3=int(r.db3), rg=int(r.rg))
    feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(r.data_center_longitude, 5), round(r.data_center_latitude, 5)]},
                  "properties": {k: v for k, v in p.items() if v is not None}})

# ---------------------------------------------------------------- buffers (every site)
act = df.copy()
# ---- NOISE ZONES -----------------------------------------------------------------------------
# cref = the capacity of a "big" site (95th percentile, so 95% of sites are smaller). Using the 95th percentile
# instead of the largest site stops a few giants (3,500 MW) from making every normal site look tiny.
# Outer radius = 0.25 mile + up to 0.75 mile more, growing with the SQUARE ROOT of capacity (so the zone's AREA
# grows in step with capacity), and capped at 1 mile total (np.clip to 1). R2 = the middle ring, halfway between.
cref = np.percentile(act.cap, 95)
act["R"] = 0.25 * MILE + 0.75 * MILE * np.clip(np.sqrt(act.cap / cref), 0, 1)
act["R2"] = (R_INNER + act.R) / 2
# To estimate how many people live in each zone we scatter N=160 sample points evenly inside every site's circle
# (the "golden angle" spacing spreads them evenly, like sunflower seeds), see which census tract each point lands in,
# and give each tract a share of its population in proportion to the area covered. Assumes people are spread evenly
# inside a tract, so these are rough estimates. More points = more precise but slower.
N = 160
gold = np.pi * (3 - np.sqrt(5)); k_ = np.arange(N)
disk = np.c_[np.sqrt((k_ + .5) / N) * np.cos(k_ * gold), np.sqrt((k_ + .5) / N) * np.sin(k_ * gold)]   # unit disk samples
expo = {}   # tract index -> [area1, area2, area3] in m2
for r in act.itertuples():
    la0, lo0 = r.data_center_latitude, r.data_center_longitude
    kx = 111320 * np.cos(np.radians(la0)); ky = 110574
    sx, sy = disk[:, 0] * r.R, disk[:, 1] * r.R
    px, py = lo0 + sx / kx, la0 + sy / ky; dd = np.hypot(sx, sy)
    left = np.ones(N, bool)
    for i in candidates(px.min(), py.min(), px.max(), py.max()):
        inn = tract_path(i).contains_points(np.c_[px, py]) & left
        if not inn.any(): continue
        left &= ~inn
        a = np.array([(inn & (dd <= z)).sum() for z in (R_INNER, r.R2, r.R)]) / N * np.pi * r.R ** 2
        expo.setdefault(i, np.zeros(3)); expo[i] += a
ti = np.array(list(expo)); ar = np.array([expo[i] for i in ti])
tg = tr.GEOID.values[ti]; td = demo.reindex(tg)
frac = np.minimum(1, ar / tr.ALAND.values[ti][:, None].clip(1))
e = frac * td["pop"].fillna(0).values[:, None]
w = td["pop"].fillna(0).values
def wmean(v, m, wt): 
    ok = m & ~np.isnan(v); return float((v[ok] * wt[ok]).sum() / wt[ok].sum()) if wt[ok].sum() else None
us_pop = demo["pop"].fillna(0).values
stats["exposure"] = {"zones": ["400 ft", "middle", "outer"],
    "people": [int(e[:, z].sum()) for z in range(3)],
    "pct_nonwhite": [round(wmean(td.nw.values, np.ones(len(ti), bool), e[:, z]), 1) for z in range(3)],
    "income": [round(wmean(td.inc.values, np.ones(len(ti), bool), e[:, z])) for z in range(3)],
    "pct_poverty": [round(wmean(td.pov.values, np.ones(len(ti), bool), e[:, z]), 1) for z in range(3)],
    "us_pct_nonwhite": round(wmean(demo.nw.values, np.ones(len(demo), bool), us_pop), 1),
    "us_income": round(wmean(demo.inc.values, np.ones(len(demo), bool), us_pop)),
    "us_pct_poverty": round(wmean(demo.pov.values, np.ones(len(demo), bool), us_pop), 1),
    "tracts_touched": int(len(ti)), "R_range_m": [int(act.R.min()), int(act.R.max())]}
print(stats["exposure"])

def rdp(pts, tol):
    keep = np.zeros(len(pts), bool); keep[[0, -1]] = True; st = [(0, len(pts) - 1)]
    while st:
        a, b = st.pop()
        if b <= a + 1: continue
        p, q = pts[a], pts[b]; seg = q - p; L = np.hypot(*seg)
        v = pts[a + 1:b] - p
        d = np.abs(seg[0] * v[:, 1] - seg[1] * v[:, 0]) / L if L else np.hypot(v[:, 0], v[:, 1])
        j = d.argmax()
        if d[j] > tol: keep[a + 1 + j] = True; st += [(a, a + 1 + j), (a + 1 + j, b)]
    return pts[keep]
def tract_geom(i, tol=0.0004):
    rings = []
    for r in shapes[i]:
        s = rdp(r, tol)
        if len(s) >= 4: rings.append([[round(x, 4), round(y, 4)] for x, y in s])
    return {"type": "Polygon", "coordinates": rings} if len(rings) == 1 else {"type": "MultiPolygon", "coordinates": [[r] for r in rings]}
tf = []
for j, i in enumerate(ti):
    d = td.iloc[j]
    pr = {"id": tg[j], "pop": None if pd.isna(d["pop"]) else int(d["pop"]), "nw": None if pd.isna(d.nw) else round(d.nw, 1),
          "inc": None if pd.isna(d.inc) else int(d.inc), "bach": None if pd.isna(d.bach) else round(d.bach, 1),
          "pov": None if pd.isna(d.pov) else round(d.pov, 1), "ex": int(e[j, 2]), "ex1": int(e[j, 0]),
          "co": f"{tr.NAMELSADCO[i]}, {tr.STUSPS[i]}"}
    tf.append({"type": "Feature", "geometry": tract_geom(i), "properties": {k: v for k, v in pr.items() if v is not None}})
json.dump({"type": "FeatureCollection", "features": tf}, open(os.path.join(OUT, "tracts_exposed.geojson"), "w"), separators=(",", ":"))

# per-point buffer radii in "pixels at zoom 0" so MapLibre can draw true-ground-size circles
for f, r in zip(feats, df.itertuples()):
    if True:
        a = act.loc[r.Index]; m0 = 78271.517 * np.cos(np.radians(r.data_center_latitude))
        f["properties"].update(r1=round(R_INNER / m0, 8), r2=round(a.R2 / m0, 8), r3=round(a.R / m0, 8), Rm=int(a.R))
json.dump({"type": "FeatureCollection", "features": feats}, open(os.path.join(OUT, "points.geojson"), "w"), separators=(",", ":"))

# ---------------------------------------------------------------- Dorling cartogram of host tracts
g = act[act.geoid != ""].groupby("geoid").agg(cap=("cap", "sum"), n=("cap", "size")).reset_index()
cx, cy = np.array([centroid(gid_index[x]) for x in g.geoid]).T
mx = np.radians(cx) * 6378137; my = np.log(np.tan(np.pi / 4 + np.radians(cy) / 2)) * 6378137
# Circle radius = 2600 m x sqrt(capacity), so a circle's AREA is proportional to the total MW in the tract.
# The 2600 is just a scale that makes the circles visible on the page. Circles start at their tract's real centre.
rr = 2600 * np.sqrt(g.cap.values); pos0 = np.c_[mx, my]; pos = pos0.copy()
# Circles in busy places overlap, so for 300 rounds we push every overlapping pair apart (each moves half the
# overlap), while a weak pull (the 0.02 term below) drags each circle back toward its true location so it
# does not drift far. This is a "Dorling cartogram": the position is approximate, the size is the message.
for it in range(300):
    tree = cKDTree(pos); mv = np.zeros_like(pos)
    for a, b in tree.query_pairs(rr.max() * 2 + 1, output_type="ndarray"):
        v = pos[b] - pos[a]; dl = np.hypot(*v)
        ov = rr[a] + rr[b] - dl
        if ov > 0:
            u = v / dl if dl > 1e-6 else np.array([1.0, 0]); mv[a] -= u * ov / 2; mv[b] += u * ov / 2
    pos += mv * 0.9 + (pos0 - pos) * 0.02
cf = []
for j, r in enumerate(g.itertuples()):
    t = np.linspace(0, 2 * np.pi, 25)
    X, Y = pos[j, 0] + rr[j] * np.cos(t), pos[j, 1] + rr[j] * np.sin(t)
    ring = [[round(float(np.degrees(x / 6378137)), 4), round(float(np.degrees(2 * np.arctan(np.exp(y / 6378137)) - np.pi / 2)), 4)] for x, y in zip(X, Y)]
    d = demo.loc[r.geoid]; i = gid_index[r.geoid]
    pr = {"id": r.geoid, "cap": round(float(r.cap)), "n": int(r.n), "co": f"{tr.NAMELSADCO[i]}, {tr.STUSPS[i]}"}
    for k in ["nw", "inc", "bach", "pov", "pop"]:
        if not pd.isna(d[k]): pr[k] = round(float(d[k]), 1)
    cf.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": pr})
json.dump({"type": "FeatureCollection", "features": cf}, open(os.path.join(OUT, "cartogram.geojson"), "w"), separators=(",", ":"))

# ---------------------------------------------------------------- regions (geographer circles)
rf = []
for j, (nm, la0, lo0, rk) in enumerate(REGIONS):
    t = np.linspace(0, 2 * np.pi, 49)
    ring = [[round(lo0 + rk * np.sin(a) / (111.32 * np.cos(np.radians(la0))), 4), round(la0 + rk * np.cos(a) / 110.57, 4)] for a in t]
    rf.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": {"i": j, "name": nm, "n": int((df.rg == j).sum())}})
json.dump({"type": "FeatureCollection", "features": rf}, open(os.path.join(OUT, "regions.geojson"), "w"), separators=(",", ":"))
stats["regions"] = [r[0] for r in REGIONS]
json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=1)
print("done ->", OUT)
