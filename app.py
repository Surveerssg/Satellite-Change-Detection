# app.py
import os
from pathlib import Path
from datetime import datetime
import math
import numpy as np
import streamlit as st
import pandas as pd
from pymongo import MongoClient
from PIL import Image
import plotly.express as px
import plotly.express as px
import pydeck as pdk

st.set_page_config(layout="wide", page_title="Satellite CNN Results Dashboard")

MONGO_URI = st.secrets.get("mongo_uri") if "mongo_uri" in st.secrets else os.getenv("MONGO_URI")
if not MONGO_URI:
    st.warning("Mongo URI not set. Set MONGO_URI env var or Streamlit secret 'mongo_uri'.")
    st.stop()

client = MongoClient(MONGO_URI)
db = client["satellite_analysis"]
col = db["cnn_results"]

# ------------------ Helpers ------------------
BASE_IMAGE_DIR = Path.cwd()  # change if images live elsewhere on server


@st.cache_data(ttl=300)
def overview_stats(match_filter=None):
    q = match_filter or {}
    total = col.count_documents(q)
    # sample aggregated averages
    pipeline = [{"$match": q}, {
        "$group": {
            "_id": None,
            "avg_iou": {"$avg": "$iou"},
            "avg_dice": {"$avg": "$dice"},
            "avg_urban_growth": {"$avg": "$urban_growth"},
            "detected": {"$sum": {"$cond": [{"$gte": ["$iou", 0.1]}, 1, 0]}}
        }
    }]
    res = list(col.aggregate(pipeline))
    if res:
        r = res[0]
        return {
            "total": total,
            "avg_iou": r.get("avg_iou"),
            "avg_dice": r.get("avg_dice"),
            "avg_urban_growth": r.get("avg_urban_growth"),
            "detected": r.get("detected"),
        }
    return {"total": total, "avg_iou": None, "avg_dice": None, "avg_urban_growth": None, "detected": 0}


@st.cache_data(ttl=300)
def aggregate_histogram(field="iou", match_filter=None, bins=20):
    q = match_filter or {}
    # load values server-side (project only the field to minimize network)
    cursor = col.find(q, {field: 1})
    vals = [d.get(field) for d in cursor if d.get(field) is not None]
    if not vals:
        return pd.DataFrame(columns=[field, "count"])
    ser = pd.Series(vals)
    hist = pd.cut(ser, bins=bins).value_counts().sort_index()
    df = pd.DataFrame({field: [str(interval) for interval in hist.index], "count": hist.values})
    return df


def build_match(min_iou, min_dice, min_urban, max_urban, image_id_min, image_id_max):
    match = {}
    if min_iou is not None:
        match["iou"] = {"$gte": float(min_iou)}
    if min_dice is not None:
        match.setdefault("dice", {})
        match["dice"]["$gte"] = float(min_dice)
    if min_urban is not None or max_urban is not None:
        rng = {}
        if min_urban is not None:
            rng["$gte"] = float(min_urban)
        if max_urban is not None:
            rng["$lte"] = float(max_urban)
        match["urban_growth"] = rng
    if image_id_min is not None or image_id_max is not None:
        rng = {}
        if image_id_min is not None:
            rng["$gte"] = int(image_id_min)
        if image_id_max is not None:
            rng["$lte"] = int(image_id_max)
        match["image_id"] = rng
    return match


def fetch_page(match, page=0, page_size=25, sort_field="image_id", sort_dir=1):
    skip = page * page_size
    projection = {
        "image_id": 1, "iou": 1, "dice": 1, "urban_growth": 1,
        "overlay_path": 1, "before_path": 1, "after_path": 1
    }
    cursor = col.find(match, projection).sort(sort_field, sort_dir).skip(skip).limit(page_size)
    return list(cursor)


def resolve_image(path_str: str):
    if not path_str:
        return None
    # If path looks like URL, return it directly (st.image will fetch)
    if isinstance(path_str, str) and (path_str.startswith("http://") or path_str.startswith("https://")):
        return path_str
    # otherwise treat as server-relative path
    p = Path(path_str)
    if not p.is_absolute():
        p = BASE_IMAGE_DIR / path_str
    if p.exists():
        return p
    # sometimes path stored with prefix like "dashboard_outputs/..." but images are in ./static/
    alt = BASE_IMAGE_DIR / path_str.replace("dashboard_outputs/", "")
    if alt.exists():
        return alt
    return None


def read_image_for_streamlit(img_ref):
    """
    img_ref may be a Path or URL or None.
    If Path, open with PIL.Image and return; if URL, return URL (st.image handles it).
    """
    if img_ref is None:
        return None
    if isinstance(img_ref, Path):
        try:
            return Image.open(img_ref)
        except Exception:
            return None
    return img_ref  # url string


# ------------------ Sidebar filters ------------------
st.sidebar.title("Filters")
min_iou = st.sidebar.number_input("Min IOU", min_value=0.0, max_value=1.0, value=0.0, step=0.01)
min_dice = st.sidebar.number_input("Min Dice", min_value=0.0, max_value=1.0, value=0.0, step=0.01)
min_urban = st.sidebar.number_input("Min urban_growth", value=0.0, step=0.1)
max_urban = st.sidebar.number_input("Max urban_growth", value=100.0, step=0.1)
image_id_min = st.sidebar.number_input("Image ID min", value=0, step=1)
image_id_max = st.sidebar.number_input("Image ID max", value=1000000, step=1)

page_size = st.sidebar.selectbox("Rows per page", [10, 25, 50, 100], index=1)
show_gallery_count = st.sidebar.slider("Gallery items", 1, 12, 6)

match = build_match(min_iou, min_dice, min_urban, max_urban, image_id_min, image_id_max)

# ------------------ Main layout ------------------
st.title("Satellite Change Detection — CNN Results")
stats = overview_stats(match)
col1, col2, col3, col4 = st.columns([1.3, 1.3, 1.3, 2])
col1.metric("Total (filtered)", stats["total"])
col2.metric("Avg IOU", f"{stats['avg_iou']:.3f}" if stats["avg_iou"] is not None else "N/A")
col3.metric("Avg Dice", f"{stats['avg_dice']:.3f}" if stats["avg_dice"] is not None else "N/A")
col4.metric("Avg urban_growth", f"{stats['avg_urban_growth']:.3f}" if stats["avg_urban_growth"] is not None else "N/A")

st.markdown("---")

# Histograms
hist_iou = aggregate_histogram("iou", match_filter=match, bins=25)
fig = px.bar(hist_iou, x="iou", y="count", labels={"iou": "IOU range", "count": "Count"}, title="IOU distribution")
st.plotly_chart(fig, use_container_width=True)

#Urban growth plots
st.header("Urban Growth Plots")

vis_choice = st.selectbox("Choose visualization style", [
    "Density heatmap",
    "Scatter + trend",
    "Top N images by urban_growth"
])

# load filtered data once (limit to reasonable size)
docs = list(col.find(build_match(min_iou, min_dice, min_urban, max_urban, image_id_min, image_id_max),
                     {"image_id":1, "urban_growth":1}).limit(20000))
df = pd.DataFrame(docs)
if df.empty:
    st.info("No urban_growth data for current filters.")
else:
    df["image_id"] = df["image_id"].astype(int)
    df["urban_growth"] = pd.to_numeric(df["urban_growth"], errors="coerce")
    df = df.dropna(subset=["urban_growth"])

    if vis_choice == "Density heatmap":
        # bin image_id into fewer bins and use a smooth color scale
        nbins_x = min(60, max(10, len(df)//2))
        nbins_y = 40
        fig = px.density_heatmap(
            df, x="image_id", y="urban_growth",
            nbinsx=nbins_x, nbinsy=nbins_y,
            color_continuous_scale="viridis",
            labels={"image_id":"image id", "urban_growth":"urban growth"},
            title="Urban growth density (binned)"
        )
        fig.update_layout(template="plotly_dark")
        fig.update_xaxes(dtick=max(1, len(df["image_id"].unique())//10))
        st.plotly_chart(fig, use_container_width=True)

    elif vis_choice == "Scatter + trend":
        # jitter a tiny bit to avoid vertical stacking, and add a rolling / lowess-like trend
        df_sc = df.copy()
        # jitter image_id by small fraction of mean spacing
        jitter_amount = max(0.1, (df_sc["image_id"].max() - df_sc["image_id"].min()) * 0.002)
        df_sc["image_id_jitter"] = df_sc["image_id"] + np.random.normal(0, jitter_amount, size=len(df_sc))

        fig = px.scatter(df_sc.sample(min(len(df_sc), 5000)),  # sample if large
                         x="image_id_jitter", y="urban_growth",
                         hover_data=["image_id"],
                         title="IoU vs Dice scatter-ish view → image index vs urban_growth",
                         labels={"image_id_jitter":"image id (jittered)", "urban_growth":"urban growth"},
                         color="urban_growth",
                         color_continuous_scale="turbo",
                         size_max=8)
        # add a smooth trend (rolling mean on sorted image_id)
        df_trend = df.sort_values("image_id").groupby(df["image_id"] // max(1, len(df)//200)).urban_growth.mean().reset_index()
        # map group index back to approximate image_id for plotting a line
        df_trend["img_mid"] = df_trend["image_id"]  # already integer groups
        fig.add_scatter(x=df_trend["img_mid"], y=df_trend["urban_growth"], mode="lines",
                        line=dict(color="white", width=2), name="smoothed trend")
        fig.update_layout(template="plotly_dark", showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

    else:  # Top N images by urban_growth
        top_n = st.slider("How many top images to show", 3, 50, 12)
        top = df.sort_values("urban_growth", ascending=False).head(top_n)
        fig = px.bar(top.sort_values("urban_growth"),
                     x="urban_growth", y="image_id",
                     orientation="h",
                     title=f"Top {top_n} images by urban_growth",
                     labels={"image_id":"image id", "urban_growth":"urban growth"},
                     text="urban_growth",
                     color="urban_growth",
                     color_continuous_scale="plasma")
        fig.update_layout(template="plotly_dark", yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

# --- IoU vs Dice scatter ---
st.header("IoU vs Dice scatter plot")
sample = list(col.find(build_match(min_iou, min_dice, min_urban, max_urban, image_id_min, image_id_max),
                       {"iou":1,"dice":1,"urban_growth":1,"image_id":1}).limit(10000))
if sample:
    df_sc = pd.DataFrame(sample)
    # drop rows missing either metric
    df_sc = df_sc.dropna(subset=["iou","dice"])
    fig_scatter = px.scatter(df_sc, x="iou", y="dice", color="urban_growth" if "urban_growth" in df_sc.columns else None,
                             size="image_id" if "image_id" in df_sc.columns else None,
                             hover_data=["image_id"], title="IoU vs Dice (color = urban_growth)")
    st.plotly_chart(fig_scatter, use_container_width=True)
else:
    st.info("No IoU/Dice data found for current filters.")

# --- Top images by change detection ---
st.header("Top images with highest detected change")
top_n = st.slider("How many top images to show", 3, 24, 9)
# choose ranking field (urban_growth or iou)
rank_field = st.selectbox("Rank by", ["urban_growth", "iou"], index=0)
pipeline = [{"$match": build_match(min_iou, min_dice, min_urban, max_urban, image_id_min, image_id_max)},
            {"$sort": {rank_field: -1}},
            {"$limit": int(top_n)}]
tops = list(col.aggregate(pipeline))
if not tops:
    st.info("No top images for current filters.")
else:
    cols = st.columns(3)
    for idx, doc in enumerate(tops):
        c = cols[idx % 3]
        before_ref = resolve_image(doc.get("before_path"))
        before_img = read_image_for_streamlit(before_ref)
        caption = f"id:{doc.get('image_id')} | {rank_field}:{doc.get(rank_field)}"
        if before_img:
            # we show before thumbnail (clicking View below opens full single view)
            c.image(before_img, caption=caption, use_container_width=True)
        else:
            c.write(caption)

# Top table + pagination controls
st.header("Results table")
# pager
if "page" not in st.session_state:
    st.session_state.page = 0

pager_col1, pager_col2, pager_col3 = st.columns([1, 1, 6])
with pager_col1:
    if st.button("Previous"):
        st.session_state.page = max(0, st.session_state.page - 1)
with pager_col2:
    if st.button("Next"):
        st.session_state.page = st.session_state.page + 1
with pager_col3:
    st.write(f"Page: {st.session_state.page + 1}")

results = fetch_page(match, page=st.session_state.page, page_size=page_size)
if not results:
    st.info("No results for these filters / page.")
else:
    df = pd.DataFrame(results)
    # Drop internal _id for display
    if "_id" in df.columns:
        df["_id"] = df["_id"].astype(str)
    display_cols = ["image_id", "iou", "dice", "urban_growth", "before_path", "after_path", "overlay_path"]
    st.dataframe(df[display_cols].fillna(""), height=300)

    csv = df[display_cols].to_csv(index=False)
    st.download_button("Download CSV (current page)", csv, file_name=f"results_page_{st.session_state.page+1}.csv")

st.markdown("---")

#Gallery
st.header("Sample Gallery")
gallery_items = results[:show_gallery_count]
if not gallery_items:
    st.info("No images to display for the selected filters/page.")
else:
    for item in gallery_items:
        cols = st.columns([1, 1, 1])
        before_ref = resolve_image(item.get("before_path"))
        after_ref = resolve_image(item.get("after_path"))
        overlay_ref = resolve_image(item.get("overlay_path"))

        before_img = read_image_for_streamlit(before_ref)
        after_img = read_image_for_streamlit(after_ref)
        overlay_img = read_image_for_streamlit(overlay_ref)

        cols[0].image(before_img, caption=f"Before | id:{item.get('image_id')} | iou:{item.get('iou'):.3f}")
        cols[1].image(after_img, caption=f"After  | dice:{item.get('dice'):.3f} | urban:{item.get('urban_growth'):.2f}")
        cols[2].image(overlay_img, caption="Overlay")

