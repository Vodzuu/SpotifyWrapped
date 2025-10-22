# streamlit_app_v2.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime, timezone
from dateutil import tz
from PIL import Image, ImageDraw, ImageFont

st.set_page_config(page_title="Spotify Streaming History Explorer v2", layout="wide")

st.title("Spotify Streaming History Explorer v2")

with st.sidebar:
    st.header("Dane")
    uploaded_files = st.file_uploader("Wrzuć pliki JSON (ExtendedStreamingHistory* lub Streaming_History_*)", type=["json"], accept_multiple_files=True)
    tz_name = st.selectbox("Strefa czasowa", ["Europe/Warsaw", "UTC", "Europe/London", "America/New_York", "Asia/Tokyo"], index=0)
    min_ms = st.number_input("Minimalny czas odtworzenia [ms]", min_value=0, value=0, step=1000)
    show_podcasts = st.checkbox("Uwzględnij podcasty", value=True)
    show_songs = st.checkbox("Uwzględnij utwory muzyczne", value=True)
    metric = st.selectbox("Metryka", ["Godziny", "Odtworzenia"], index=0)
    unit = st.selectbox("Jednostka dla czasu", ["h","m"], index=0, help="Działa dla metryki Godziny")

@st.cache_data(show_spinner=False)
def load_history(files):
    rows = []
    for f in files:
        rows.append(pd.read_json(f))
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    return df

def normalize(df: pd.DataFrame) -> pd.DataFrame:
    cols = {  # mapping classic -> unified
        "endTime": "ts",
        "msPlayed": "ms_played",
        "artistName": "master_metadata_album_artist_name",
        "trackName": "master_metadata_track_name",
        "albumName": "master_metadata_album_album_name",
        "country": "conn_country",
    }
    for a,b in cols.items():
        if a in df.columns and b not in df.columns:
            df[b] = df[a]
    want = ["ts","ms_played","master_metadata_track_name","master_metadata_album_artist_name","master_metadata_album_album_name",
            "platform","conn_country","episode_name","episode_show_name","reason_start","reason_end","shuffle","skipped","offline","incognito_mode"]
    for w in want:
        if w not in df.columns:
            df[w] = np.nan
    return df

def coerce_timezones(df, tz_name):
    target = tz.gettz(tz_name)
    # handle "YYYY-MM-DD HH:MM" as well as with seconds
    ts_clean = df["ts"].astype(str).str.replace("T"," ").str.replace("Z","")
    ts_clean = ts_clean.apply(lambda s: s+":00" if isinstance(s,str) and len(s)==16 else s)
    df["ts_local"] = pd.to_datetime(ts_clean, utc=True, errors="coerce").dt.tz_convert(target)
    df["date"] = df["ts_local"].dt.date
    df["dateKey"] = df["ts_local"].dt.strftime("%Y-%m-%d")
    df["year"] = df["ts_local"].dt.year
    df["month"] = df["ts_local"].dt.strftime("%Y-%m")
    df["weekday"] = df["ts_local"].dt.day_name()
    df["hour"] = df["ts_local"].dt.hour
    return df

def classify(df):
    return np.where(df["episode_name"].notna() | df["episode_show_name"].notna(), "podcast", "song")

def time_value(series_ms, unit):
    hours = series_ms.sum() / 3_600_000
    return hours if unit=="h" else hours*60

def series_agg(df, by, metric, unit):
    if metric=="Odtworzenia":
        return df.groupby(by, as_index=False).size().rename(columns={"size":"value"})
    else:
        g = df.groupby(by, as_index=False)["ms_played"].sum()
        g["value"] = (g["ms_played"]/3_600_000) * (60 if unit=="m" else 1)
        return g

def build_sessions(df):
    df = df.sort_values("ts_local")
    sessions = []
    cur = None
    last = None
    for r in df.itertuples(index=False):
        t = r.ts_local
        if pd.isna(t): 
            continue
        if cur is None:
            cur = {"start":t, "end":t, "plays":1, "ms": r.ms_played or 0}
        else:
            gap = (t - last).total_seconds()/60 if last else 0
            if gap>30:
                sessions.append(cur)
                cur = {"start":t, "end":t, "plays":1, "ms": r.ms_played or 0}
            else:
                cur["end"]=t; cur["plays"]+=1; cur["ms"] += r.ms_played or 0
        last = t
    if cur: sessions.append(cur)
    return pd.DataFrame(sessions)

if uploaded_files:
    raw = load_history(uploaded_files)
    df = normalize(raw)
    df["type"] = classify(df)
    df = coerce_timezones(df, tz_name)
    df = df[(df["ms_played"].fillna(0) >= min_ms)]
    df = df[((df["type"]=="song") & show_songs) | ((df["type"]=="podcast") & show_podcasts)]
    df["artist"] = df["master_metadata_album_artist_name"].fillna("")
    df["track"] = df["master_metadata_track_name"].fillna("")
    df["album"] = df["master_metadata_album_album_name"].fillna("")
    df["platform"] = df["platform"].fillna("")
    df["country"] = df["conn_country"].fillna("")

    # date range widgets
    c1, c2 = st.columns(2)
    with c1:
        date_min = df["dateKey"].min()
        start = st.date_input("Od", value=pd.to_datetime(date_min).date(), min_value=pd.to_datetime(date_min).date(), max_value=pd.to_datetime(df["dateKey"].max()).date())
    with c2:
        end_value = st.date_input("Do (opcjonalnie)", value=None)
    if end_value:
        df = df[(df["dateKey"] >= start.strftime("%Y-%m-%d")) & (df["dateKey"] <= pd.to_datetime(end_value).strftime("%Y-%m-%d"))]
    else:
        df = df[(df["dateKey"] >= start.strftime("%Y-%m-%d"))]

    # KPIs
    total_val = time_value(df["ms_played"], unit) if metric=="Godziny" else len(df)
    days = df["dateKey"].nunique()
    tracks = df[["track","artist"]].drop_duplicates().shape[0]
    k1,k2,k3,k4,k5 = st.columns(5)
    k1.metric("Czas" if metric=="Godziny" else "Odtworzenia", f"{total_val:.1f}{' m' if unit=='m' and metric=='Godziny' else ''}")
    k2.metric("Dni z odtworzeniami", f"{days}")
    k3.metric("Unikalne utwory", f"{tracks}")
    k4.metric("Wpisów w historii", f"{len(df):,}")
    # streak
    days_sorted = sorted(df["dateKey"].unique())
    best=1; cur=1
    for i in range(1,len(days_sorted)):
        a=pd.to_datetime(days_sorted[i-1]); b=pd.to_datetime(days_sorted[i])
        if (b-a).days==1: cur+=1; best=max(best,cur)
        else: cur=1
    k5.metric("Najdłuższa seria dni", f"{best}")

    st.markdown("---")

    # charts
    agg_label = "value"
    # monthly
    g = series_agg(df, "month", metric, unit)
    fig_m = px.line(g.sort_values("month"), x="month", y=agg_label, title=("Godziny" if metric=="Godziny" else "Odtworzenia")+" miesięcznie")
    st.plotly_chart(fig_m, use_container_width=True)

    cA,cB,cC = st.columns(3)
    with cA:
        # hourly
        gh = series_agg(df, "hour", metric, unit).sort_values("hour")
        st.plotly_chart(px.bar(gh, x="hour", y=agg_label, title="Rozkład po godzinach"), use_container_width=True)
    with cB:
        # weekday
        gw = series_agg(df, "weekday", metric, unit)
        order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        gw["weekday"] = pd.Categorical(gw["weekday"], categories=order, ordered=True)
        st.plotly_chart(px.bar(gw.sort_values("weekday"), x="weekday", y=agg_label, title="Rozkład po dniach tygodnia"), use_container_width=True)
    with cC:
        # cumulative
        gd = series_agg(df, "dateKey", metric, unit).sort_values("dateKey")
        gd["cum"] = gd[agg_label].cumsum()
        st.plotly_chart(px.line(gd, x="dateKey", y="cum", title="Kumulacja w czasie"), use_container_width=True)

    c1,c2 = st.columns(2)
    with c1:
        ga = series_agg(df, "artist", metric, unit).sort_values(agg_label, ascending=False).head(30)
        figA = px.bar(ga, x=agg_label, y="artist", orientation="h", title="Top artyści")
        st.plotly_chart(figA, use_container_width=True)
        selected = st.text_input("Drilldown artysty", value="")
        subset = df[df["artist"].eq(selected)] if selected else df
        gt = series_agg(subset, "track", metric, unit).sort_values(agg_label, ascending=False).head(30)
        st.plotly_chart(px.bar(gt, x=agg_label, y="track", orientation="h", title=("Top utwory "+selected) if selected else "Top utwory"), use_container_width=True)
    with c2:
        gtt = series_agg(df, ["track","artist"], metric, unit).assign(label=lambda d: d["track"]+" — "+d["artist"]).sort_values(agg_label, ascending=False).head(30)
        st.plotly_chart(px.bar(gtt, x=agg_label, y="label", orientation="h", title="Top piosenki"), use_container_width=True)
        gal = series_agg(df, ["album","artist"], metric, unit).assign(label=lambda d: d["album"].fillna("(brak)")+" — "+d["artist"]).sort_values(agg_label, ascending=False).head(30)
        st.plotly_chart(px.bar(gal, x=agg_label, y="label", orientation="h", title="Top albumy"), use_container_width=True)

    c3,c4 = st.columns(2)
    with c3:
        gy = series_agg(df, "month", metric, unit)
        gy["year"] = gy["month"].str.slice(0,4)
        gy["mon"] = gy["month"].str.slice(5,7)
        years = sorted(gy["year"].unique())
        months = [f"{i:02d}" for i in range(1,13)]
        z = []
        for y in years:
            row = []
            for m in months:
                v = gy.loc[(gy["year"]==y) & (gy["mon"]==m), agg_label].sum()
                row.append(v)
            z.append(row)
        st.plotly_chart(px.imshow(z, x=months, y=years, title="Rok x miesiąc"), use_container_width=True)
    with c4:
        sess = build_sessions(df)
        if len(sess):
            bins = [0,5,10,20,40,60,90,120,180,240,1e9]
            labels = [f"{int(bins[i])}-{int(bins[i+1])} min" if i < len(bins)-2 else f">{int(bins[i])} min" for i in range(len(bins)-1)]
            smin = (sess["ms"]/60000).to_numpy()
            counts = [int(((smin>=bins[i]) & (smin<bins[i+1])).sum()) for i in range(len(bins)-1)]
            st.plotly_chart(px.bar(x=labels, y=counts, title="Długość sesji"), use_container_width=True)

    c5,c6 = st.columns(2)
    with c5:
        if df["country"].replace("", np.nan).notna().any():
            gco = series_agg(df, "country", metric, unit).sort_values(agg_label, ascending=False)
            st.plotly_chart(px.bar(gco, x="country", y=agg_label, title="Kraje"), use_container_width=True)
    with c6:
        gpl = series_agg(df, "platform", metric, unit)
        st.plotly_chart(px.pie(gpl, names="platform", values=agg_label, title="Platformy"), use_container_width=True)

    st.markdown("---")
    st.subheader("Tabela zdarzeń")
    st.dataframe(df[["ts_local","type","artist","track","album","ms_played","platform","country","reason_start","reason_end","shuffle","skipped","offline","incognito_mode"]].sort_values("ts_local", ascending=False), use_container_width=True)
    st.download_button("Pobierz oczyszczone dane CSV", data=df.to_csv(index=False).encode("utf-8"), file_name="spotify_clean.csv", mime="text/csv")

    st.markdown("---")
    st.header("Grafika 1080x1920 do udostępniania")
    if st.button("Generuj obraz"):
        W,H = 1080,1920
        img = Image.new("RGB",(W,H),(0,0,0))
        draw = ImageDraw.Draw(img)
        # gradient background
        for y in range(H):
            r = int(27 + (52-27)*y/H)
            g = int(42 + (168-42)*y/H)
            b = int(107 + (83-107)*y/H)
            draw.line([(0,y),(W,y)], fill=(r,g,b))
        # frame
        draw.rectangle([40,40,W-40,H-40], outline=(255,255,255,64), width=8)
        # stats
        hours = df["ms_played"].sum()/3_600_000
        val = f"{int(round(hours*60))} min" if unit=="m" and metric=="Godziny" else f"{hours:.1f} h"
        days = df["dateKey"].nunique()
        tracks = df[["track","artist"]].drop_duplicates().shape[0]
        topA = df.groupby("artist")["ms_played"].sum().sort_values(ascending=False).index[:1].tolist()
        topA = topA[0] if topA else ""
        topT = df.groupby(["track","artist"])["ms_played"].sum().sort_values(ascending=False).index[:1]
        topT = f"{topT[0][0]} — {topT[0][1]}" if len(topT) else ""
        # fonts
        def f(size): 
            try:
                return ImageFont.truetype("arial.ttf", size)
            except:
                return ImageFont.load_default()
        draw.text((100,180), "Your Listening Wrapped", fill="white", font=f(80))
        draw.text((100,320), "Czas", fill="white", font=f(60))
        draw.text((100,400), val, fill="white", font=f(110))
        draw.text((100,540), "Top artysta", fill="white", font=f(60))
        draw.text((100,620), topA, fill="white", font=f(80))
        draw.text((100,760), "Top utwór", fill="white", font=f(60))
        draw.text((100,840), topT, fill="white", font=f(60))
        draw.text((100,1000), "Dni", fill="white", font=f(60))
        draw.text((100,1080), str(days), fill="white", font=f(90))
        draw.text((100,1220), "Utwory", fill="white", font=f(60))
        draw.text((100,1300), str(tracks), fill="white", font=f(90))
        st.image(img, caption="Podgląd 1080x1920", use_column_width=True)
        st.download_button("Pobierz obraz", data=img.tobytes(), file_name="wrapped_poster.raw", mime="application/octet-stream")
else:
    st.info("Po lewej wczytaj pliki JSON i ustaw parametry.")
