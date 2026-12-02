import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

from scipy.stats import pearsonr, spearmanr

# Konfigurasi halaman
st.set_page_config(
    page_title="Weather Analytics Dashboard",
    page_icon="🌦️",
    layout="wide"
)

# Judul Dashboard
st.title("🌦️ Weather Analytics Dashboard Vizlab")
st.subheader("Analisis Meteorologi Harian - Palangka Raya")

st.markdown("""
Dashboard ini menyajikan analisis kondisi meteorologi
Palangka Raya berdasarkan data NASA POWER.
""")

st.divider()


# Memasukan Dataset

# Memasukan Dataset
DATA_PATH = (
    Path(__file__).parent
    / "data"
    / "(Kalimantan Palangka Raya) POWER_Point_Daily_20251101_20261031_002d21S_113d91E_LST.csv"
)

@st.cache_data
def load_data():

    # Membaca CSV dan melewati 13 baris metadata
    df = pd.read_csv(DATA_PATH, skiprows=13)

    # Variabel meteorologi
    variables = [
        "T2M",
        "RH2M",
        "PS",
        "WS2M",
        "PRECTOTCORR"
    ]

    # Konversi tipe data
    for col in variables:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    # Mengubah missing value -999 menjadi NaN
    df = df.replace(-999, np.nan)

    # Membuat tanggal dari YEAR dan DOY
    df["DATE"] = pd.to_datetime(
        df["YEAR"].astype(int).astype(str)
        + df["DOY"].astype(int).astype(str).str.zfill(3),
        format="%Y%j"
    )

    # Menghapus data yang tidak lengkap
    df = df.dropna(subset=variables)

    # Mengurutkan data
    df = df.sort_values("DATE").reset_index(drop=True)

    return df


# Membaca dataset secara otomatis
try:
    df = load_data()

except FileNotFoundError:
    st.error(
        "Dataset tidak ditemukan. "
        "Pastikan CSV berada di folder data."
    )
    st.stop()



# Filter Periode Pengamatan
st.subheader("🗓️ Filter Periode Pengamatan")

min_date = df["DATE"].min().date()
max_date = df["DATE"].max().date()

# Membuat dua kolom untuk kalender
filter_col1, filter_col2 = st.columns(2)

with filter_col1:
    start_date = st.date_input(
        "Tanggal Mulai",
        value=min_date,
        min_value=min_date,
        max_value=max_date,
        format="DD/MM/YYYY"
    )

with filter_col2:
    end_date = st.date_input(
        "Tanggal Akhir",
        value=max_date,
        min_value=min_date,
        max_value=max_date,
        format="DD/MM/YYYY"
    )

# Memastikan rentang tanggal valid
if start_date > end_date:
    st.warning(
        "Tanggal mulai tidak boleh melebihi tanggal akhir."
    )
    st.stop()

# Memfilter dataset berdasarkan tanggal
filtered_df = df[
    (df["DATE"].dt.date >= start_date) &
    (df["DATE"].dt.date <= end_date)
]

if filtered_df.empty:
    st.warning("Tidak ada data pada periode yang dipilih.")
    st.stop()

st.divider()


# ==========================================
# ANALISIS VARIABEL METEOROLOGI HARIAN
# ==========================================

st.header("📊 Analisis Variabel Meteorologi Harian")

st.caption(
    "Pilih salah satu variabel untuk melihat pola perubahan "
    "harian, kecenderungan 14 hari, dan perbandingan dengan "
    "rata-rata selama periode pengamatan."
)

# Pilihan lima variabel
selected_variable = st.radio(
    "Pilih Variabel:",
    [
        "Suhu",
        "Kelembapan",
        "Tekanan Udara",
        "Kecepatan Angin",
        "Curah Hujan"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

st.divider()

# Informasi masing-masing variabel
variable_info = {
    "Suhu": {
        "column": "T2M",
        "title": "Perubahan Suhu Udara Harian",
        "y_label": "Suhu (°C)",
        "color": "#E76F51",
        "description": "suhu udara",
        "unit": "°C"
    },

    "Kelembapan": {
        "column": "RH2M",
        "title": "Perubahan Kelembapan Udara Harian",
        "y_label": "Kelembapan (%)",
        "color": "#2A9D8F",
        "description": "kelembapan udara",
        "unit": "%"
    },

    "Tekanan Udara": {
        "column": "PS",
        "title": "Perubahan Tekanan Udara Harian",
        "y_label": "Tekanan Udara",
        "color": "#457B9D",
        "description": "tekanan udara",
        "unit": ""
    },

    "Kecepatan Angin": {
        "column": "WS2M",
        "title": "Perubahan Kecepatan Angin Harian",
        "y_label": "Kecepatan Angin (m/s)",
        "color": "#8D6EAA",
        "description": "kecepatan angin",
        "unit": "m/s"
    },

    "Curah Hujan": {
        "column": "PRECTOTCORR",
        "title": "Perubahan Curah Hujan Harian",
        "y_label": "Curah Hujan (mm/hari)",
        "color": "#E9A23B",
        "description": "curah hujan",
        "unit": "mm"
    }
}

# Mengambil informasi variabel terpilih
info = variable_info[selected_variable]
column = info["column"]
unit = info["unit"]

# Memastikan data tersedia
if filtered_df.empty:

    st.warning("Tidak ada data pada periode yang dipilih.")

else:

    # Menyiapkan data analisis
    analysis_df = filtered_df.copy()

    # Menghitung Moving Average 14 Hari
    analysis_df["MA14"] = (
        analysis_df[column]
        .rolling(window=14)
        .mean()
    )

    # Menghitung statistik
    average = analysis_df[column].mean()
    maximum = analysis_df[column].max()
    minimum = analysis_df[column].min()

    max_date = analysis_df.loc[
        analysis_df[column].idxmax(), "DATE"
    ]

    min_date = analysis_df.loc[
        analysis_df[column].idxmin(), "DATE"
    ]

    # ==========================================
    # MEMBUAT GRAFIK
    # ==========================================

    fig = go.Figure()

    # Data harian
    if selected_variable == "Curah Hujan":

        fig.add_trace(
            go.Bar(
                x=analysis_df["DATE"],
                y=analysis_df[column],
                name="Curah Hujan Harian",
                marker_color=info["color"],
                opacity=0.65
            )
        )

    else:

        fig.add_trace(
            go.Scatter(
                x=analysis_df["DATE"],
                y=analysis_df[column],
                mode="lines",
                name="Data Harian",
                line=dict(
                    color=info["color"],
                    width=1
                )
            )
        )

    # Moving Average 14 Hari
    fig.add_trace(
        go.Scatter(
            x=analysis_df["DATE"],
            y=analysis_df["MA14"],
            mode="lines",
            name="Moving Average 14 Hari",
            line=dict(
                color="#B22222",
                width=3
            )
        )
    )

    # Garis rata-rata seluruh periode
    fig.add_hline(
        y=average,
        line_dash="dash",
        line_color="#333333",
        annotation_text=f"Rata-rata: {average:.2f} {unit}",
        annotation_position="top left"
    )

    # Pengaturan tampilan grafik
    fig.update_layout(
        title=info["title"],
        xaxis_title="Tanggal",
        yaxis_title=info["y_label"],
        hovermode="x unified",
        template="plotly_white",
        legend_title="Keterangan",
        height=500
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Catatan: MA14 menghitung rata-rata bergerak dari "
        "14 hari pengamatan. Karena itu, garis MA14 baru "
        "muncul setelah tersedia 14 hari data."
    )

    # ==========================================
    # RINGKASAN STATISTIK
    # ==========================================

    st.subheader("Ringkasan Statistik")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Rata-rata",
        f"{average:.2f} {unit}"
    )

    col2.metric(
        "Nilai Tertinggi",
        f"{maximum:.2f} {unit}"
    )

    col3.metric(
        "Nilai Terendah",
        f"{minimum:.2f} {unit}"
    )

    # ==========================================
    # KESIMPULAN
    # ==========================================

    st.markdown("**Kesimpulan:**")

    st.write(
        f"""
        Pada periode pengamatan yang dipilih, {info["description"]}
        memiliki nilai rata-rata sebesar {average:.2f} {unit}.

        Nilai tertinggi tercatat sebesar {maximum:.2f} {unit}
        pada {max_date.strftime('%d %B %Y')},
        sedangkan nilai terendah sebesar {minimum:.2f} {unit}
        pada {min_date.strftime('%d %B %Y')}.
        """
    )

    # ==========================================
    # REKOMENDASI
    # ==========================================

    recommendations = {
        "Suhu": (
            "Perhatikan perubahan suhu harian untuk memahami "
            "kecenderungan kondisi termal di Palangka Raya."
        ),

        "Kelembapan": (
            "Amati perubahan kelembapan untuk memahami kondisi "
            "udara dan keterkaitannya dengan variabel cuaca lain."
        ),

        "Tekanan Udara": (
            "Perhatikan perubahan tekanan udara sebagai salah satu "
            "indikator dinamika kondisi atmosfer."
        ),

        "Kecepatan Angin": (
            "Amati perubahan kecepatan angin untuk memahami pola "
            "pergerakan udara selama periode pengamatan."
        ),

        "Curah Hujan": (
            "Perhatikan hari dengan curah hujan tinggi dan periode "
            "tanpa hujan untuk memahami pola distribusi hujan."
        )
    }

    st.info(
        "Rekomendasi: "
        + recommendations[selected_variable]
    )

st.divider()


# ==========================================
# ANALISIS HUBUNGAN ANTARVARIABEL
# ==========================================

st.header("💧 Analisis Hubungan Antarvariabel Meteorologi")

st.caption(
    "Pilih pasangan variabel untuk memahami keterkaitan "
    "kondisi cuaca yang dapat menjadi bahan pertimbangan "
    "dalam perencanaan acara di Palangka Raya."
)

# Pilihan pasangan variabel
relationship_info = {
    "Suhu dan Kelembapan": {
        "x": "T2M",
        "y": "RH2M",
        "x_label": "Suhu (°C)",
        "y_label": "Kelembapan (%)",
        "method": "pearson",
        "description": (
            "Hubungan suhu dan kelembapan membantu memahami "
            "karakteristik kondisi udara selama periode pengamatan."
        )
    },

    "Kelembapan dan Curah Hujan": {
        "x": "RH2M",
        "y": "PRECTOTCORR",
        "x_label": "Kelembapan (%)",
        "y_label": "Curah Hujan (mm/hari)",
        "method": "spearman",
        "description": (
            "Hubungan kelembapan dan curah hujan membantu "
            "memahami keterkaitan kondisi udara dengan pola hujan."
        )
    },

    "Kecepatan Angin dan Curah Hujan": {
        "x": "WS2M",
        "y": "PRECTOTCORR",
        "x_label": "Kecepatan Angin (m/s)",
        "y_label": "Curah Hujan (mm/hari)",
        "method": "spearman",
        "description": (
            "Hubungan kecepatan angin dan curah hujan memberikan "
            "informasi pendukung mengenai kondisi cuaca "
            "untuk kegiatan luar ruangan."
        )
    }
}

selected_relationship = st.selectbox(
    "Pilih hubungan variabel:",
    list(relationship_info.keys())
)

info = relationship_info[selected_relationship]

x_column = info["x"]
y_column = info["y"]
method = info["method"]

# Menyiapkan data
relationship_df = filtered_df[
    [x_column, y_column]
].dropna()

# Memastikan data mencukupi
if len(relationship_df) < 2:

    st.warning(
        "Data tidak mencukupi untuk melakukan analisis hubungan."
    )

elif (
    relationship_df[x_column].nunique() < 2
    or relationship_df[y_column].nunique() < 2
):

    st.warning(
        "Analisis korelasi tidak dapat dilakukan karena "
        "salah satu variabel tidak memiliki variasi nilai."
    )

else:

    # Menghitung korelasi
    if method == "pearson":

        corr, p_value = pearsonr(
            relationship_df[x_column],
            relationship_df[y_column]
        )

        method_name = "Pearson"

    else:

        corr, p_value = spearmanr(
            relationship_df[x_column],
            relationship_df[y_column]
        )

        method_name = "Spearman"

    # ==========================================
    # SCATTER PLOT
    # ==========================================

    fig = px.scatter(
        relationship_df,
        x=x_column,
        y=y_column,
        labels={
            x_column: info["x_label"],
            y_column: info["y_label"]
        },
        title=f"Hubungan {selected_relationship}",
        opacity=0.65
    )

    fig.update_traces(
        marker=dict(size=8)
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title=info["x_label"],
        yaxis_title=info["y_label"],
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ==========================================
    # HASIL KORELASI
    # ==========================================

    st.subheader("Hasil Analisis Korelasi")

    col1, col2 = st.columns(2)

    col1.metric(
        f"Korelasi {method_name}",
        f"{corr:.4f}"
    )

    col2.metric(
        "P-Value",
        f"{p_value:.3e}"
    )

    # Interpretasi kekuatan korelasi
    abs_corr = abs(corr)

    if abs_corr < 0.20:
        strength = "sangat lemah"

    elif abs_corr < 0.40:
        strength = "lemah"

    elif abs_corr < 0.60:
        strength = "sedang"

    elif abs_corr < 0.80:
        strength = "kuat"

    else:
        strength = "sangat kuat"

    if corr > 0:
        direction = "positif"
    elif corr < 0:
        direction = "negatif"
    else:
        direction = "tidak menunjukkan arah hubungan"

    st.markdown("**Kesimpulan:**")

    st.write(
        f"""
        Hasil analisis menggunakan korelasi {method_name}
        menunjukkan hubungan {direction} dengan kekuatan
        {strength}, dengan nilai korelasi sebesar {corr:.4f}.
        """
    )

    if p_value < 0.05:

        st.success(
            "Hubungan tersebut signifikan secara statistik "
            "pada taraf signifikansi 5%."
        )

    else:

        st.warning(
            "Belum terdapat bukti statistik yang cukup "
            "untuk menyatakan hubungan tersebut signifikan "
            "pada taraf signifikansi 5%."
        )

    # Penjelasan sesuai pasangan variabel
    st.info(info["description"])

    st.caption(
        "Catatan: Korelasi menunjukkan keterkaitan antarvariabel, "
        "bukan hubungan sebab-akibat. Hasil ini juga tidak "
        "digunakan sebagai prediksi cuaca."
    )

st.divider()


# ==========================================
# HEATMAP KORELASI SELURUH VARIABEL
# ==========================================

st.subheader("Peta Korelasi Seluruh Variabel")

st.caption(
    "Heatmap memberikan gambaran umum arah dan kekuatan "
    "hubungan antarsemua variabel meteorologi."
)

correlation_columns = [
    "T2M",
    "RH2M",
    "PS",
    "WS2M",
    "PRECTOTCORR"
]

correlation_labels = {
    "T2M": "Suhu",
    "RH2M": "Kelembapan",
    "PS": "Tekanan Udara",
    "WS2M": "Kecepatan Angin",
    "PRECTOTCORR": "Curah Hujan"
}

heatmap_df = filtered_df[
    correlation_columns
].corr(method="spearman")

heatmap_df = heatmap_df.rename(
    index=correlation_labels,
    columns=correlation_labels
)


fig_heatmap = go.Figure(
    data=go.Heatmap(
        z=heatmap_df.values,
        x=heatmap_df.columns,
        y=heatmap_df.index,
        text=heatmap_df.values,
        texttemplate="%{text:.2f}",
        colorscale="RdBu",
        zmin=-1,
        zmax=1,
        colorbar_title="Korelasi"
    )
)

fig_heatmap.update_layout(
    title="Korelasi Spearman Antarvariabel",
    template="plotly_white",
    height=500,
    xaxis_title="Variabel",
    yaxis_title="Variabel"
)

st.plotly_chart(
    fig_heatmap,
    use_container_width=True
)

st.caption(
    "Nilai mendekati +1 menunjukkan hubungan positif, "
    "mendekati -1 menunjukkan hubungan negatif, "
    "dan mendekati 0 menunjukkan hubungan monotonik yang lemah."
)

# ==========================================
# ANALISIS CURAH HUJAN BULANAN
# ==========================================

st.header("🌧️ Analisis Curah Hujan Bulanan")

st.caption(
    "Grafik membandingkan total akumulasi curah hujan "
    "dan rata-rata curah hujan harian pada setiap bulan."
)

# Menghitung total dan rata-rata curah hujan per bulan
monthly_rain = (
    filtered_df
    .set_index("DATE")["PRECTOTCORR"]
    .resample("MS")
    .agg(["sum", "mean", "count"])
    .reset_index()
)

monthly_rain.columns = [
    "Bulan",
    "Total_Curah_Hujan",
    "Rata_Rata_Harian",
    "Jumlah_Hari"
]

monthly_rain["Label_Bulan"] = (
    monthly_rain["Bulan"].dt.strftime("%b %Y")
)

if monthly_rain.empty:

    st.warning("Data curah hujan tidak tersedia.")

else:

    # Membuat grafik dengan dua sumbu Y
    fig3 = go.Figure()

    # Batang: total curah hujan bulanan
    fig3.add_trace(
        go.Bar(
            x=monthly_rain["Label_Bulan"],
            y=monthly_rain["Total_Curah_Hujan"],
            name="Total Curah Hujan",
            marker_color="#457B9D",
            yaxis="y"
        )
    )

    # Garis: rata-rata curah hujan harian
    fig3.add_trace(
        go.Scatter(
            x=monthly_rain["Label_Bulan"],
            y=monthly_rain["Rata_Rata_Harian"],
            name="Rata-rata Curah Hujan Harian",
            mode="lines+markers",
            line=dict(
                color="#E76F51",
                width=3
            ),
            marker=dict(size=8),
            yaxis="y2"
        )
    )

    fig3.update_layout(
        title="Total dan Rata-rata Curah Hujan Bulanan",
        template="plotly_white",
        height=500,
        hovermode="x unified",
        xaxis=dict(
            title="Bulan"
        ),
        yaxis=dict(
            title="Total Curah Hujan (mm)",
            side="left"
        ),
        yaxis2=dict(
            title="Rata-rata Curah Hujan Harian (mm/hari)",
            overlaying="y",
            side="right",
            showgrid=False
        ),
        legend=dict(
            title="Keterangan"
        )
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # ==========================================
    # RINGKASAN CURAH HUJAN BULANAN
    # ==========================================

    st.subheader("Ringkasan Curah Hujan Bulanan")

    wettest = monthly_rain.loc[
        monthly_rain["Total_Curah_Hujan"].idxmax()
    ]

    driest = monthly_rain.loc[
        monthly_rain["Total_Curah_Hujan"].idxmin()
    ]

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Hujan Tertinggi",
        f"{wettest['Total_Curah_Hujan']:.2f} mm",
        wettest["Label_Bulan"]
    )

    col2.metric(
        "Total Hujan Terendah",
        f"{driest['Total_Curah_Hujan']:.2f} mm",
        driest["Label_Bulan"]
    )

    st.markdown("**Kesimpulan:**")

    st.write(
        f"""
        Akumulasi curah hujan tertinggi terjadi pada
        {wettest['Label_Bulan']} sebesar
        {wettest['Total_Curah_Hujan']:.2f} mm.

        Sementara itu, akumulasi curah hujan terendah terjadi pada
        {driest['Label_Bulan']} sebesar
        {driest['Total_Curah_Hujan']:.2f} mm.
        """
    )

    st.caption(
        "Catatan: Rata-rata curah hujan harian dihitung dari "
        "total curah hujan dibagi jumlah hari yang memiliki "
        "data pada bulan tersebut. Bulan dengan jumlah hari "
        "pengamatan berbeda perlu dibandingkan secara hati-hati."
    )

st.divider()



# ==========================================
# DISTRIBUSI KATEGORI INTENSITAS HUJAN BULANAN
# ==========================================

st.header("🌧️ Distribusi Intensitas Hujan Bulanan")

st.caption(
    "Grafik menunjukkan jumlah hari berdasarkan kategori "
    "intensitas curah hujan harian pada setiap bulan. "
    "Angka di atas batang menunjukkan total hari hujan."
)

# Menyalin data
rain_category_df = filtered_df.copy()

# Mengelompokkan intensitas curah hujan
conditions = [
    (rain_category_df["PRECTOTCORR"] > 0) &
    (rain_category_df["PRECTOTCORR"] < 5),

    (rain_category_df["PRECTOTCORR"] >= 5) &
    (rain_category_df["PRECTOTCORR"] < 20),

    (rain_category_df["PRECTOTCORR"] >= 20) &
    (rain_category_df["PRECTOTCORR"] < 50),

    (rain_category_df["PRECTOTCORR"] >= 50)
]

categories = [
    "Sangat Ringan",
    "Ringan",
    "Sedang",
    "Lebat"
]

rain_category_df["Kategori_Hujan"] = np.select(
    conditions,
    categories,
    default="Tidak Hujan"
)

# Membuat kolom bulan
rain_category_df["Bulan"] = (
    rain_category_df["DATE"].dt.to_period("M")
)

# Menghitung jumlah hari setiap kategori per bulan
monthly_category = (
    rain_category_df[
        rain_category_df["Kategori_Hujan"].isin(categories)
    ]
    .groupby(["Bulan", "Kategori_Hujan"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=categories, fill_value=0)
)

# Menghitung total hari hujan per bulan
monthly_category["Total_Hari_Hujan"] = (
    monthly_category[categories].sum(axis=1)
)

# Menghitung total hari pengamatan per bulan
total_hari_pengamatan = (
    rain_category_df.groupby("Bulan").size()
)

# Menghitung hari tanpa hujan
monthly_category["Hari_Tanpa_Hujan"] = (
    total_hari_pengamatan
    - monthly_category["Total_Hari_Hujan"]
)

# Mengubah indeks bulan menjadi kolom
monthly_category = monthly_category.reset_index()

monthly_category["Bulan"] = (
    monthly_category["Bulan"].astype(str)
)

# Mengubah data menjadi format panjang untuk Plotly
plot_category = monthly_category.melt(
    id_vars="Bulan",
    value_vars=categories,
    var_name="Kategori Hujan",
    value_name="Jumlah Hari"
)

# Urutan warna setiap kategori
rain_colors = {
    "Sangat Ringan": "#A8DADC",
    "Ringan": "#457B9D",
    "Sedang": "#F4A261",
    "Lebat": "#E76F51"
}

if monthly_category.empty:

    st.warning("Data curah hujan tidak tersedia.")

else:

    # ==========================================
    # MEMBUAT STACKED BAR CHART
    # ==========================================

    fig_rain_category = px.bar(
        plot_category,
        x="Bulan",
        y="Jumlah Hari",
        color="Kategori Hujan",
        barmode="stack",
        category_orders={
            "Kategori Hujan": categories
        },
        color_discrete_map=rain_colors,
        title="Jumlah Hari Berdasarkan Intensitas Hujan"
    )

    # Menambahkan angka total hari hujan di atas batang
    fig_rain_category.add_trace(
        go.Scatter(
            x=monthly_category["Bulan"],
            y=monthly_category["Total_Hari_Hujan"],
            text=monthly_category[
                "Total_Hari_Hujan"
            ].astype(int).astype(str),
            mode="text",
            textposition="top center",
            textfont=dict(
                size=13,
                color="black"
            ),
            showlegend=False,
            hoverinfo="skip"
        )
    )

    # Pengaturan tampilan grafik
    fig_rain_category.update_layout(
        template="plotly_white",
        height=500,
        xaxis_title="Bulan",
        yaxis_title="Jumlah Hari",
        legend_title="Kategori Hujan",
        hovermode="x unified"
    )

    # Memberikan ruang di atas batang untuk angka total
    fig_rain_category.update_yaxes(
        range=[
            0,
            max(
                31,
                monthly_category["Total_Hari_Hujan"].max() + 5
            )
        ]
    )

    st.plotly_chart(
        fig_rain_category,
        use_container_width=True
    )

    # ==========================================
    # RINGKASAN INTENSITAS HUJAN
    # ==========================================

    st.subheader("Ringkasan Intensitas Hujan")

    total_per_category = monthly_category[categories].sum()

    total_hujan = monthly_category[
        "Total_Hari_Hujan"
    ].sum()

    total_tidak_hujan = monthly_category[
        "Hari_Tanpa_Hujan"
    ].sum()

    col1, col2, col3, col4, col5 = st.columns(5)

    for col, category in zip(
        [col1, col2, col3, col4],
        categories
    ):
        col.metric(
            category,
            f"{int(total_per_category[category])} hari"
        )

    col5.metric(
        "Tidak Hujan",
        f"{int(total_tidak_hujan)} hari"
    )

    # ==========================================
    # KESIMPULAN
    # ==========================================

    most_common = total_per_category.idxmax()

    st.markdown("**Kesimpulan:**")

    st.write(
        f"""
        Selama periode pengamatan, tercatat sebanyak
        {int(total_hujan)} hari hujan dan
        {int(total_tidak_hujan)} hari tanpa hujan.

        Kategori intensitas hujan yang paling sering tercatat
        adalah **{most_common}**, sebanyak
        {int(total_per_category[most_common])} hari.
        """
    )

    st.caption(
        "Kategori sangat ringan: lebih dari 0 hingga kurang dari 5 mm/hari; "
        "ringan: 5 hingga kurang dari 20 mm/hari; "
        "sedang: 20 hingga kurang dari 50 mm/hari; "
        "lebat: 50 mm/hari atau lebih. "
        "Hari tanpa hujan tidak ditampilkan sebagai bagian batang."
    )

st.divider()


st.header("📈 Distribusi Curah Hujan Harian")

fig4 = px.histogram(
    filtered_df,
    x="PRECTOTCORR",
    nbins=25,
    title="Distribusi Intensitas Curah Hujan Harian",
    labels={
        "PRECTOTCORR": "Curah Hujan (mm/hari)",
        "count": "Jumlah Hari"
    }
)

fig4.update_layout(
    template="plotly_white"
)

st.plotly_chart(fig4, use_container_width=True)

rain_median = filtered_df["PRECTOTCORR"].median()

st.markdown("**Kesimpulan:**")

st.write(
    f"""
    Median curah hujan harian sebesar {rain_median:.2f} mm.
    Histogram memperlihatkan bagaimana frekuensi
    pengamatan tersebar berdasarkan intensitas hujan.
    """
)

st.info(
    "Rekomendasi: Perhatikan rentang curah hujan yang "
    "paling sering muncul untuk memahami karakteristik "
    "hujan harian. Nilai ekstrem juga perlu diperhatikan "
    "karena dapat memengaruhi total curah hujan bulanan."
)

# Menghitung statistik umum
avg_temp = filtered_df["T2M"].mean()
avg_humidity = filtered_df["RH2M"].mean()
total_rain = filtered_df["PRECTOTCORR"].sum()
rainy_days = (filtered_df["PRECTOTCORR"] > 0).sum()

st.divider()


# ==========================================
# PERBANDINGAN KARAKTERISTIK CUACA ANTARBULAN
# ==========================================

st.header("📊 Perbandingan Karakteristik Cuaca Antarbulan")

st.caption(
    "Pilih dua bulan untuk membandingkan karakteristik "
    "meteorologi berdasarkan data historis."
)

# Menyalin data hasil filter
comparison_df = filtered_df.copy()

# Membuat kolom periode bulan
comparison_df["Bulan"] = (
    comparison_df["DATE"].dt.to_period("M")
)

# Mengambil daftar bulan yang tersedia
available_months = sorted(
    comparison_df["Bulan"].unique()
)

month_options = [
    str(month) for month in available_months
]

if len(month_options) < 2:

    st.warning(
        "Pilih periode pengamatan yang mencakup "
        "minimal dua bulan untuk melakukan perbandingan."
    )

else:

    # Pilihan dua bulan
    col1, col2 = st.columns(2)

    with col1:
        month_1 = st.selectbox(
            "Pilih Bulan Pertama",
            month_options,
            index=0
        )

    with col2:
        month_2 = st.selectbox(
            "Pilih Bulan Kedua",
            month_options,
            index=1
        )

    if month_1 == month_2:

        st.warning(
            "Silakan pilih dua bulan yang berbeda."
        )

    else:

        # Mengambil data masing-masing bulan
        data_1 = comparison_df[
            comparison_df["Bulan"].astype(str) == month_1
        ]

        data_2 = comparison_df[
            comparison_df["Bulan"].astype(str) == month_2
        ]

        # Menghitung statistik setiap bulan
        comparison_result = pd.DataFrame({
            "Variabel": [
                "Suhu",
                "Kelembapan",
                "Kecepatan Angin",
                "Curah Hujan",
                "Hari Hujan"
            ],

            month_1: [
                data_1["T2M"].mean(),
                data_1["RH2M"].mean(),
                data_1["WS2M"].mean(),
                data_1["PRECTOTCORR"].sum(),
                (data_1["PRECTOTCORR"] > 0).sum()
            ],

            month_2: [
                data_2["T2M"].mean(),
                data_2["RH2M"].mean(),
                data_2["WS2M"].mean(),
                data_2["PRECTOTCORR"].sum(),
                (data_2["PRECTOTCORR"] > 0).sum()
            ]
        })

        # ==========================================
        # GRAFIK PERBANDINGAN
        # ==========================================

        st.subheader("Grafik Perbandingan")

        # Setiap variabel memiliki satuan berbeda,
        # sehingga ditampilkan dalam grafik terpisah.

        chart_variables = [
            {
                "name": "Suhu",
                "unit": "°C",
                "color": "#E76F51"
            },
            {
                "name": "Kelembapan",
                "unit": "%",
                "color": "#2A9D8F"
            },
            {
                "name": "Kecepatan Angin",
                "unit": "m/s",
                "color": "#8D6EAA"
            },
            {
                "name": "Curah Hujan",
                "unit": "mm",
                "color": "#457B9D"
            },
            {
                "name": "Hari Hujan",
                "unit": "hari",
                "color": "#F4A261"
            }
        ]

        for item in chart_variables:

            variable = item["name"]

            chart_df = pd.DataFrame({
                "Bulan": [month_1, month_2],
                "Nilai": [
                    comparison_result.loc[
                        comparison_result["Variabel"] == variable,
                        month_1
                    ].iloc[0],
                    comparison_result.loc[
                        comparison_result["Variabel"] == variable,
                        month_2
                    ].iloc[0]
                ]
            })

            fig_comparison = px.bar(
                chart_df,
                x="Bulan",
                y="Nilai",
                text_auto=".2f",
                title=f"Perbandingan {variable}",
                color_discrete_sequence=[item["color"]]
            )

            fig_comparison.update_layout(
                template="plotly_white",
                height=350,
                xaxis_title="Bulan",
                yaxis_title=f"{variable} ({item['unit']})",
                showlegend=False
            )

            st.plotly_chart(
                fig_comparison,
                use_container_width=True
            )

        # ==========================================
        # TABEL PERBANDINGAN
        # ==========================================

        st.subheader("Tabel Perbandingan")

        st.dataframe(
            comparison_result.set_index("Variabel").round(2),
            use_container_width=True
        )

        # ==========================================
        # RINGKASAN PERBANDINGAN
        # ==========================================

        st.subheader("Ringkasan Perbandingan")

        for variable in [
            "Suhu",
            "Kelembapan",
            "Kecepatan Angin",
            "Curah Hujan",
            "Hari Hujan"
        ]:

            value_1 = comparison_result.loc[
                comparison_result["Variabel"] == variable,
                month_1
            ].iloc[0]

            value_2 = comparison_result.loc[
                comparison_result["Variabel"] == variable,
                month_2
            ].iloc[0]

            if value_1 > value_2:
                result = month_1
                difference = value_1 - value_2

            elif value_2 > value_1:
                result = month_2
                difference = value_2 - value_1

            else:
                result = "Kedua bulan memiliki nilai yang sama"
                difference = 0

            st.write(
                f"**{variable}:** {result} "
                f"memiliki nilai lebih tinggi dengan "
                f"selisih {difference:.2f}."
                if difference > 0
                else f"**{variable}:** Kedua bulan memiliki nilai yang sama."
            )

        st.caption(
            "Catatan: Perbandingan ini menggambarkan perbedaan "
            "data historis, bukan prediksi kondisi cuaca pada "
            "bulan yang sama di tahun berikutnya."
        )

st.divider()


st.header("📝 Kesimpulan dan Rekomendasi Umum")

st.markdown("### Kesimpulan")

st.write(
    f"""
    Berdasarkan data meteorologi pada periode yang dipilih,
    diperoleh rata-rata suhu sebesar {avg_temp:.2f} °C,
    kelembapan sebesar {avg_humidity:.2f}%, dan
    total curah hujan sebesar {total_rain:.2f} mm.

    Jumlah hari hujan tercatat sebanyak {rainy_days} hari.

    Hasil analisis menunjukkan karakteristik suhu,
    kelembapan, dan curah hujan yang dapat diamati
    melalui perubahan waktu, distribusi data,
    serta hubungan antarvariabel.
    """
)

st.markdown("### Rekomendasi")

st.write(
    """
    1. Melakukan pemantauan perubahan suhu secara berkala
       menggunakan tren Moving Average.

    2. Memperhatikan perubahan kelembapan untuk memahami
       karakteristik kondisi atmosfer.

    3. Memantau perubahan curah hujan bulanan untuk
       mengidentifikasi periode dengan curah hujan rendah.

    4. Melakukan analisis lanjutan terhadap hubungan
       antarvariabel meteorologi untuk memperoleh
       pemahaman yang lebih mendalam.
    """
)

st.caption(
    "Sumber data: NASA POWER | Visualisasi Data | UNSIKA"
)
