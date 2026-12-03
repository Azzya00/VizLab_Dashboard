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

    # ==========================================
# FILTER PERIODE PENGAMATAN (PINDAHKAN KE ATAS)
# ==========================================
st.subheader("🗓️ Filter Periode Pengamatan")

min_date = df["DATE"].min().date()
max_date = df["DATE"].max().date()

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

if start_date > end_date:
    st.warning("Tanggal mulai tidak boleh melebihi tanggal akhir.")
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
# RINGKASAN KONDISI CUACA (SEKARANG SUDAH AMAN)
# ==========================================
st.header("📊 Ringkasan Kondisi Cuaca")

avg_temp = filtered_df["T2M"].mean()
avg_humidity = filtered_df["RH2M"].mean()
total_rain = filtered_df["PRECTOTCORR"].sum()
rainy_days = (filtered_df["PRECTOTCORR"] > 0).sum()
avg_wind = filtered_df["WS2M"].mean()

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Rata-rata Suhu", f"{avg_temp:.2f} °C")
col2.metric("Kelembapan", f"{avg_humidity:.2f} %")
col3.metric("Total Curah Hujan", f"{total_rain:.2f} mm")
col4.metric("Hari Hujan", f"{rainy_days} hari")
col5.metric("Kecepatan Angin", f"{avg_wind:.2f} m/s")

st.divider()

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
            "Juni-Agustus: Suhu relatif lebih rendah dan stabil, sehingga dapat dipertimbangkan untuk acara outdoor.\n"
            "September-Oktober: Suhu meningkat mendekati 30 °C. Pertimbangkan jadwal sore hari, area teduh, dan fasilitas air minum.\n"
            "November-Februari: Siapkan tenda atau lokasi indoor sebagai antisipasi apabila terjadi hujan." 
        ),

        "Kelembapan": (
            "November-Juni: Kelembapan relatif tinggi. Perhatikan sirkulasi udara, kapasitas AC, serta perlindungan peralatan elektronik dan dekorasi. \n"
            "Agustus-Oktober: Kelembapan cenderung lebih rendah. Periode ini dapat dipertimbangkan untuk acara outdoor dengan tetap memperhatikan suhu dan kebutuhan hidrasi. \n"
            "Mei dan Desember-Januari: Berikan perlindungan ekstra pada dekorasi, tata rias, dan peralatan acara karena kelembapan relatif tinggi."
        ),

        "Tekanan Udara": (
            "Juni-September: Tekanan udara cenderung lebih tinggi. Gunakan informasi ini sebagai pertimbangan pendukung dalam perencanaan acara outdoor. \n"
            "November-Mei: Tekanan udara lebih berfluktuasi. Perhatikan kondisi variabel cuaca lainnya dan siapkan lokasi alternatif untuk acara outdoor. \n"
            "Januari-Maret: Perhatikan perubahan kecepatan angin dan pastikan dekorasi serta perlengkapan outdoor terpasang dengan aman."
        ),

        "Kecepatan Angin": (
            "Kondisi Angin Sangat Tenang (November - September): Dengan kecepatan angin di bawah 0,25 m/s (kategori calm / angin tenang), hampir seluruh periode tahunan sangat aman untuk pemasangan dekorasi luar ruang, backdrop, spanduk, balon udara, maupun operasional drone dokumentasi tanpa risiko gangguan angin kencang. \n"
            "Antisipasi Peningkatan Angin (Akhir September - Oktober): Terjadi kenaikan kecepatan angin lebih dari 4 kali lipat dibanding rata-rata normal. Meskipun secara skala meteorologi masih tergolong sepoi ringan (light air), perencana acara tetap perlu memastikan pemberat tenda terpasang dengan baik, mengamankan dekorasi ringan (seperti kertas, kain tipis, atau rangkaian bunga tinggi), serta berhati-hati jika menggunakan efek khusus seperti confetti atau smoke/bubble machine di ruang terbuka agar arah sebarannya tetap terkendali. \n"
            "Perhatikan Sirkulasi Udara Acara Outdoor (Juni - Juli): Karena angin berada di titik paling tenang (mendekati 0 m/s), area outdoor yang tertutup tembok atau kerumunan padat berpotensi terasa pengap pada siang hari. Pastikan tata letak booth atau panggung memiliki jalur ventilasi alami yang baik."
        ),

        "Curah Hujan": (
            "Juli-Pertengahan Oktober: Curah hujan cenderung rendah. Periode ini dapat dipertimbangkan untuk acara outdoor, dengan tetap menyiapkan antisipasi cuaca. \n"
            "November-Juni: Frekuensi dan intensitas hujan cenderung lebih tinggi. Pertimbangkan venue indoor atau sediakan tenda dan lokasi alternatif. \n"
            "Maret: Terdapat penurunan intensitas hujan dibandingkan beberapa periode lainnya. Acara outdoor dapat dipertimbangkan dengan tetap menyiapkan rencana cadangan."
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
            "Suhu dan kelembapan bergerak saling berlawanan: saat cuaca panas (28–30 °C) udara cenderung kering, sedangkan saat cuaca sejuk (25–27 °C) udara justru sangat lembap/basah."
        )
    },

    "Kelembapan dan Curah Hujan": {
        "x": "RH2M",
        "y": "PRECTOTCORR",
        "x_label": "Kelembapan (%)",
        "y_label": "Curah Hujan (mm/hari)",
        "method": "spearman",
        "description": (
            "Kelembapan dan curah hujan bergerak searah secara konsisten: semakin tinggi tingkat kelembapan udara (terutama saat melewati batas rata-rata 85 %), semakin tinggi pula peluang dan intensitas turunnya hujan. "
        )
    },

    "Kecepatan Angin dan Curah Hujan": {
        "x": "WS2M",
        "y": "PRECTOTCORR",
        "x_label": "Kecepatan Angin (m/s)",
        "y_label": "Curah Hujan (mm/hari)",
        "method": "spearman",
        "description": (
            "Kecepatan angin dan curah hujan bergerak hampir tidak saling memengaruhi. Hujan lebat (> 30–55 mm/hari) tetap sering terjadi meskipun kondisi angin sangat tenang (0,00 – 0,17 m/s). Sebaliknya, pada hari-hari dengan kecepatan angin tertinggi (0,37 – 0,58 m/s), cuaca justru cenderung kering atau hanya gerimis ringan (< 12 mm/hari)."
            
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
            side="left",
            rangemode="tozero"  # Memaksa sumbu Y kiri mulai tepat dari 0
        ),
        yaxis2=dict(
            title="Rata-rata Curah Hujan Harian (mm/hari)",
            overlaying="y",
            side="right",
            showgrid=False,
            rangemode="tozero"  # Menghilangkan angka negatif (-0.96)
        ),
        legend=dict(
            title="Keterangan",
            orientation="h",    # Mengubah legenda menjadi horizontal
            yanchor="bottom",
            y=1.02,             # Meletakkan legenda di atas grafik (di bawah judul)
            xanchor="right",
            x=1
        ),
        margin=dict(t=100)      # Memberi ruang atas agar judul tidak bertabrakan dengan legenda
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
# PANDUAN REKOMENDASI KALENDER ACARA
# ==========================================

st.header("📅 Panduan Rekomendasi Kalender Acara")

st.caption(
    "Panduan perencanaan acara berdasarkan karakteristik "
    "cuaca historis Palangka Raya selama periode pengamatan."
)

# CATATAN PERIODE PENGAMATAN
st.info(
    "Rekomendasi berikut disusun berdasarkan data historis. "
    "Kondisi cuaca pada tahun berikutnya dapat berbeda, "
    "sehingga prakiraan cuaca tetap perlu diperiksa menjelang acara."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "🌤️ Outdoor Terbaik",
    "⛅ Periode Transisi",
    "🌧️ Perlu Diantisipasi",
    "📋 Ringkasan"
])


# ==========================================
# TAB 1: OUTDOOR TERBAIK
# ==========================================

with tab1:

    st.subheader("Bulan yang Direkomendasikan untuk Outdoor")

    st.caption(
        "Periode dengan curah hujan relatif rendah berdasarkan "
        "hasil pengamatan."
    )

    with st.container(border=True):

        st.markdown("### Agustus")
        st.markdown(
            "**Bulan dengan curah hujan terendah**"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Total Curah Hujan", "0,04 mm")

        with col2:
            st.metric("Hari Hujan", "2 hari")

        st.markdown(
            """
            **Alasan Cuaca**

            Curah hujan sangat rendah, dengan suhu rata-rata
            berada di kisaran 26 °C.

            **Panduan Venue dan Waktu**
            - Lapangan, taman, dan area terbuka dapat dipertimbangkan.
            - Jadwal acara lebih fleksibel, tetapi tetap periksa prakiraan cuaca.

            **Dekorasi dan Logistik**
            - Dekorasi outdoor dapat lebih leluasa direncanakan.
            - Tetap sediakan area teduh dan air minum.
            - Perhatikan keamanan instalasi dekorasi dan perlengkapan acara.
            """
        )

    with st.container(border=True):

        st.markdown("### Juli dan September")
        st.markdown(
            "**Curah hujan relatif rendah dengan penyesuaian suhu**"
        )

        st.markdown(
            """
            **Alasan Cuaca**

            Curah hujan relatif minim. Namun, September menunjukkan
            peningkatan suhu hingga mendekati 30 °C.

            **Panduan Venue dan Waktu**
            - Juli: Acara outdoor dapat dipertimbangkan dengan jadwal fleksibel.
            - September: Utamakan jadwal sore hingga malam hari.

            **Dekorasi dan Logistik**
            - Sediakan kanopi atau area berteduh.
            - Siapkan kipas pendingin dan tempat air minum.
            - Pastikan tenda dan dekorasi terpasang dengan aman.
            """
        )


# ==========================================
# TAB 2: PERIODE TRANSISI
# ==========================================

with tab2:

    st.subheader("Bulan dengan Kebutuhan Persiapan Tambahan")

    st.caption(
        "Periode yang memerlukan pertimbangan lebih lanjut "
        "terhadap frekuensi dan intensitas hujan."
    )

    with st.container(border=True):

        st.markdown("### Maret, Mei, dan Oktober")

        st.markdown(
            """
            **Alasan Cuaca**

            Ketiga bulan memiliki karakteristik curah hujan yang
            perlu diperhatikan. Oktober mencatat frekuensi hari
            hujan yang tinggi, meskipun didominasi hujan sangat ringan.

            **Panduan Venue dan Waktu**
            - Pertimbangkan venue semi-outdoor dengan akses ke ruang tertutup.
            - Siapkan alternatif lokasi apabila hujan terjadi.
            - Tentukan jadwal berdasarkan prakiraan cuaca menjelang acara.

            **Dekorasi dan Logistik**
            - Sediakan payung dan kanopi penghubung antararea.
            - Lindungi dekorasi dan perlengkapan elektronik.
            - Hindari penggunaan material yang mudah rusak terkena air.
            """
        )


# ==========================================
# TAB 3: PERIODE YANG PERLU DIANTISIPASI
# ==========================================

with tab3:

    st.subheader("Bulan dengan Risiko Hujan Lebih Tinggi")

    st.caption(
        "Acara outdoor murni memerlukan persiapan ekstra "
        "pada periode berikut."
    )

    with st.container(border=True):

        st.markdown("### Desember dan April")
        st.markdown(
            "**Periode dengan akumulasi hujan tinggi**"
        )

        st.markdown(
            """
            **Alasan Cuaca**

            Desember mencatat curah hujan tertinggi sebesar
            395,69 mm. April juga menunjukkan akumulasi dan
            frekuensi hujan dengan intensitas sedang hingga lebat
            yang perlu diperhatikan.

            **Panduan Venue dan Waktu**
            - Prioritaskan gedung indoor atau area tertutup.
            - Hindari penggunaan ruang terbuka tanpa perlindungan hujan.

            **Dekorasi dan Logistik**
            - Siapkan tenda tertutup apabila menggunakan area semi-outdoor.
            - Gunakan alas lantai yang sesuai untuk mengantisipasi genangan.
            - Lindungi sound system, instalasi listrik, dan dekorasi dari air.
            - Pastikan sistem drainase lokasi berfungsi dengan baik.
            """
        )

    with st.container(border=True):

        st.markdown("### November, Januari, Februari, dan Juni")
        st.markdown(
            "**Frekuensi hujan dan kelembapan relatif tinggi**"
        )

        st.markdown(
            """
            **Alasan Cuaca**

            Hujan tercatat cukup sering, sekitar 25–30 hari
            dalam beberapa bulan pengamatan, disertai kelembapan
            yang relatif tinggi.

            **Panduan Venue dan Waktu**
            - Pertimbangkan venue indoor atau semi-outdoor tertutup.
            - Pastikan ruangan memiliki ventilasi dan sirkulasi udara baik.

            **Dekorasi dan Logistik**
            - Lindungi dekorasi bunga dan perlengkapan elektronik.
            - Perhatikan kapasitas AC dan sirkulasi udara.
            - Siapkan perlindungan tambahan untuk perlengkapan acara.
            """
        )


# ==========================================
# TAB 4: RINGKASAN KEPUTUSAN
# ==========================================

with tab4:

    st.subheader("Ringkasan Rekomendasi Bulanan")

    st.caption(
        "Ringkasan pilihan periode, konsep venue, dan fokus "
        "persiapan untuk membantu pengambilan keputusan."
    )

    summary_data = {
        "Kategori": [
            "Outdoor terbaik",
            "Outdoor dengan penyesuaian",
            "Periode transisi",
            "Perlu dihindari untuk outdoor murni",
            "Perlu dihindari untuk outdoor murni"
        ],
        "Bulan": [
            "Agustus",
            "Juli dan September",
            "Maret, Mei, Oktober",
            "Desember dan April",
            "November, Januari, Februari, Juni"
        ],
        "Rekomendasi Venue": [
            "Full outdoor",
            "Outdoor dengan area teduh",
            "Semi-outdoor / indoor",
            "Indoor",
            "Indoor / semi-outdoor tertutup"
        ],
        "Fokus Persiapan": [
            "Area teduh dan air minum",
            "Peneduh, kipas, dan air minum",
            "Kanopi, payung, dan lokasi cadangan",
            "Tenda tertutup, flooring, dan perlindungan listrik",
            "Ventilasi, AC, dan perlindungan perlengkapan"
        ]
    }

    summary_df = pd.DataFrame(summary_data)

    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("**Hal yang perlu diperiksa menjelang hari pelaksanaan:**")

    st.markdown(
        """
        - Prakiraan curah hujan dan potensi hujan harian.
        - Suhu udara dan kebutuhan kenyamanan peserta.
        - Kecepatan angin untuk keamanan tenda dan dekorasi.
        - Kesiapan venue, akses lokasi, dan perlengkapan cadangan.
        """
    )

st.divider()

st.caption(
    "Sumber data: NASA POWER | Visualisasi Data | UNSIKA"
)
