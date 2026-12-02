import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

from scipy.stats import pearsonr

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

st.divider()

st.header("📊 Ringkasan Kondisi Cuaca")

avg_temp = filtered_df["T2M"].mean()

avg_humidity = filtered_df["RH2M"].mean()

total_rain = filtered_df["PRECTOTCORR"].sum()

rainy_days = (
    filtered_df["PRECTOTCORR"] > 0
).sum()

avg_wind = filtered_df["WS2M"].mean()


col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Rata-rata Suhu",
    f"{avg_temp:.2f} °C"
)

col2.metric(
    "Kelembapan",
    f"{avg_humidity:.2f} %"
)

col3.metric(
    "Total Curah Hujan",
    f"{total_rain:.2f} mm"
)

col4.metric(
    "Hari Hujan",
    f"{rainy_days} hari"
)

col5.metric(
    "Kecepatan Angin",
    f"{avg_wind:.2f} m/s"
)

st.divider()

st.header("🌡️ Analisis Suhu Udara")

temp_df = filtered_df.copy()

temp_df["MA14"] = (
    temp_df["T2M"]
    .rolling(window=14)
    .mean()
)

fig1 = go.Figure()

# Suhu harian
fig1.add_trace(
    go.Scatter(
        x=temp_df["DATE"],
        y=temp_df["T2M"],
        mode="lines",
        name="Suhu Harian",
        line=dict(color="#F08080", width=1)
    )
)

# Moving Average
fig1.add_trace(
    go.Scatter(
        x=temp_df["DATE"],
        y=temp_df["MA14"],
        mode="lines",
        name="Moving Average 14 Hari",
        line=dict(color="#B22222", width=3)
    )
)

# Rata-rata seluruh periode yang difilter
fig1.add_hline(
    y=avg_temp,
    line_dash="dash",
    annotation_text=f"Rata-rata: {avg_temp:.2f} °C"
)

fig1.update_layout(
    title="Perubahan Suhu Udara Harian",
    xaxis_title="Tanggal",
    yaxis_title="Suhu (°C)",
    hovermode="x unified",
    template="plotly_white"
)

st.plotly_chart(fig1, use_container_width=True)

max_temp = filtered_df["T2M"].max()
min_temp = filtered_df["T2M"].min()

max_temp_date = filtered_df.loc[
    filtered_df["T2M"].idxmax(), "DATE"
]

min_temp_date = filtered_df.loc[
    filtered_df["T2M"].idxmin(), "DATE"
]

st.markdown("**Kesimpulan:**")

st.write(
    f"""
    Rata-rata suhu pada periode yang dipilih adalah
    {avg_temp:.2f} °C.

    Suhu tertinggi mencapai {max_temp:.2f} °C
    pada {max_temp_date.strftime('%d %B %Y')},
    sedangkan suhu terendah sebesar {min_temp:.2f} °C
    pada {min_temp_date.strftime('%d %B %Y')}.
    """
)

st.info(
    "Rekomendasi: Gunakan tren Moving Average untuk "
    "memantau kecenderungan perubahan suhu. "
    "Jika suhu menunjukkan peningkatan, pemantauan "
    "kondisi suhu dan kenyamanan lingkungan perlu diperhatikan."
)

st.divider()

st.header("💧 Hubungan Suhu dan Kelembapan")

corr, p_value = pearsonr(
    filtered_df["T2M"],
    filtered_df["RH2M"]
)

fig2 = px.scatter(
    filtered_df,
    x="T2M",
    y="RH2M",
    color="PRECTOTCORR",
    color_continuous_scale="Viridis",
    labels={
        "T2M": "Suhu (°C)",
        "RH2M": "Kelembapan (%)",
        "PRECTOTCORR": "Curah Hujan (mm)"
    },
    title="Korelasi Suhu dan Kelembapan"
)

fig2.update_layout(
    template="plotly_white"
)

st.plotly_chart(fig2, use_container_width=True)

col1, col2 = st.columns(2)

col1.metric(
    "Korelasi Pearson",
    f"{corr:.4f}"
)

col2.metric(
    "P-Value",
    f"{p_value:.3e}"
)

st.markdown("**Kesimpulan:**")

if corr < -0.5:

    interpretation = "Hubungan negatif cukup kuat."

elif corr < 0:

    interpretation = "Hubungan negatif."

elif corr > 0.5:

    interpretation = "Hubungan positif cukup kuat."

else:

    interpretation = "Hubungan positif atau negatif relatif lemah."


st.write(
    f"""
    Nilai korelasi Pearson sebesar {corr:.4f}.
    Hal ini menunjukkan bahwa {interpretation}
    """
)

if p_value < 0.05:

    st.success(
        "Hubungan kedua variabel signifikan secara statistik."
    )

else:

    st.warning(
        "Belum terdapat bukti statistik yang cukup "
        "untuk menyatakan hubungan linear yang signifikan."
    )

st.info(
    "Rekomendasi: Hubungan suhu dan kelembapan dapat "
    "digunakan sebagai informasi pendukung untuk "
    "memahami kondisi atmosfer. Namun, korelasi tidak "
    "menunjukkan hubungan sebab-akibat."
)

st.divider()

st.header("🌧️ Analisis Curah Hujan Bulanan")

monthly_rain = (
    filtered_df
    .set_index("DATE")["PRECTOTCORR"]
    .resample("MS")
    .sum()
    .reset_index()
)

monthly_rain.columns = [
    "Bulan",
    "Total_Curah_Hujan"
]

fig3 = px.bar(
    monthly_rain,
    x="Bulan",
    y="Total_Curah_Hujan",
    text_auto=".2f",
    title="Total Curah Hujan Bulanan",
    labels={
        "Bulan": "Periode",
        "Total_Curah_Hujan": "Curah Hujan (mm)"
    }
)

fig3.update_layout(
    template="plotly_white"
)

st.plotly_chart(fig3, use_container_width=True)

if not monthly_rain.empty:

    wettest = monthly_rain.loc[
        monthly_rain["Total_Curah_Hujan"].idxmax()
    ]

    driest = monthly_rain.loc[
        monthly_rain["Total_Curah_Hujan"].idxmin()
    ]

    st.markdown("**Kesimpulan:**")

    st.write(
        f"""
        Total curah hujan tertinggi terjadi pada
        {wettest['Bulan'].strftime('%B %Y')}
        sebesar {wettest['Total_Curah_Hujan']:.2f} mm.

        Sementara itu, total curah hujan terendah terjadi pada
        {driest['Bulan'].strftime('%B %Y')}
        sebesar {driest['Total_Curah_Hujan']:.2f} mm.
        """
    )

    st.info(
        "Rekomendasi: Periode dengan curah hujan rendah "
        "dapat menjadi perhatian dalam pemantauan ketersediaan "
        "air dan kondisi lingkungan. Pemantauan lebih lanjut "
        "diperlukan sebelum mengambil keputusan terkait air."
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

st.divider()

st.header("🔥 Korelasi Antarvariabel Meteorologi")

corr_matrix = filtered_df[
    [
        "T2M",
        "RH2M",
        "PS",
        "WS2M",
        "PRECTOTCORR"
    ]
].corr(method="pearson")

fig5 = px.imshow(
    corr_matrix,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    title="Correlation Heatmap Variabel Meteorologi"
)

fig5.update_layout(
    template="plotly_white"
)

st.plotly_chart(fig5, use_container_width=True)

st.markdown("**Kesimpulan:**")

st.write(
    """
    Correlation heatmap memperlihatkan arah dan kekuatan
    hubungan linear antarvariabel meteorologi.

    Nilai mendekati 1 menunjukkan hubungan positif kuat,
    nilai mendekati -1 menunjukkan hubungan negatif kuat,
    sedangkan nilai mendekati 0 menunjukkan hubungan
    linear yang lemah.
    """
)

st.info(
    "Rekomendasi: Variabel dengan korelasi yang relatif "
    "kuat dapat diprioritaskan untuk analisis lanjutan. "
    "Namun, korelasi tidak membuktikan sebab-akibat dan "
    "tidak selalu menunjukkan hubungan non-linear."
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
