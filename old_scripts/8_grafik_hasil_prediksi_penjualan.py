from pathlib import Path
import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import URL, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from statsmodels.tsa.arima.model import ARIMA


# ============================================================
# KONFIGURASI DATABASE
# ============================================================

DB_HOST = "127.0.0.1"
DB_PORT = 3306
DB_USER = "root"
DB_PASSWORD = ""
DB_NAME = "db_warehouse"


# ============================================================
# KONFIGURASI OBAT
# ============================================================

KODE_ITEM = "F000083"
NAMA_OBAT_DEFAULT = "Cair Tolak Angin"

GUNAKAN_FILTER_STATUS = True
STATUS_RESEP = "selesai"


# ============================================================
# KONFIGURASI PREDIKSI
# ============================================================

# Model terbaik berdasarkan evaluasi sebelumnya.
MODEL_ORDER = (0, 0, 1)

# Jumlah hari yang akan diprediksi.
FORECAST_DAYS = 7

# Interval kepercayaan 95%.
ALPHA = 0.05

# Nilai prediksi negatif akan disesuaikan menjadi nol.
SESUAIKAN_NILAI_NEGATIF = True


# ============================================================
# DIREKTORI HASIL
# ============================================================

OUTPUT_DIR = Path("hasil_analisis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_database_engine():
    """Membuat koneksi ke MySQL atau MariaDB."""

    database_url = URL.create(
        drivername="mysql+pymysql",
        username=DB_USER,
        password=DB_PASSWORD,
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME,
        query={"charset": "utf8mb4"},
    )

    return create_engine(
        database_url,
        pool_pre_ping=True,
    )


def get_database_date_range(connection):
    """Mengambil tanggal awal dan akhir seluruh data penjualan."""

    kondisi_status = ""

    if GUNAKAN_FILTER_STATUS:
        kondisi_status = """
        WHERE status_resep = :status_resep
        """

    query = text(
        f"""
        SELECT
            MIN(DATE(tanggal)) AS tanggal_awal,
            MAX(DATE(tanggal)) AS tanggal_akhir
        FROM penjualan
        {kondisi_status}
        """
    )

    params = {}

    if GUNAKAN_FILTER_STATUS:
        params["status_resep"] = STATUS_RESEP

    result = pd.read_sql_query(
        query,
        connection,
        params=params,
    )

    if result.empty:
        raise ValueError(
            "Rentang tanggal penjualan tidak ditemukan."
        )

    tanggal_awal = pd.to_datetime(
        result.loc[0, "tanggal_awal"]
    )

    tanggal_akhir = pd.to_datetime(
        result.loc[0, "tanggal_akhir"]
    )

    if pd.isna(tanggal_awal) or pd.isna(tanggal_akhir):
        raise ValueError(
            "Tanggal awal atau tanggal akhir tidak valid."
        )

    return tanggal_awal, tanggal_akhir


def get_daily_sales(connection, kode_item):
    """Mengambil total penjualan harian obat terpilih."""

    kondisi_status = ""

    if GUNAKAN_FILTER_STATUS:
        kondisi_status = """
            AND p.status_resep = :status_resep
        """

    query = text(
        f"""
        SELECT
            DATE(p.tanggal) AS tanggal,
            pd.kode_item,
            MAX(pd.nama_item) AS nama_item,
            SUM(pd.jumlah) AS jumlah_penjualan
        FROM penjualan AS p
        INNER JOIN penjualan_detail AS pd
            ON pd.no_resep = p.no_resep
        WHERE
            pd.kode_item = :kode_item
            AND pd.jumlah IS NOT NULL
            AND pd.jumlah > 0
            {kondisi_status}
        GROUP BY
            DATE(p.tanggal),
            pd.kode_item
        ORDER BY DATE(p.tanggal)
        """
    )

    params = {
        "kode_item": kode_item,
    }

    if GUNAKAN_FILTER_STATUS:
        params["status_resep"] = STATUS_RESEP

    return pd.read_sql_query(
        query,
        connection,
        params=params,
    )


def build_complete_time_series(
    daily_sales,
    tanggal_awal,
    tanggal_akhir,
):
    """
    Membentuk deret waktu harian lengkap.

    Tanggal tanpa transaksi diisi dengan nilai nol.
    """

    data = daily_sales.copy()

    data["tanggal"] = pd.to_datetime(
        data["tanggal"]
    )

    data["jumlah_penjualan"] = pd.to_numeric(
        data["jumlah_penjualan"],
        errors="coerce",
    ).fillna(0)

    data = (
        data.groupby(
            "tanggal",
            as_index=False,
        )["jumlah_penjualan"]
        .sum()
        .sort_values("tanggal")
    )

    seluruh_tanggal = pd.date_range(
        start=tanggal_awal,
        end=tanggal_akhir,
        freq="D",
    )

    time_series = (
        data.set_index("tanggal")
        .reindex(seluruh_tanggal, fill_value=0)
        .rename_axis("tanggal")
        .reset_index()
    )

    time_series["jumlah_penjualan"] = (
        time_series["jumlah_penjualan"]
        .astype(float)
    )

    return time_series


def fit_and_forecast(time_series):
    """
    Membentuk ulang model ARIMA menggunakan seluruh data
    kemudian menghasilkan prediksi periode berikutnya.
    """

    series = (
        time_series["jumlah_penjualan"]
        .astype(float)
        .reset_index(drop=True)
    )

    if len(series) < 20:
        raise ValueError(
            "Jumlah data terlalu sedikit untuk pemodelan ARIMA."
        )

    # Konstanta digunakan karena nilai d = 0.
    trend = "c" if MODEL_ORDER[1] == 0 else "n"

    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter("always")

        model = ARIMA(
            series,
            order=MODEL_ORDER,
            trend=trend,
            enforce_stationarity=True,
            enforce_invertibility=True,
        )

        fitted_model = model.fit()

    convergence_info = getattr(
        fitted_model,
        "mle_retvals",
        {},
    )

    converged = bool(
        convergence_info.get(
            "converged",
            True,
        )
    )

    forecast_result = fitted_model.get_forecast(
        steps=FORECAST_DAYS
    )

    prediksi_asli = np.asarray(
        forecast_result.predicted_mean,
        dtype=float,
    )

    confidence_interval = forecast_result.conf_int(
        alpha=ALPHA
    )

    batas_bawah = np.asarray(
        confidence_interval.iloc[:, 0],
        dtype=float,
    )

    batas_atas = np.asarray(
        confidence_interval.iloc[:, 1],
        dtype=float,
    )

    tanggal_terakhir = time_series["tanggal"].max()

    tanggal_prediksi = pd.date_range(
        start=tanggal_terakhir + pd.Timedelta(days=1),
        periods=FORECAST_DAYS,
        freq="D",
    )

    if SESUAIKAN_NILAI_NEGATIF:
        prediksi_disesuaikan = np.maximum(
            prediksi_asli,
            0,
        )

        batas_bawah_disesuaikan = np.maximum(
            batas_bawah,
            0,
        )
    else:
        prediksi_disesuaikan = prediksi_asli.copy()
        batas_bawah_disesuaikan = batas_bawah.copy()

    # Pembulatan hanya disediakan sebagai informasi operasional.
    prediksi_bulat = np.rint(
        prediksi_disesuaikan
    ).astype(int)

    forecast_df = pd.DataFrame(
        {
            "tanggal": tanggal_prediksi,
            "prediksi_asli": prediksi_asli,
            "prediksi_disesuaikan": prediksi_disesuaikan,
            "prediksi_bulat": prediksi_bulat,
            "batas_bawah_95": batas_bawah_disesuaikan,
            "batas_atas_95": batas_atas,
        }
    )

    return (
        fitted_model,
        forecast_df,
        converged,
        captured_warnings,
    )


def create_prediction_chart(
    time_series,
    forecast_df,
    nama_obat,
):
    """Membuat grafik data aktual dan hasil prediksi."""

    p_value, d_value, q_value = MODEL_ORDER

    output_path = (
        OUTPUT_DIR
        / f"08_grafik_hasil_prediksi_{KODE_ITEM}.png"
    )

    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    # Data historis.
    ax.plot(
        time_series["tanggal"],
        time_series["jumlah_penjualan"],
        marker="o",
        markersize=3,
        linewidth=1.4,
        label="Penjualan aktual",
    )

    # Garis hasil prediksi.
    forecast_line, = ax.plot(
        forecast_df["tanggal"],
        forecast_df["prediksi_disesuaikan"],
        marker="o",
        markersize=5,
        linewidth=2,
        linestyle="--",
        label="Hasil prediksi",
    )

    # Interval kepercayaan.
    ax.fill_between(
        forecast_df["tanggal"],
        forecast_df["batas_bawah_95"],
        forecast_df["batas_atas_95"],
        alpha=0.18,
        color=forecast_line.get_color(),
        label="Interval kepercayaan 95%",
    )

    # Garis pemisah data aktual dan prediksi.
    tanggal_terakhir = time_series["tanggal"].max()

    ax.axvline(
        tanggal_terakhir,
        linestyle=":",
        linewidth=1.5,
        label="Awal periode prediksi",
    )

    ax.set_title(
        f"Grafik Hasil Prediksi Penjualan {nama_obat}\n"
        f"Model ARIMA ({p_value},{d_value},{q_value})"
    )

    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah Penjualan")
    ax.grid(True, alpha=0.3)
    ax.legend()

    date_locator = mdates.AutoDateLocator(
        minticks=7,
        maxticks=14,
    )

    ax.xaxis.set_major_locator(
        date_locator
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%d-%m-%Y")
    )

    # Jumlah penjualan tidak dapat kurang dari nol.
    ax.set_ylim(bottom=0)

    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

    return output_path


def save_model_summary(
    fitted_model,
):
    """Menyimpan ringkasan model ARIMA ke file teks."""

    output_path = (
        OUTPUT_DIR
        / f"08_ringkasan_model_{KODE_ITEM}.txt"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            str(fitted_model.summary())
        )

    return output_path


def create_prediction_summary(
    forecast_df,
    nama_obat,
):
    """Membuat ringkasan hasil prediksi."""

    total_prediksi = float(
        forecast_df["prediksi_disesuaikan"].sum()
    )

    rata_rata_prediksi = float(
        forecast_df["prediksi_disesuaikan"].mean()
    )

    prediksi_maksimum = float(
        forecast_df["prediksi_disesuaikan"].max()
    )

    tanggal_maksimum = forecast_df.loc[
        forecast_df["prediksi_disesuaikan"].idxmax(),
        "tanggal",
    ]

    total_bulat = int(
        forecast_df["prediksi_bulat"].sum()
    )

    summary_df = pd.DataFrame(
        [
            {
                "kode_obat": KODE_ITEM,
                "nama_obat": nama_obat,
                "model_arima": (
                    f"ARIMA {MODEL_ORDER}"
                ),
                "tanggal_awal_prediksi": (
                    forecast_df["tanggal"].min()
                ),
                "tanggal_akhir_prediksi": (
                    forecast_df["tanggal"].max()
                ),
                "jumlah_hari_prediksi": (
                    len(forecast_df)
                ),
                "total_prediksi_desimal": (
                    total_prediksi
                ),
                "total_prediksi_bulat": (
                    total_bulat
                ),
                "rata_rata_prediksi_harian": (
                    rata_rata_prediksi
                ),
                "prediksi_harian_maksimum": (
                    prediksi_maksimum
                ),
                "tanggal_prediksi_maksimum": (
                    tanggal_maksimum
                ),
            }
        ]
    )

    return summary_df


def print_result(
    time_series,
    forecast_df,
    nama_obat,
    converged,
    captured_warnings,
):
    """Menampilkan hasil prediksi pada terminal."""

    p_value, d_value, q_value = MODEL_ORDER

    print("\n" + "=" * 95)
    print("HASIL PREDIKSI PENJUALAN OBAT")
    print("=" * 95)
    print(f"Kode obat          : {KODE_ITEM}")
    print(f"Nama obat          : {nama_obat}")
    print(
        f"Model ARIMA        : "
        f"ARIMA ({p_value},{d_value},{q_value})"
    )
    print(
        "Periode historis   : "
        f"{time_series['tanggal'].min():%d-%m-%Y} "
        "sampai "
        f"{time_series['tanggal'].max():%d-%m-%Y}"
    )
    print(
        "Periode prediksi   : "
        f"{forecast_df['tanggal'].min():%d-%m-%Y} "
        "sampai "
        f"{forecast_df['tanggal'].max():%d-%m-%Y}"
    )
    print(
        "Status estimasi    : "
        + (
            "Berhasil dan konvergen"
            if converged
            else "Berhasil tetapi tidak konvergen"
        )
    )
    print(
        f"Jumlah peringatan  : "
        f"{len(captured_warnings)}"
    )

    print("\nHASIL PREDIKSI HARIAN")

    tampilan = forecast_df[
        [
            "tanggal",
            "prediksi_asli",
            "prediksi_disesuaikan",
            "prediksi_bulat",
            "batas_bawah_95",
            "batas_atas_95",
        ]
    ].copy()

    tampilan["tanggal"] = (
        tampilan["tanggal"].dt.strftime(
            "%d-%m-%Y"
        )
    )

    for column in [
        "prediksi_asli",
        "prediksi_disesuaikan",
        "batas_bawah_95",
        "batas_atas_95",
    ]:
        tampilan[column] = (
            tampilan[column].round(4)
        )

    print(
        tampilan.to_string(
            index=False
        )
    )

    print("\nRINGKASAN")
    print(
        "Total prediksi     : "
        f"{forecast_df['prediksi_disesuaikan'].sum():.4f}"
    )
    print(
        "Total setelah bulat: "
        f"{forecast_df['prediksi_bulat'].sum()} unit"
    )
    print(
        "Rata-rata harian   : "
        f"{forecast_df['prediksi_disesuaikan'].mean():.4f}"
    )
    print("=" * 95)


def main():
    try:
        engine = create_database_engine()

        with engine.connect() as connection:
            connection.execute(
                text("SELECT 1")
            )

            print("Koneksi database berhasil.")
            print(f"Database: {DB_NAME}")

            tanggal_awal, tanggal_akhir = (
                get_database_date_range(
                    connection
                )
            )

            daily_sales = get_daily_sales(
                connection,
                KODE_ITEM,
            )

            if daily_sales.empty:
                raise ValueError(
                    f"Data penjualan kode "
                    f"{KODE_ITEM} tidak ditemukan."
                )

            nama_obat = str(
                daily_sales.iloc[0]["nama_item"]
            ).strip()

            if not nama_obat:
                nama_obat = NAMA_OBAT_DEFAULT

            nama_obat = nama_obat.title()

        time_series = build_complete_time_series(
            daily_sales=daily_sales,
            tanggal_awal=tanggal_awal,
            tanggal_akhir=tanggal_akhir,
        )

        (
            fitted_model,
            forecast_df,
            converged,
            captured_warnings,
        ) = fit_and_forecast(
            time_series
        )

        # Menyimpan hasil prediksi harian.
        prediction_csv_path = (
            OUTPUT_DIR
            / f"08_hasil_prediksi_{KODE_ITEM}.csv"
        )

        forecast_df.to_csv(
            prediction_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        # Menyimpan ringkasan prediksi.
        summary_df = create_prediction_summary(
            forecast_df=forecast_df,
            nama_obat=nama_obat,
        )

        summary_csv_path = (
            OUTPUT_DIR
            / f"08_ringkasan_prediksi_{KODE_ITEM}.csv"
        )

        summary_df.to_csv(
            summary_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        # Menyimpan grafik.
        chart_path = create_prediction_chart(
            time_series=time_series,
            forecast_df=forecast_df,
            nama_obat=nama_obat,
        )

        # Menyimpan ringkasan model.
        model_summary_path = save_model_summary(
            fitted_model
        )

        print_result(
            time_series=time_series,
            forecast_df=forecast_df,
            nama_obat=nama_obat,
            converged=converged,
            captured_warnings=captured_warnings,
        )

        print("\nFILE BERHASIL DIBUAT")
        print(
            f"Hasil prediksi : "
            f"{prediction_csv_path.resolve()}"
        )
        print(
            f"Ringkasan      : "
            f"{summary_csv_path.resolve()}"
        )
        print(
            f"Grafik         : "
            f"{chart_path.resolve()}"
        )
        print(
            f"Ringkasan model: "
            f"{model_summary_path.resolve()}"
        )

    except SQLAlchemyError as error:
        print("\nKoneksi atau kueri database gagal.")
        print(
            "Periksa konfigurasi database, nama tabel, "
            "dan nama kolom."
        )
        print(f"Detail kesalahan: {error}")

    except ValueError as error:
        print(f"\nData tidak dapat diproses: {error}")

    except Exception as error:
        print("\nTerjadi kesalahan.")
        print(f"Detail kesalahan: {error}")


if __name__ == "__main__":
    main()