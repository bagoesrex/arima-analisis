from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sqlalchemy import URL, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


# ============================================================
# KONFIGURASI DATABASE
# ============================================================

DB_HOST = "127.0.0.1"
DB_PORT = 3306
DB_USER = "root"
DB_PASSWORD = ""
DB_NAME = "db_warehouse"


# ============================================================
# KONFIGURASI OBAT DAN PENGUJIAN
# ============================================================

KODE_ITEM = "F000083"
NAMA_OBAT_DEFAULT = "Cair Tolak Angin"

ALPHA = 0.05
MAX_DIFFERENCING = 2
MAX_LAG = 20

GUNAKAN_FILTER_STATUS = True
STATUS_RESEP = "selesai"


# ============================================================
# DIREKTORI HASIL
# ============================================================

OUTPUT_DIR = Path("hasil_analisis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_database_engine():
    """Membuat koneksi ke MySQL/MariaDB."""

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
    """Mengambil periode awal dan akhir seluruh data penjualan."""

    kondisi_status = ""

    if GUNAKAN_FILTER_STATUS:
        kondisi_status = "WHERE status_resep = :status_resep"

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
        raise ValueError("Rentang tanggal penjualan tidak ditemukan.")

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
    """Mengambil jumlah penjualan harian obat terpilih."""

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

    data["tanggal"] = pd.to_datetime(data["tanggal"])
    data["jumlah_penjualan"] = pd.to_numeric(
        data["jumlah_penjualan"],
        errors="coerce",
    ).fillna(0)

    data = (
        data.groupby("tanggal", as_index=False)[
            "jumlah_penjualan"
        ]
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
        time_series["jumlah_penjualan"].astype(float)
    )

    return time_series


def run_adf_test(series):
    """Melakukan uji Augmented Dickey-Fuller."""

    data = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if len(data) < 10:
        raise ValueError(
            "Jumlah data terlalu sedikit untuk uji ADF."
        )

    if data.nunique() <= 1:
        raise ValueError(
            "Nilai data konstan sehingga uji ADF "
            "tidak dapat dilakukan."
        )

    result = adfuller(
        data,
        regression="c",
        autolag="AIC",
    )

    return {
        "statistik_adf": float(result[0]),
        "p_value": float(result[1]),
        "lag": int(result[2]),
        "jumlah_observasi": int(result[3]),
        "nilai_kritis_5": float(result[4]["5%"]),
    }


def make_stationary(time_series):
    """
    Melakukan differencing sampai data stasioner.

    Fungsi mengembalikan data stasioner, nilai d,
    hasil ADF, serta riwayat pengujian.
    """

    current_data = time_series[
        ["tanggal", "jumlah_penjualan"]
    ].copy()

    current_data = current_data.rename(
        columns={"jumlah_penjualan": "nilai"}
    )

    history = []

    for d_value in range(MAX_DIFFERENCING + 1):
        adf_result = run_adf_test(current_data["nilai"])

        is_stationary = (
            adf_result["p_value"] < ALPHA
        )

        history.append(
            {
                "d": d_value,
                "statistik_adf": adf_result[
                    "statistik_adf"
                ],
                "p_value": adf_result["p_value"],
                "nilai_kritis_5": adf_result[
                    "nilai_kritis_5"
                ],
                "stasioner": is_stationary,
            }
        )

        if is_stationary:
            return (
                current_data,
                d_value,
                adf_result,
                history,
            )

        if d_value < MAX_DIFFERENCING:
            current_data["nilai"] = (
                current_data["nilai"].diff()
            )

            current_data = (
                current_data.dropna()
                .reset_index(drop=True)
            )

    return (
        current_data,
        MAX_DIFFERENCING,
        adf_result,
        history,
    )


def determine_safe_lags(series):
    """
    Menentukan jumlah lag yang aman untuk ACF dan PACF.

    PACF mensyaratkan jumlah lag kurang dari
    setengah jumlah observasi.
    """

    jumlah_observasi = len(series)

    if jumlah_observasi < 6:
        raise ValueError(
            "Jumlah observasi tidak cukup untuk "
            "membentuk grafik ACF dan PACF."
        )

    batas_setengah_data = (
        jumlah_observasi // 2
    ) - 1

    safe_lags = min(
        MAX_LAG,
        batas_setengah_data,
    )

    if safe_lags < 1:
        raise ValueError(
            "Jumlah lag yang dapat digunakan kurang dari satu."
        )

    return safe_lags


def create_acf_chart(
    series,
    nama_obat,
    d_value,
    lags,
):
    """Membuat grafik ACF sebagai gambar terpisah."""

    output_path = (
        OUTPUT_DIR
        / f"04_acf_{KODE_ITEM}_d{d_value}.png"
    )

    fig, ax = plt.subplots(figsize=(12, 5.5))

    plot_acf(
        series,
        lags=lags,
        alpha=ALPHA,
        zero=False,
        ax=ax,
    )

    ax.set_title(
        f"Grafik ACF Penjualan {nama_obat}\n"
        f"Data Stasioner dengan d = {d_value}"
    )
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autokorelasi")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def create_pacf_chart(
    series,
    nama_obat,
    d_value,
    lags,
):
    """Membuat grafik PACF sebagai gambar terpisah."""

    output_path = (
        OUTPUT_DIR
        / f"04_pacf_{KODE_ITEM}_d{d_value}.png"
    )

    fig, ax = plt.subplots(figsize=(12, 5.5))

    plot_pacf(
        series,
        lags=lags,
        alpha=ALPHA,
        zero=False,
        method="ywm",
        ax=ax,
    )

    ax.set_title(
        f"Grafik PACF Penjualan {nama_obat}\n"
        f"Data Stasioner dengan d = {d_value}"
    )
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autokorelasi Parsial")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def combine_images(
    acf_path,
    pacf_path,
    nama_obat,
    d_value,
):
    """
    Menggabungkan gambar ACF dan PACF menjadi satu file.

    ACF ditempatkan di bagian atas dan PACF di bagian bawah.
    """

    output_path = (
        OUTPUT_DIR
        / f"04_grafik_acf_pacf_{KODE_ITEM}_d{d_value}.png"
    )

    with Image.open(acf_path) as acf_image:
        with Image.open(pacf_path) as pacf_image:
            acf_image = acf_image.convert("RGB")
            pacf_image = pacf_image.convert("RGB")

            width = max(
                acf_image.width,
                pacf_image.width,
            )

            padding = 40
            height = (
                acf_image.height
                + pacf_image.height
                + padding
            )

            combined = Image.new(
                "RGB",
                (width, height),
                "white",
            )

            acf_x = (
                width - acf_image.width
            ) // 2

            pacf_x = (
                width - pacf_image.width
            ) // 2

            combined.paste(
                acf_image,
                (acf_x, 0),
            )

            combined.paste(
                pacf_image,
                (
                    pacf_x,
                    acf_image.height + padding,
                ),
            )

            combined.save(
                output_path,
                dpi=(300, 300),
            )

    return output_path


def create_lag_summary(series, lags):
    """
    Membuat ringkasan nilai ACF dan PACF per lag.

    Batas signifikansi pendekatan:
    ±1,96 / akar jumlah observasi.
    """

    jumlah_observasi = len(series)

    batas_signifikansi = (
        1.96 / np.sqrt(jumlah_observasi)
    )

    acf_values = acf(
        series,
        nlags=lags,
        fft=False,
    )

    pacf_values = pacf(
        series,
        nlags=lags,
        method="ywm",
    )

    rows = []

    for lag in range(1, lags + 1):
        nilai_acf = float(acf_values[lag])
        nilai_pacf = float(pacf_values[lag])

        rows.append(
            {
                "lag": lag,
                "nilai_acf": round(
                    nilai_acf,
                    6,
                ),
                "acf_signifikan": (
                    abs(nilai_acf)
                    > batas_signifikansi
                ),
                "nilai_pacf": round(
                    nilai_pacf,
                    6,
                ),
                "pacf_signifikan": (
                    abs(nilai_pacf)
                    > batas_signifikansi
                ),
                "batas_signifikansi": round(
                    batas_signifikansi,
                    6,
                ),
            }
        )

    return pd.DataFrame(rows)


def print_summary(
    nama_obat,
    d_value,
    adf_result,
    history,
    lag_summary,
):
    """Menampilkan ringkasan hasil pada terminal."""

    print("\n" + "=" * 75)
    print("HASIL PEMBENTUKAN GRAFIK ACF DAN PACF")
    print("=" * 75)
    print(f"Kode obat          : {KODE_ITEM}")
    print(f"Nama obat          : {nama_obat}")
    print(f"Nilai differencing : d = {d_value}")
    print(
        f"Statistik ADF      : "
        f"{adf_result['statistik_adf']:.6f}"
    )
    print(
        f"P-value ADF        : "
        f"{adf_result['p_value']:.6f}"
    )
    print(
        f"Nilai kritis 5%    : "
        f"{adf_result['nilai_kritis_5']:.6f}"
    )

    if adf_result["p_value"] < ALPHA:
        print("Status data        : Stasioner")
    else:
        print(
            "Status data        : Belum stasioner "
            "pada batas differencing"
        )

    print("\nRIWAYAT UJI ADF")

    history_df = pd.DataFrame(history)

    print(
        history_df[
            [
                "d",
                "statistik_adf",
                "p_value",
                "nilai_kritis_5",
                "stasioner",
            ]
        ].to_string(index=False)
    )

    significant_acf = lag_summary.loc[
        lag_summary["acf_signifikan"],
        "lag",
    ].tolist()

    significant_pacf = lag_summary.loc[
        lag_summary["pacf_signifikan"],
        "lag",
    ].tolist()

    print("\nLAG YANG MELEWATI BATAS SIGNIFIKANSI")
    print(
        "Lag ACF signifikan  : "
        f"{significant_acf if significant_acf else '-'}"
    )
    print(
        "Lag PACF signifikan : "
        f"{significant_pacf if significant_pacf else '-'}"
    )
    print("=" * 75)


def main():
    try:
        engine = create_database_engine()

        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

            print("Koneksi database berhasil.")
            print(f"Database: {DB_NAME}")

            tanggal_awal, tanggal_akhir = (
                get_database_date_range(connection)
            )

            daily_sales = get_daily_sales(
                connection,
                KODE_ITEM,
            )

            if daily_sales.empty:
                raise ValueError(
                    f"Data penjualan untuk kode "
                    f"{KODE_ITEM} tidak ditemukan."
                )

            nama_obat = str(
                daily_sales.iloc[0]["nama_item"]
            )

            if not nama_obat.strip():
                nama_obat = NAMA_OBAT_DEFAULT

        time_series = build_complete_time_series(
            daily_sales=daily_sales,
            tanggal_awal=tanggal_awal,
            tanggal_akhir=tanggal_akhir,
        )

        (
            stationary_data,
            d_value,
            adf_result,
            history,
        ) = make_stationary(time_series)

        stationary_series = (
            stationary_data["nilai"]
            .astype(float)
            .reset_index(drop=True)
        )

        lags = determine_safe_lags(
            stationary_series
        )

        data_stationary_path = (
            OUTPUT_DIR
            / f"04_data_stasioner_{KODE_ITEM}_d{d_value}.csv"
        )

        stationary_data.to_csv(
            data_stationary_path,
            index=False,
            encoding="utf-8-sig",
        )

        lag_summary = create_lag_summary(
            stationary_series,
            lags,
        )

        lag_summary_path = (
            OUTPUT_DIR
            / f"04_ringkasan_acf_pacf_{KODE_ITEM}_d{d_value}.csv"
        )

        lag_summary.to_csv(
            lag_summary_path,
            index=False,
            encoding="utf-8-sig",
        )

        acf_path = create_acf_chart(
            stationary_series,
            nama_obat,
            d_value,
            lags,
        )

        pacf_path = create_pacf_chart(
            stationary_series,
            nama_obat,
            d_value,
            lags,
        )

        combined_path = combine_images(
            acf_path,
            pacf_path,
            nama_obat,
            d_value,
        )

        print_summary(
            nama_obat=nama_obat,
            d_value=d_value,
            adf_result=adf_result,
            history=history,
            lag_summary=lag_summary,
        )

        print("\nFILE BERHASIL DIBUAT")
        print(
            f"Data stasioner : "
            f"{data_stationary_path.resolve()}"
        )
        print(
            f"Ringkasan lag  : "
            f"{lag_summary_path.resolve()}"
        )
        print(
            f"Grafik ACF     : "
            f"{acf_path.resolve()}"
        )
        print(
            f"Grafik PACF    : "
            f"{pacf_path.resolve()}"
        )
        print(
            f"Grafik gabungan: "
            f"{combined_path.resolve()}"
        )

        # Membuka grafik gabungan setelah selesai.
        Image.open(combined_path).show()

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