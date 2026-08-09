from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sqlalchemy import URL, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller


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

KODE_ITEMS = [
    "F000714",  # ciprofloxacin hcl 500
    "F000888",  # Grantusif
    "F000725",  # dexametason 0,5
    "F000671",  # amoxilin 500
    "F000675",  # asmef 500
    "F000900",  # paracetamol tab
    "F000866",  # simvastatin 20
    "F000083",  # cair tolak angin
    "F000668",  # amlo 10
    "F000841",  # piroxicam 20
]

ALPHA = 0.05
MAX_DIFFERENCING = 2
MAX_LAG = 20

GUNAKAN_FILTER_STATUS = True
STATUS_RESEP = "selesai"


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = Path("hasil_analisis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ACF_PACF_DIR = OUTPUT_DIR / "acf_pacf_per_obat"
ACF_PACF_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# KONEKSI DATABASE
# ============================================================

def create_database_engine():
    database_url = URL.create(
        drivername="mysql+pymysql",
        username=DB_USER,
        password=DB_PASSWORD,
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME,
        query={"charset": "utf8mb4"},
    )
    return create_engine(database_url, pool_pre_ping=True)


# ============================================================
# QUERY DATA
# ============================================================

def get_database_date_range(connection):
    kondisi_status = ""
    if GUNAKAN_FILTER_STATUS:
        kondisi_status = "WHERE status_resep = :status_resep"

    query = text(
        f"""
        SELECT
            MIN(tanggal) AS tanggal_awal,
            MAX(tanggal) AS tanggal_akhir
        FROM penjualan
        {kondisi_status}
        """
    )

    params = {}
    if GUNAKAN_FILTER_STATUS:
        params["status_resep"] = STATUS_RESEP

    df = pd.read_sql_query(query, connection, params=params)

    if df.empty:
        raise ValueError("Rentang tanggal penjualan tidak ditemukan.")

    tanggal_awal = pd.to_datetime(df.loc[0, "tanggal_awal"])
    tanggal_akhir = pd.to_datetime(df.loc[0, "tanggal_akhir"])

    if pd.isna(tanggal_awal) or pd.isna(tanggal_akhir):
        raise ValueError("Tanggal awal atau akhir tidak valid.")

    return tanggal_awal, tanggal_akhir


def get_daily_sales(connection, kode_item):
    kondisi_status = ""
    if GUNAKAN_FILTER_STATUS:
        kondisi_status = "AND p.status_resep = :status_resep"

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
        ORDER BY
            DATE(p.tanggal)
        """
    )

    params = {"kode_item": kode_item}
    if GUNAKAN_FILTER_STATUS:
        params["status_resep"] = STATUS_RESEP

    return pd.read_sql_query(query, connection, params=params)


# ============================================================
# PEMBENTUKAN DERET WAKTU
# ============================================================

def build_complete_time_series(daily_sales, tanggal_awal, tanggal_akhir):
    data = daily_sales.copy()
    data["tanggal"] = pd.to_datetime(data["tanggal"])
    data["jumlah_penjualan"] = pd.to_numeric(
        data["jumlah_penjualan"], errors="coerce"
    ).fillna(0)

    data = (
        data.groupby("tanggal", as_index=False)["jumlah_penjualan"]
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

    time_series["jumlah_penjualan"] = time_series["jumlah_penjualan"].astype(float)
    return time_series


# ============================================================
# UJI ADF DAN DIFFERENCING
# ============================================================

def run_adf_test(series):
    data = pd.to_numeric(series, errors="coerce").dropna()

    if len(data) < 10:
        raise ValueError("Jumlah observasi terlalu sedikit untuk uji ADF.")

    if data.nunique() <= 1:
        raise ValueError("Data konstan, uji ADF tidak dapat dilakukan.")

    result = adfuller(data, regression="c", autolag="AIC")

    return {
        "statistik_adf": float(result[0]),
        "p_value": float(result[1]),
        "lag_digunakan": int(result[2]),
        "jumlah_observasi": int(result[3]),
        "nilai_kritis_5": float(result[4]["5%"]),
    }


def find_stationary_series(series):
    current_series = pd.to_numeric(series, errors="coerce").dropna()
    hasil_per_tingkat = []

    for tingkat_d in range(MAX_DIFFERENCING + 1):
        hasil_adf = run_adf_test(current_series)
        stasioner = hasil_adf["p_value"] < ALPHA

        hasil_tingkat = {
            "tingkat_d": tingkat_d,
            "series": current_series.copy(),
            "hasil_adf": hasil_adf,
            "stasioner": stasioner,
        }

        hasil_per_tingkat.append(hasil_tingkat)

        if stasioner:
            return hasil_tingkat, hasil_per_tingkat

        if tingkat_d < MAX_DIFFERENCING:
            current_series = current_series.diff().dropna()

    return hasil_per_tingkat[-1], hasil_per_tingkat


# ============================================================
# SIMPAN DATA STASIONER
# ============================================================

def save_stationary_series_csv(time_series, hasil_akhir, nama_item):
    tingkat_d = hasil_akhir["tingkat_d"]
    series_hasil = hasil_akhir["series"]

    tanggal_hasil = time_series.loc[series_hasil.index, "tanggal"].reset_index(drop=True)

    result = pd.DataFrame({
        "tanggal": tanggal_hasil,
        f"data_stasioner_d{tingkat_d}": series_hasil.reset_index(drop=True),
    })

    nama_file_aman = "".join(
        karakter if karakter.isalnum() or karakter in ("-", "_") else "_"
        for karakter in nama_item
    )

    output_path = OUTPUT_DIR / f"04_data_stasioner_{nama_file_aman}_d{tingkat_d}.csv"
    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


# ============================================================
# ACF PACF PER OBAT
# ============================================================

def create_acf_pacf_image_per_obat(series, nama_item, tingkat_d):
    nama_file_aman = "".join(
        karakter if karakter.isalnum() or karakter in ("-", "_") else "_"
        for karakter in nama_item
    )

    output_path = ACF_PACF_DIR / f"acf_pacf_{nama_file_aman}_d{tingkat_d}.png"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    plot_acf(
        series,
        ax=axes[0],
        lags=min(MAX_LAG, len(series) // 2 - 1),
        zero=False,
    )
    axes[0].set_title(f"ACF {nama_item}\nData Stasioner d = {tingkat_d}")
    axes[0].set_xlabel("Lag")
    axes[0].set_ylabel("Autokorelasi")

    plot_pacf(
        series,
        ax=axes[1],
        lags=min(MAX_LAG, len(series) // 2 - 1),
        zero=False,
        method="ywm",
    )
    axes[1].set_title(f"PACF {nama_item}\nData Stasioner d = {tingkat_d}")
    axes[1].set_xlabel("Lag")
    axes[1].set_ylabel("Autokorelasi Parsial")

    fig.suptitle(
        f"Grafik ACF dan PACF {nama_item}",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    return output_path


# ============================================================
# RINGKASAN LAG SIGNIFIKAN
# ============================================================

def get_significant_lags(series):
    max_lag = min(MAX_LAG, len(series) // 2 - 1)

    acf_values = pd.Series(series).autocorr(lag=1)  # hanya placeholder sederhana
    # Untuk ringkasan lebih detail, kita simpan lag maksimal saja
    return {
        "jumlah_data": len(series),
        "lag_maksimal_diuji": max_lag,
        "catatan": "Pemeriksaan detail lihat grafik ACF dan PACF.",
    }


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main():
    hasil_ringkasan = []

    try:
        engine = create_database_engine()

        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

            print("Koneksi database berhasil.")
            print(f"Database: {DB_NAME}")

            tanggal_awal, tanggal_akhir = get_database_date_range(connection)

            print(
                f"Periode data: {tanggal_awal:%d-%m-%Y} sampai {tanggal_akhir:%d-%m-%Y}"
            )

            for nomor, kode_item in enumerate(KODE_ITEMS, start=1):
                print("\n" + "=" * 80)
                print(f"Memproses obat ke-{nomor}: {kode_item}")
                print("=" * 80)

                daily_sales = get_daily_sales(connection, kode_item)

                if daily_sales.empty:
                    print(f"Data untuk kode item {kode_item} tidak ditemukan.")
                    continue

                nama_item = str(daily_sales.iloc[0]["nama_item"])

                time_series = build_complete_time_series(
                    daily_sales=daily_sales,
                    tanggal_awal=tanggal_awal,
                    tanggal_akhir=tanggal_akhir,
                )

                hasil_akhir, seluruh_hasil = find_stationary_series(
                    time_series["jumlah_penjualan"]
                )

                tingkat_d = hasil_akhir["tingkat_d"]
                series_stasioner = hasil_akhir["series"]
                p_value_awal = seluruh_hasil[0]["hasil_adf"]["p_value"]
                p_value_akhir = hasil_akhir["hasil_adf"]["p_value"]

                csv_path = save_stationary_series_csv(
                    time_series=time_series,
                    hasil_akhir=hasil_akhir,
                    nama_item=nama_item,
                )

                image_path = create_acf_pacf_image_per_obat(
                    series=series_stasioner,
                    nama_item=nama_item,
                    tingkat_d=tingkat_d,
                )

                info_lag = get_significant_lags(series_stasioner)

                hasil_ringkasan.append({
                    "No.": nomor,
                    "Nama Obat": nama_item,
                    "P-value Awal": round(p_value_awal, 6),
                    "P-value Akhir": round(p_value_akhir, 6),
                    "Nilai d": tingkat_d,
                    "File CSV": str(csv_path),
                    "File Gambar": str(image_path),
                    "Jumlah Data": info_lag["jumlah_data"],
                    "Lag Maksimal": info_lag["lag_maksimal_diuji"],
                })

                print(f"Nama obat       : {nama_item}")
                print(f"P-value awal    : {p_value_awal:.6f}")
                print(f"P-value akhir   : {p_value_akhir:.6f}")
                print(f"Nilai d         : {tingkat_d}")
                print(f"CSV tersimpan   : {csv_path.resolve()}")
                print(f"Gambar tersimpan: {image_path.resolve()}")

        if not hasil_ringkasan:
            raise ValueError("Tidak ada data obat yang berhasil diproses.")

        df_ringkasan = pd.DataFrame(hasil_ringkasan)
        ringkasan_path = OUTPUT_DIR / "04_ringkasan_file_acf_pacf_10_obat.csv"
        df_ringkasan.to_csv(ringkasan_path, index=False, encoding="utf-8-sig")

        print("\n" + "=" * 100)
        print("SELESAI MEMBUAT 10 FILE GAMBAR ACF DAN PACF")
        print("=" * 100)
        print(df_ringkasan[["No.", "Nama Obat", "Nilai d", "File Gambar"]].to_string(index=False))
        print("=" * 100)
        print(f"Ringkasan file disimpan di: {ringkasan_path.resolve()}")

    except SQLAlchemyError as error:
        print("\nKoneksi atau kueri database gagal.")
        print(f"Detail kesalahan: {error}")

    except ValueError as error:
        print(f"\nData tidak dapat diproses: {error}")

    except Exception as error:
        print("\nTerjadi kesalahan yang tidak diperkirakan.")
        print(f"Detail kesalahan: {error}")


if __name__ == "__main__":
    main()