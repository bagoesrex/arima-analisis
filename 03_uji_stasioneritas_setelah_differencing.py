from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sqlalchemy import URL, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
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
# KONFIGURASI PENGUJIAN
# ============================================================

# Cair Tolak Angin.
# Tambahkan kode lain jika diperlukan.
KODE_ITEMS = ["F000083","F000146","F000481","F000531","F000705","F000668","F000888","F000866","F000287","F000675"
]

ALPHA = 0.05

# Batas maksimal differencing.
# Dalam praktik ARIMA, d biasanya 0, 1, atau 2.
MAX_DIFFERENCING = 2

GUNAKAN_FILTER_STATUS = True
STATUS_RESEP = "selesai"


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
    """Mengambil tanggal awal dan akhir data penjualan."""

    kondisi = ""

    if GUNAKAN_FILTER_STATUS:
        kondisi = "WHERE status_resep = :status_resep"

    query = text(
        f"""
        SELECT
            MIN(tanggal) AS tanggal_awal,
            MAX(tanggal) AS tanggal_akhir
        FROM penjualan
        {kondisi}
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

    tanggal_awal = pd.to_datetime(result.loc[0, "tanggal_awal"])
    tanggal_akhir = pd.to_datetime(result.loc[0, "tanggal_akhir"])

    if pd.isna(tanggal_awal) or pd.isna(tanggal_akhir):
        raise ValueError("Tanggal awal atau tanggal akhir tidak valid.")

    return tanggal_awal, tanggal_akhir


def get_daily_sales(connection, kode_item):
    """Mengambil jumlah penjualan harian satu obat."""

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

    params = {"kode_item": kode_item}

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
    """Membentuk deret waktu harian lengkap dengan nilai nol."""

    data = daily_sales.copy()

    data["tanggal"] = pd.to_datetime(data["tanggal"])
    data["jumlah_penjualan"] = pd.to_numeric(
        data["jumlah_penjualan"],
        errors="coerce",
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

    time_series["jumlah_penjualan"] = (
        time_series["jumlah_penjualan"].astype(float)
    )

    return time_series


def run_adf_test(series):
    """Menjalankan uji Augmented Dickey-Fuller."""

    data = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if len(data) < 10:
        raise ValueError(
            "Jumlah observasi terlalu sedikit untuk uji ADF."
        )

    if data.nunique() <= 1:
        raise ValueError(
            "Nilai data konstan sehingga uji ADF tidak dapat dilakukan."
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
        "nilai_kritis_1": float(result[4]["1%"]),
        "nilai_kritis_5": float(result[4]["5%"]),
        "nilai_kritis_10": float(result[4]["10%"]),
    }


def find_stationary_series(series):
    """
    Melakukan differencing hingga data stasioner
    atau mencapai batas maksimal.
    """

    current_series = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    hasil_per_tingkat = []

    for tingkat_d in range(MAX_DIFFERENCING + 1):
        adf_result = run_adf_test(current_series)

        stasioner = adf_result["p_value"] < ALPHA

        hasil_per_tingkat.append(
            {
                "tingkat_d": tingkat_d,
                "series": current_series.copy(),
                "hasil_adf": adf_result,
                "stasioner": stasioner,
            }
        )

        if stasioner:
            return hasil_per_tingkat[-1], hasil_per_tingkat

        if tingkat_d < MAX_DIFFERENCING:
            current_series = current_series.diff().dropna()

    return hasil_per_tingkat[-1], hasil_per_tingkat


def save_differenced_series(
    time_series,
    hasil_akhir,
    kode_item,
):
    """Menyimpan data hasil differencing ke CSV."""

    tingkat_d = hasil_akhir["tingkat_d"]
    series_hasil = hasil_akhir["series"]

    if tingkat_d == 0:
        tanggal_hasil = time_series.loc[
            series_hasil.index,
            "tanggal",
        ].reset_index(drop=True)
    else:
        # Index masih mengikuti posisi data awal setelah proses diff.
        tanggal_hasil = time_series.loc[
            series_hasil.index,
            "tanggal",
        ].reset_index(drop=True)

    result = pd.DataFrame(
        {
            "tanggal": tanggal_hasil,
            f"hasil_differencing_d{tingkat_d}": (
                series_hasil.reset_index(drop=True)
            ),
        }
    )

    output_path = (
        OUTPUT_DIR
        / f"03_data_setelah_differencing_{kode_item}_d{tingkat_d}.csv"
    )

    result.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    return output_path


def create_table_image(result_df):
    """Menyimpan Tabel 5.6 sebagai gambar PNG."""

    output_path = (
        OUTPUT_DIR
        / "03_tabel_5_6_uji_stasioneritas_setelah_differencing.png"
    )

    kolom_tampilan = [
        "No.",
        "Nama Obat",
        "Tingkat Differencing",
        "Statistik ADF",
        "P-value",
        "Nilai Kritis 5%",
        "Keterangan",
    ]

    tabel = result_df[kolom_tampilan].copy()

    kolom_desimal = [
        "Statistik ADF",
        "P-value",
        "Nilai Kritis 5%",
    ]

    for column in kolom_desimal:
        tabel[column] = tabel[column].apply(
            lambda value: (
                f"{value:.6f}"
                if pd.notna(value)
                else "-"
            )
        )

    tinggi = max(
        2.8,
        1.8 + len(tabel) * 0.6,
    )

    fig, ax = plt.subplots(
        figsize=(13, tinggi)
    )

    ax.axis("off")

    table_plot = ax.table(
        cellText=tabel.values,
        colLabels=tabel.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )

    table_plot.auto_set_font_size(False)
    table_plot.set_fontsize(9)
    table_plot.scale(1, 1.7)

    ax.set_title(
        "Tabel 5.6 Hasil Uji Stasioneritas Setelah Differencing",
        fontsize=13,
        pad=20,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def print_detailed_result(
    kode_item,
    nama_item,
    seluruh_hasil,
):
    """Menampilkan hasil ADF setiap tingkat differencing."""

    print("\n" + "=" * 75)
    print(f"HASIL UJI ADF: {nama_item} ({kode_item})")
    print("=" * 75)

    for hasil in seluruh_hasil:
        d = hasil["tingkat_d"]
        adf = hasil["hasil_adf"]

        print(f"\nTingkat differencing d = {d}")
        print(f"Statistik ADF     : {adf['statistik_adf']:.6f}")
        print(f"P-value           : {adf['p_value']:.6f}")
        print(f"Nilai kritis 5%   : {adf['nilai_kritis_5']:.6f}")
        print(f"Jumlah observasi  : {adf['jumlah_observasi']}")
        print(
            "Kesimpulan        : "
            + (
                "Stasioner"
                if hasil["stasioner"]
                else "Tidak stasioner"
            )
        )


def main():
    hasil_tabel = []

    try:
        engine = create_database_engine()

        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

            print("Koneksi database berhasil.")
            print(f"Database: {DB_NAME}")

            tanggal_awal, tanggal_akhir = (
                get_database_date_range(connection)
            )

            print(
                "Periode data: "
                f"{tanggal_awal:%d-%m-%Y} sampai "
                f"{tanggal_akhir:%d-%m-%Y}"
            )

            for nomor, kode_item in enumerate(
                KODE_ITEMS,
                start=1,
            ):
                daily_sales = get_daily_sales(
                    connection,
                    kode_item,
                )

                if daily_sales.empty:
                    print(
                        f"\nData {kode_item} tidak ditemukan."
                    )
                    continue

                nama_item = str(
                    daily_sales.iloc[0]["nama_item"]
                )

                time_series = build_complete_time_series(
                    daily_sales,
                    tanggal_awal,
                    tanggal_akhir,
                )

                hasil_akhir, seluruh_hasil = (
                    find_stationary_series(
                        time_series["jumlah_penjualan"]
                    )
                )

                print_detailed_result(
                    kode_item,
                    nama_item,
                    seluruh_hasil,
                )

                tingkat_d = hasil_akhir["tingkat_d"]
                adf = hasil_akhir["hasil_adf"]
                stasioner = hasil_akhir["stasioner"]

                if tingkat_d == 0:
                    proses = "Tidak dilakukan differencing"
                else:
                    proses = f"Differencing tingkat ke-{tingkat_d}"

                hasil_tabel.append(
                    {
                        "No.": nomor,
                        "Kode Obat": kode_item,
                        "Nama Obat": nama_item,
                        "Tingkat Differencing": tingkat_d,
                        "Proses": proses,
                        "Jumlah Observasi": (
                            adf["jumlah_observasi"]
                        ),
                        "Statistik ADF": round(
                            adf["statistik_adf"],
                            6,
                        ),
                        "P-value": round(
                            adf["p_value"],
                            6,
                        ),
                        "Nilai Kritis 1%": round(
                            adf["nilai_kritis_1"],
                            6,
                        ),
                        "Nilai Kritis 5%": round(
                            adf["nilai_kritis_5"],
                            6,
                        ),
                        "Nilai Kritis 10%": round(
                            adf["nilai_kritis_10"],
                            6,
                        ),
                        "Keterangan": (
                            "Stasioner"
                            if stasioner
                            else (
                                "Belum stasioner sampai "
                                f"d={MAX_DIFFERENCING}"
                            )
                        ),
                    }
                )

                csv_data_path = save_differenced_series(
                    time_series,
                    hasil_akhir,
                    kode_item,
                )

                print(
                    f"\nData hasil differencing: "
                    f"{csv_data_path.resolve()}"
                )

        if not hasil_tabel:
            raise ValueError(
                "Tidak ada data obat yang berhasil diproses."
            )

        result_df = pd.DataFrame(hasil_tabel)

        csv_result_path = (
            OUTPUT_DIR
            / "03_tabel_5_6_uji_stasioneritas_setelah_differencing.csv"
        )

        result_df.to_csv(
            csv_result_path,
            index=False,
            encoding="utf-8-sig",
        )

        image_path = create_table_image(result_df)

        print("\n" + "=" * 110)
        print(
            "TABEL 5.6 HASIL UJI STASIONERITAS "
            "SETELAH DIFFERENCING"
        )
        print("=" * 110)

        print(
            result_df[
                [
                    "No.",
                    "Kode Obat",
                    "Nama Obat",
                    "Tingkat Differencing",
                    "Statistik ADF",
                    "P-value",
                    "Nilai Kritis 5%",
                    "Keterangan",
                ]
            ].to_string(index=False)
        )

        print("\nFILE BERHASIL DIBUAT")
        print(f"Tabel CSV : {csv_result_path.resolve()}")
        print(f"Tabel PNG : {image_path.resolve()}")

    except SQLAlchemyError as error:
        print("\nKoneksi atau kueri database gagal.")
        print(f"Detail kesalahan: {error}")

    except ValueError as error:
        print(f"\nData tidak dapat diproses: {error}")

    except Exception as error:
        print("\nTerjadi kesalahan.")
        print(f"Detail kesalahan: {error}")


if __name__ == "__main__":
    main()