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

# Kode obat yang akan diuji.
# Saat ini menggunakan Cair Tolak Angin.
#
# Untuk menambahkan obat lain:
# KODE_ITEMS = ["F000083", "KODE_OBAT_2", "KODE_OBAT_3"]
KODE_ITEMS = [
    "F000714",  # Cair Tolak Angin
    "F000888",  # Demacolin tab
    "F000725",  # Sanmol-f tab
    "F000671",  # Neprolit
    "F000675",  # Neprolit
    "F000900",  # Neprolit
    "F000866",  # Neprolit
    "F000083",  # Neprolit
    "F000668",  # Neprolit
    "F000841",  # Neprolit
]

# Tingkat signifikansi pengujian ADF.
ALPHA = 0.05

# Filter transaksi selesai.
# Ubah menjadi False jika tabel penjualan tidak memiliki
# kolom status_resep atau nilai statusnya berbeda.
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


def get_database_date_range(
    connection,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Mengambil tanggal awal dan akhir seluruh data penjualan."""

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

    result = pd.read_sql_query(
        query,
        connection,
        params=params,
    )

    if result.empty:
        raise ValueError("Rentang tanggal tidak ditemukan.")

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


def get_daily_sales(
    connection,
    kode_item: str,
) -> pd.DataFrame:
    """Mengambil total penjualan harian satu obat."""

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
    daily_sales: pd.DataFrame,
    tanggal_awal: pd.Timestamp,
    tanggal_akhir: pd.Timestamp,
) -> pd.DataFrame:
    """
    Membentuk data deret waktu harian lengkap.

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


def run_adf_test(
    series: pd.Series,
) -> dict:
    """Melakukan uji Augmented Dickey-Fuller."""

    data = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if len(data) < 10:
        raise ValueError(
            "Jumlah observasi terlalu sedikit untuk pengujian."
        )

    if data.nunique() <= 1:
        raise ValueError(
            "Seluruh nilai data sama sehingga uji ADF "
            "tidak dapat dilakukan."
        )

    result = adfuller(
        data,
        regression="c",
        autolag="AIC",
    )

    statistik_adf = float(result[0])
    p_value = float(result[1])
    lag_digunakan = int(result[2])
    jumlah_observasi = int(result[3])
    nilai_kritis = result[4]
    nilai_aic = float(result[5])

    nilai_kritis_1 = float(nilai_kritis["1%"])
    nilai_kritis_5 = float(nilai_kritis["5%"])
    nilai_kritis_10 = float(nilai_kritis["10%"])

    if p_value < ALPHA:
        keterangan = "Stasioner"
        rekomendasi = "Tidak memerlukan differencing awal"
    else:
        keterangan = "Tidak stasioner"
        rekomendasi = "Lakukan differencing tingkat pertama"

    return {
        "statistik_adf": statistik_adf,
        "p_value": p_value,
        "lag_digunakan": lag_digunakan,
        "jumlah_observasi": jumlah_observasi,
        "nilai_kritis_1": nilai_kritis_1,
        "nilai_kritis_5": nilai_kritis_5,
        "nilai_kritis_10": nilai_kritis_10,
        "nilai_aic": nilai_aic,
        "keterangan": keterangan,
        "rekomendasi": rekomendasi,
    }

def create_table_image(
    result_df: pd.DataFrame,
) -> Path:
    """Menyimpan tabel hasil pengujian menjadi gambar PNG."""

    output_path = (
        OUTPUT_DIR
        / "02_tabel_5_5_uji_stasioneritas_data_awal.png"
    )

    kolom_tampilan = [
        "No.",
        "Nama Obat",
        "Statistik ADF",
        "P-value",
        "Nilai Kritis 5%",
        "Keterangan",
    ]

    tabel = result_df[kolom_tampilan].copy()

    for column in [
        "Statistik ADF",
        "P-value",
        "Nilai Kritis 5%",
    ]:
        tabel[column] = tabel[column].map(
            lambda value: (
                f"{value:.6f}"
                if isinstance(value, (int, float))
                else value
            )
        )

    tinggi_gambar = max(
        2.5,
        1.5 + (len(tabel) * 0.55),
    )

    fig, ax = plt.subplots(
        figsize=(14, tinggi_gambar)  # lebih lebar → teks tidak cramped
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
    table_plot.set_fontsize(13)   # naik dari 9 → lebih jelas
    table_plot.scale(1, 1.8)      # baris lebih tinggi → tidak sempit

    # --- Atur lebar kolom secara manual ---
    n_rows = len(tabel) + 1  # +1 untuk header
    col_widths = {
        0: 0.04,   # No.           → kecil
        1: 0.26,   # Nama Obat     → lebar
        2: 0.18,   # Statistik ADF → sedang
        3: 0.12,   # P-value       → sedang
        4: 0.14,   # Nilai Kritis  → sedang
        5: 0.16,   # Keterangan    → sedang-lebar
    }
    for col_idx, width in col_widths.items():
        for row_idx in range(n_rows):
            cell = table_plot[row_idx, col_idx]
            cell.set_width(width)

    # --- Style header ---
    for col_idx in range(len(kolom_tampilan)):
        header_cell = table_plot[0, col_idx]
        header_cell.set_facecolor("#2c3e50")
        header_cell.set_text_props(color="white", fontweight="bold")

    # --- Warna baris selang-seling ---
    for row_idx in range(1, n_rows):
        bg = "#f2f2f2" if row_idx % 2 == 0 else "white"
        for col_idx in range(len(kolom_tampilan)):
            table_plot[row_idx, col_idx].set_facecolor(bg)

    ax.set_title(
        "Tabel 5.5 Hasil Uji Stasioneritas Data Awal",
        pad=20,
        fontsize=13,
        fontweight="bold",
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",   # pastikan background putih bersih
    )

    plt.close(fig)

    return output_path

# def create_table_image(
#     result_df: pd.DataFrame,
# ) -> Path:
#     """Menyimpan tabel hasil pengujian menjadi gambar PNG."""

#     output_path = (
#         OUTPUT_DIR
#         / "02_tabel_5_5_uji_stasioneritas_data_awal.png"
#     )

#     kolom_tampilan = [
#         "No.",
#         "Nama Obat",
#         "Statistik ADF",
#         "P-value",
#         "Nilai Kritis 5%",
#         "Keterangan",
#     ]

#     tabel = result_df[kolom_tampilan].copy()

#     for column in [
#         "Statistik ADF",
#         "P-value",
#         "Nilai Kritis 5%",
#     ]:
#         tabel[column] = tabel[column].map(
#             lambda value: (
#                 f"{value:.6f}"
#                 if isinstance(value, (int, float))
#                 else value
#             )
#         )

#     tinggi_gambar = max(
#         2.5,
#         1.5 + (len(tabel) * 0.55),
#     )

#     fig, ax = plt.subplots(
#         figsize=(12, tinggi_gambar)
#     )

#     ax.axis("off")

#     table_plot = ax.table(
#         cellText=tabel.values,
#         colLabels=tabel.columns,
#         cellLoc="center",
#         colLoc="center",
#         loc="center",
#     )

#     table_plot.auto_set_font_size(False)
#     table_plot.set_fontsize(9)
#     table_plot.scale(1, 1.6)

#     ax.set_title(
#         "Tabel 5.5 Hasil Uji Stasioneritas Data Awal",
#         pad=20,
#         fontsize=13,
#     )

#     fig.tight_layout()

#     fig.savefig(
#         output_path,
#         dpi=300,
#         bbox_inches="tight",
#     )

#     plt.close(fig)

#     return output_path


def print_result(result_df: pd.DataFrame) -> None:
    """Menampilkan hasil pengujian pada terminal."""

    print("\n" + "=" * 100)
    print("TABEL 5.5 HASIL UJI STASIONERITAS DATA AWAL")
    print("=" * 100)

    kolom_terminal = [
        "No.",
        "Kode Obat",
        "Nama Obat",
        "Jumlah Observasi",
        "Statistik ADF",
        "P-value",
        "Nilai Kritis 5%",
        "Keterangan",
    ]

    print(
        result_df[kolom_terminal].to_string(
            index=False,
        )
    )

    print("=" * 100)


def main():
    hasil_pengujian = []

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
                print(
                    f"\nMemproses kode obat: {kode_item}"
                )

                daily_sales = get_daily_sales(
                    connection,
                    kode_item,
                )

                if daily_sales.empty:
                    print(
                        f"Data penjualan {kode_item} "
                        "tidak ditemukan. Obat dilewati."
                    )
                    continue

                nama_item = str(
                    daily_sales.iloc[0]["nama_item"]
                )

                time_series = build_complete_time_series(
                    daily_sales=daily_sales,
                    tanggal_awal=tanggal_awal,
                    tanggal_akhir=tanggal_akhir,
                )

                # Menyimpan data awal yang diuji.
                csv_time_series = (
                    OUTPUT_DIR
                    / f"02_data_awal_{kode_item}.csv"
                )

                time_series.to_csv(
                    csv_time_series,
                    index=False,
                    encoding="utf-8-sig",
                )

                try:
                    adf_result = run_adf_test(
                        time_series["jumlah_penjualan"]
                    )

                    hasil_pengujian.append(
                        {
                            "No.": nomor,
                            "Kode Obat": kode_item,
                            "Nama Obat": nama_item,
                            "Jumlah Observasi": (
                                adf_result[
                                    "jumlah_observasi"
                                ]
                            ),
                            "Statistik ADF": round(
                                adf_result[
                                    "statistik_adf"
                                ],
                                6,
                            ),
                            "P-value": round(
                                adf_result["p_value"],
                                6,
                            ),
                            "Nilai Kritis 1%": round(
                                adf_result[
                                    "nilai_kritis_1"
                                ],
                                6,
                            ),
                            "Nilai Kritis 5%": round(
                                adf_result[
                                    "nilai_kritis_5"
                                ],
                                6,
                            ),
                            "Nilai Kritis 10%": round(
                                adf_result[
                                    "nilai_kritis_10"
                                ],
                                6,
                            ),
                            "Lag Digunakan": (
                                adf_result[
                                    "lag_digunakan"
                                ]
                            ),
                            "AIC Terbaik": round(
                                adf_result["nilai_aic"],
                                6,
                            ),
                            "Keterangan": (
                                adf_result[
                                    "keterangan"
                                ]
                            ),
                            "Rekomendasi": (
                                adf_result[
                                    "rekomendasi"
                                ]
                            ),
                        }
                    )

                except ValueError as error:
                    hasil_pengujian.append(
                        {
                            "No.": nomor,
                            "Kode Obat": kode_item,
                            "Nama Obat": nama_item,
                            "Jumlah Observasi": len(
                                time_series
                            ),
                            "Statistik ADF": None,
                            "P-value": None,
                            "Nilai Kritis 1%": None,
                            "Nilai Kritis 5%": None,
                            "Nilai Kritis 10%": None,
                            "Lag Digunakan": None,
                            "AIC Terbaik": None,
                            "Keterangan": (
                                "Tidak dapat diuji"
                            ),
                            "Rekomendasi": str(error),
                        }
                    )

        if not hasil_pengujian:
            raise ValueError(
                "Tidak ada data obat yang berhasil diuji."
            )

        result_df = pd.DataFrame(hasil_pengujian)

        csv_result_path = (
            OUTPUT_DIR
            / "02_tabel_5_5_uji_stasioneritas_data_awal.csv"
        )

        result_df.to_csv(
            csv_result_path,
            index=False,
            encoding="utf-8-sig",
        )

        image_path = create_table_image(result_df)

        print_result(result_df)

        print("\nFILE BERHASIL DIBUAT")
        print(f"Data hasil ADF : {csv_result_path.resolve()}")
        print(f"Gambar tabel   : {image_path.resolve()}")

        for kode_item in KODE_ITEMS:
            file_awal = (
                OUTPUT_DIR
                / f"02_data_awal_{kode_item}.csv"
            )

            if file_awal.exists():
                print(
                    f"Data awal      : {file_awal.resolve()}"
                )

    except SQLAlchemyError as error:
        print("\nKoneksi atau kueri database gagal.")
        print(
            "Periksa konfigurasi database dan "
            "nama kolom pada tabel."
        )
        print(f"Detail kesalahan: {error}")

    except ValueError as error:
        print(f"\nData tidak dapat diproses: {error}")

    except Exception as error:
        print("\nTerjadi kesalahan.")
        print(f"Detail kesalahan: {error}")


if __name__ == "__main__":
    main()