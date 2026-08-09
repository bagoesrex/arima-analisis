from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import URL, create_engine, text
from sqlalchemy.exc import SQLAlchemyError


# ============================================================
# KONFIGURASI DATABASE
# ============================================================

DB_HOST = "127.0.0.1"
DB_PORT = 3306
DB_USER = "root"
DB_PASSWORD = ""
DB_NAME = "db_warehouse"


# ============================================================
# KONFIGURASI PERHITUNGAN SAFETY STOCK
# ============================================================

# Tingkat pelayanan 95%.
Z_VALUE = 1.65

# Standar deviasi dihitung sebagai standar deviasi sampel.
STANDARD_DEVIATION_DDOF = 1

GUNAKAN_FILTER_STATUS = True
STATUS_RESEP = "selesai"

# Apabila lead_time_days pada master_harga kosong atau tidak valid,
# script tidak akan membuat asumsi otomatis. Nilai tersebut akan
# ditampilkan sebagai "-" pada tabel.
DEFAULT_LEAD_TIME_DAYS = None

# Lead time dapat ditentukan manual berdasarkan kode item apabila
# data pada master_harga belum tersedia.
#
# Contoh:
# LEAD_TIME_OVERRIDES = {
#     "F000714": 3,
#     "F000888": 2,
# }
LEAD_TIME_OVERRIDES = {}


# ============================================================
# DAFTAR 10 OBAT
# ============================================================

OBAT_CONFIG = [
    {"kode_item": "F000714", "nama_default": "ciprofloxacin hcl 500"},
    {"kode_item": "F000888", "nama_default": "Grantusif"},
    {"kode_item": "F000725", "nama_default": "dexametason 0,5"},
    {"kode_item": "F000671", "nama_default": "amoxilin 500"},
    {"kode_item": "F000675", "nama_default": "asmef 500"},
    {"kode_item": "F000900", "nama_default": "paracetamol tab"},
    {"kode_item": "F000866", "nama_default": "simvastatin 20"},
    {"kode_item": "F000083", "nama_default": "cair tolak angin"},
    {"kode_item": "F000668", "nama_default": "amlo 10"},
    {"kode_item": "F000841", "nama_default": "piroxicam 20"},
]


# ============================================================
# DIREKTORI HASIL
# ============================================================

OUTPUT_DIR = Path("hasil_analisis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# KONEKSI DATABASE
# ============================================================

def create_database_engine():
    """Membuat koneksi SQLAlchemy ke MySQL atau MariaDB."""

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


# ============================================================
# PENGAMBILAN DATA
# ============================================================

def get_database_date_range(connection):
    """Mengambil tanggal awal dan akhir transaksi penjualan."""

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
        raise ValueError("Rentang tanggal penjualan tidak ditemukan.")

    tanggal_awal = pd.to_datetime(result.loc[0, "tanggal_awal"])
    tanggal_akhir = pd.to_datetime(result.loc[0, "tanggal_akhir"])

    if pd.isna(tanggal_awal) or pd.isna(tanggal_akhir):
        raise ValueError("Tanggal awal atau tanggal akhir tidak valid.")

    return tanggal_awal, tanggal_akhir


def get_daily_sales(connection, kode_item):
    """Mengambil total penjualan harian untuk satu obat."""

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
        ORDER BY
            DATE(p.tanggal)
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


def get_master_data(connection, kode_item):
    """Mengambil nama obat dan lead time dari tabel master_harga."""

    query = text(
        """
        SELECT
            kode_item,
            nama_item,
            lead_time_days
        FROM master_harga
        WHERE kode_item = :kode_item
        LIMIT 1
        """
    )

    result = pd.read_sql_query(
        query,
        connection,
        params={"kode_item": kode_item},
    )

    if result.empty:
        return {
            "nama_item": None,
            "lead_time_days": None,
        }

    return {
        "nama_item": result.loc[0, "nama_item"],
        "lead_time_days": result.loc[0, "lead_time_days"],
    }


# ============================================================
# PEMBENTUKAN DERET WAKTU
# ============================================================

def build_complete_time_series(
    daily_sales,
    tanggal_awal,
    tanggal_akhir,
):
    """
    Membentuk deret waktu harian lengkap.

    Tanggal tanpa transaksi diisi dengan nilai nol agar interval
    pengamatan tetap konsisten.
    """

    data = daily_sales.copy()

    data["tanggal"] = pd.to_datetime(data["tanggal"])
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
        .reindex(
            seluruh_tanggal,
            fill_value=0,
        )
        .rename_axis("tanggal")
        .reset_index()
    )

    time_series["jumlah_penjualan"] = (
        time_series["jumlah_penjualan"].astype(float)
    )

    return time_series


# ============================================================
# PERHITUNGAN SAFETY STOCK
# ============================================================

def resolve_lead_time(kode_item, database_lead_time):
    """
    Menentukan lead time.

    Prioritas:
    1. LEAD_TIME_OVERRIDES;
    2. lead_time_days dari master_harga;
    3. DEFAULT_LEAD_TIME_DAYS.
    """

    if kode_item in LEAD_TIME_OVERRIDES:
        lead_time = LEAD_TIME_OVERRIDES[kode_item]
        source = "override"

    elif pd.notna(database_lead_time):
        lead_time = database_lead_time
        source = "master_harga"

    else:
        lead_time = DEFAULT_LEAD_TIME_DAYS
        source = "default"

    if lead_time is None:
        return None, "tidak tersedia"

    try:
        lead_time = float(lead_time)
    except (TypeError, ValueError):
        return None, "tidak valid"

    if not np.isfinite(lead_time) or lead_time <= 0:
        return None, "tidak valid"

    return lead_time, source


def calculate_safety_stock(
    daily_sales_series,
    lead_time_days,
):
    """
    Menghitung safety stock dengan rumus:

    SS = Z × standar deviasi penjualan harian × sqrt(lead time)
    """

    standard_deviation = float(
        daily_sales_series.std(
            ddof=STANDARD_DEVIATION_DDOF
        )
    )

    if not np.isfinite(standard_deviation):
        raise ValueError(
            "Standar deviasi tidak dapat dihitung."
        )

    safety_stock_raw = (
        Z_VALUE
        * standard_deviation
        * math.sqrt(lead_time_days)
    )

    safety_stock_rounded = int(
        math.ceil(safety_stock_raw)
    )

    return (
        standard_deviation,
        safety_stock_raw,
        safety_stock_rounded,
    )


# ============================================================
# PEMBUATAN GAMBAR TABEL 5.12
# ============================================================

def create_table_image(result_df):
    """Membuat gambar Tabel 5.12 dalam format PNG."""

    output_path = (
        OUTPUT_DIR
        / "08_tabel_5_12_hasil_perhitungan_safety_stock.png"
    )

    display_columns = [
        "No.",
        "Nama Obat",
        "Standar Deviasi",
        "Nilai Z",
        "Lead Time",
        "Safety Stock",
    ]

    table_df = result_df[display_columns].copy()

    table_df["Standar Deviasi"] = (
        table_df["Standar Deviasi"].apply(
            lambda value: (
                f"{value:.4f}"
                if pd.notna(value)
                else "-"
            )
        )
    )

    table_df["Nilai Z"] = (
        table_df["Nilai Z"].apply(
            lambda value: (
                f"{value:.2f}"
                if pd.notna(value)
                else "-"
            )
        )
    )

    table_df["Lead Time"] = (
        table_df["Lead Time"].apply(
            lambda value: (
                f"{value:g} hari"
                if pd.notna(value)
                else "-"
            )
        )
    )

    table_df["Safety Stock"] = (
        table_df["Safety Stock"].apply(
            lambda value: (
                f"{int(value)}"
                if pd.notna(value)
                else "-"
            )
        )
    )

    figure_height = max(
        6.6,
        2.1 + len(table_df) * 0.50,
    )

    fig = plt.figure(
        figsize=(17, figure_height),
        facecolor="white",
    )

    ax = fig.add_axes([
        0.025,
        0.065,
        0.950,
        0.800,
    ])

    ax.axis("off")

    table_plot = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        cellLoc="center",
        colLoc="center",
        bbox=[0, 0, 1, 1],
    )

    table_plot.auto_set_font_size(False)
    table_plot.set_fontsize(13)

    row_count = len(table_df) + 1

    # Total lebar kolom = 1.00.
    column_widths = {
        0: 0.06,  # No.
        1: 0.31,  # Nama Obat
        2: 0.19,  # Standar Deviasi
        3: 0.12,  # Nilai Z
        4: 0.15,  # Lead Time
        5: 0.17,  # Safety Stock
    }

    for column_index, width in column_widths.items():
        for row_index in range(row_count):
            cell = table_plot[
                row_index,
                column_index
            ]

            cell.set_width(width)
            cell.set_edgecolor("black")
            cell.set_linewidth(0.9)

    for column_index in range(len(display_columns)):
        header_cell = table_plot[
            0,
            column_index
        ]

        header_cell.set_facecolor("#2c3e50")
        header_cell.set_text_props(
            color="white",
            fontweight="bold",
            fontsize=13,
        )

    for row_index in range(1, row_count):
        row_background = (
            "#f2f2f2"
            if row_index % 2 == 0
            else "white"
        )

        for column_index in range(len(display_columns)):
            cell = table_plot[
                row_index,
                column_index
            ]

            cell.set_facecolor(row_background)
            cell.set_text_props(
                color="black",
                fontsize=13,
            )

    fig.suptitle(
        "Tabel 5.12 Hasil Perhitungan Safety Stock",
        fontsize=18,
        fontweight="bold",
        y=0.965,
    )

    fig.savefig(
        output_path,
        dpi=350,
        bbox_inches="tight",
        pad_inches=0.12,
        facecolor="white",
    )

    plt.close(fig)

    return output_path


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main():
    summary_rows = []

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
                "Periode data historis: "
                f"{tanggal_awal:%d-%m-%Y} sampai "
                f"{tanggal_akhir:%d-%m-%Y}"
            )

            for nomor, config in enumerate(
                OBAT_CONFIG,
                start=1,
            ):
                kode_item = config["kode_item"]
                nama_default = config["nama_default"]

                print("\n" + "=" * 85)
                print(
                    f"Memproses obat ke-{nomor}: "
                    f"{nama_default}"
                )
                print("=" * 85)

                master_data = get_master_data(
                    connection,
                    kode_item,
                )

                daily_sales = get_daily_sales(
                    connection,
                    kode_item,
                )

                if daily_sales.empty:
                    print(
                        f"Data penjualan {kode_item} tidak ditemukan."
                    )

                    summary_rows.append(
                        {
                            "No.": nomor,
                            "Kode Item": kode_item,
                            "Nama Obat": (
                                master_data["nama_item"]
                                or nama_default
                            ),
                            "Jumlah Observasi": 0,
                            "Standar Deviasi": np.nan,
                            "Nilai Z": Z_VALUE,
                            "Lead Time": np.nan,
                            "Safety Stock Mentah": np.nan,
                            "Safety Stock": np.nan,
                            "Sumber Lead Time": "tidak tersedia",
                            "Status": "Data penjualan tidak ditemukan",
                        }
                    )
                    continue

                nama_obat = (
                    str(master_data["nama_item"]).strip()
                    if pd.notna(master_data["nama_item"])
                    else str(
                        daily_sales.iloc[0]["nama_item"]
                    ).strip()
                )

                if not nama_obat:
                    nama_obat = nama_default

                time_series = build_complete_time_series(
                    daily_sales=daily_sales,
                    tanggal_awal=tanggal_awal,
                    tanggal_akhir=tanggal_akhir,
                )

                lead_time, lead_time_source = (
                    resolve_lead_time(
                        kode_item=kode_item,
                        database_lead_time=(
                            master_data["lead_time_days"]
                        ),
                    )
                )

                if lead_time is None:
                    standard_deviation = float(
                        time_series["jumlah_penjualan"].std(
                            ddof=STANDARD_DEVIATION_DDOF
                        )
                    )

                    summary_rows.append(
                        {
                            "No.": nomor,
                            "Kode Item": kode_item,
                            "Nama Obat": nama_obat,
                            "Jumlah Observasi": len(time_series),
                            "Standar Deviasi": standard_deviation,
                            "Nilai Z": Z_VALUE,
                            "Lead Time": np.nan,
                            "Safety Stock Mentah": np.nan,
                            "Safety Stock": np.nan,
                            "Sumber Lead Time": lead_time_source,
                            "Status": (
                                "Lead time belum tersedia atau tidak valid"
                            ),
                        }
                    )

                    print(f"Nama obat        : {nama_obat}")
                    print(
                        f"Standar deviasi : "
                        f"{standard_deviation:.6f}"
                    )
                    print(
                        "Lead time        : Tidak tersedia"
                    )
                    print(
                        "Safety stock     : Belum dapat dihitung"
                    )
                    continue

                (
                    standard_deviation,
                    safety_stock_raw,
                    safety_stock_rounded,
                ) = calculate_safety_stock(
                    daily_sales_series=(
                        time_series["jumlah_penjualan"]
                    ),
                    lead_time_days=lead_time,
                )

                summary_rows.append(
                    {
                        "No.": nomor,
                        "Kode Item": kode_item,
                        "Nama Obat": nama_obat,
                        "Jumlah Observasi": len(time_series),
                        "Standar Deviasi": standard_deviation,
                        "Nilai Z": Z_VALUE,
                        "Lead Time": lead_time,
                        "Safety Stock Mentah": safety_stock_raw,
                        "Safety Stock": safety_stock_rounded,
                        "Sumber Lead Time": lead_time_source,
                        "Status": "Berhasil",
                    }
                )

                print(f"Nama obat        : {nama_obat}")
                print(
                    f"Standar deviasi : "
                    f"{standard_deviation:.6f}"
                )
                print(
                    f"Nilai Z          : "
                    f"{Z_VALUE:.2f}"
                )
                print(
                    f"Lead time        : "
                    f"{lead_time:g} hari"
                )
                print(
                    f"Safety stock raw : "
                    f"{safety_stock_raw:.6f}"
                )
                print(
                    f"Safety stock     : "
                    f"{safety_stock_rounded} unit"
                )

        if not summary_rows:
            raise ValueError(
                "Tidak ada data yang berhasil diproses."
            )

        result_df = pd.DataFrame(
            summary_rows
        )

        csv_path = (
            OUTPUT_DIR
            / "08_tabel_5_12_hasil_perhitungan_safety_stock.csv"
        )

        result_df.to_csv(
            csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        image_path = create_table_image(
            result_df
        )

        print("\n" + "=" * 105)
        print(
            "TABEL 5.12 HASIL PERHITUNGAN SAFETY STOCK"
        )
        print("=" * 105)

        print(
            result_df[
                [
                    "No.",
                    "Nama Obat",
                    "Standar Deviasi",
                    "Nilai Z",
                    "Lead Time",
                    "Safety Stock",
                    "Status",
                ]
            ].to_string(
                index=False
            )
        )

        print("\nFILE BERHASIL DIBUAT")
        print(f"Tabel CSV : {csv_path.resolve()}")
        print(f"Tabel PNG : {image_path.resolve()}")

        missing_lead_time = result_df.loc[
            result_df["Lead Time"].isna()
        ]

        if not missing_lead_time.empty:
            print(
                "\nPERINGATAN: Beberapa obat belum memiliki "
                "lead time yang valid."
            )
            print(
                "Isi lead_time_days pada master_harga atau tambahkan "
                "nilainya ke LEAD_TIME_OVERRIDES."
            )
            print(
                missing_lead_time[
                    [
                        "Kode Item",
                        "Nama Obat",
                    ]
                ].to_string(
                    index=False
                )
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
        print("\nTerjadi kesalahan yang tidak diperkirakan.")
        print(f"Detail kesalahan: {error}")


if __name__ == "__main__":
    main()
