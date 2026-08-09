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
# FILE HASIL TABEL SEBELUMNYA
# ============================================================

OUTPUT_DIR = Path("hasil_analisis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FORECAST_CSV = (
    OUTPUT_DIR
    / "07_tabel_5_11_hasil_prediksi_10_obat.csv"
)

SAFETY_STOCK_CSV = (
    OUTPUT_DIR
    / "08_tabel_5_12_hasil_perhitungan_safety_stock.csv"
)


# ============================================================
# DAFTAR 10 OBAT
# ============================================================

OBAT_CONFIG = [
    {"no": 1, "kode_item": "F000714", "nama_default": "ciprofloxacin hcl 500"},
    {"no": 2, "kode_item": "F000888", "nama_default": "Grantusif"},
    {"no": 3, "kode_item": "F000725", "nama_default": "dexametason 0,5"},
    {"no": 4, "kode_item": "F000671", "nama_default": "amoxilin 500"},
    {"no": 5, "kode_item": "F000675", "nama_default": "asmef 500"},
    {"no": 6, "kode_item": "F000900", "nama_default": "paracetamol tab"},
    {"no": 7, "kode_item": "F000866", "nama_default": "simvastatin 20"},
    {"no": 8, "kode_item": "F000083", "nama_default": "cair tolak angin"},
    {"no": 9, "kode_item": "F000668", "nama_default": "amlo 10"},
    {"no": 10, "kode_item": "F000841", "nama_default": "piroxicam 20"},
]


# ============================================================
# KONFIGURASI STATUS PERSEDIAAN
# ============================================================

# Pemesanan ulang direkomendasikan apabila:
# stok aktual <= reorder point.
STATUS_PERLU_PESAN = "Perlu Pesan Ulang"
STATUS_BELUM_PERLU = "Belum Perlu Pesan Ulang"
STATUS_STOK_TIDAK_TERSEDIA = "Data Stok Tidak Tersedia"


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
# VALIDASI DAN PEMBACAAN FILE
# ============================================================

def require_columns(dataframe, required_columns, file_name):
    """Memastikan kolom yang diperlukan tersedia."""

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom berikut tidak ditemukan pada {file_name}: "
            f"{', '.join(missing_columns)}"
        )


def normalize_text(value):
    """Menormalkan teks untuk pencocokan nama obat."""

    return " ".join(
        str(value).strip().casefold().split()
    )


def read_previous_results():
    """Membaca hasil prediksi dan safety stock."""

    if not FORECAST_CSV.exists():
        raise FileNotFoundError(
            "File hasil prediksi tidak ditemukan: "
            f"{FORECAST_CSV.resolve()}"
        )

    if not SAFETY_STOCK_CSV.exists():
        raise FileNotFoundError(
            "File hasil safety stock tidak ditemukan: "
            f"{SAFETY_STOCK_CSV.resolve()}"
        )

    forecast_df = pd.read_csv(
        FORECAST_CSV,
        encoding="utf-8-sig",
    )

    safety_df = pd.read_csv(
        SAFETY_STOCK_CSV,
        encoding="utf-8-sig",
    )

    require_columns(
        forecast_df,
        [
            "No.",
            "Nama Obat",
            "Rata-rata Harian",
        ],
        FORECAST_CSV.name,
    )

    require_columns(
        safety_df,
        [
            "No.",
            "Kode Item",
            "Nama Obat",
            "Lead Time",
            "Safety Stock",
        ],
        SAFETY_STOCK_CSV.name,
    )

    # Safety Stock Mentah diperlukan agar ROP dihitung dari nilai
    # sebelum pembulatan. Jika kolom tidak tersedia, script memakai
    # Safety Stock sebagai nilai cadangan.
    if "Safety Stock Mentah" not in safety_df.columns:
        safety_df["Safety Stock Mentah"] = safety_df[
            "Safety Stock"
        ]

    forecast_df["_nama_normal"] = (
        forecast_df["Nama Obat"].map(normalize_text)
    )

    safety_df["_nama_normal"] = (
        safety_df["Nama Obat"].map(normalize_text)
    )

    return forecast_df, safety_df


def find_forecast_row(
    forecast_df,
    nomor,
    nama_default,
):
    """Mencari data prediksi berdasarkan nomor atau nama obat."""

    by_number = forecast_df.loc[
        pd.to_numeric(
            forecast_df["No."],
            errors="coerce",
        ) == nomor
    ]

    if len(by_number) == 1:
        return by_number.iloc[0]

    by_name = forecast_df.loc[
        forecast_df["_nama_normal"]
        == normalize_text(nama_default)
    ]

    if len(by_name) == 1:
        return by_name.iloc[0]

    raise ValueError(
        "Data prediksi tidak ditemukan atau tidak unik untuk "
        f"{nama_default}."
    )


def find_safety_row(
    safety_df,
    nomor,
    kode_item,
    nama_default,
):
    """Mencari data safety stock berdasarkan kode, nomor, atau nama."""

    by_code = safety_df.loc[
        safety_df["Kode Item"].astype(str).str.strip()
        == kode_item
    ]

    if len(by_code) == 1:
        return by_code.iloc[0]

    by_number = safety_df.loc[
        pd.to_numeric(
            safety_df["No."],
            errors="coerce",
        ) == nomor
    ]

    if len(by_number) == 1:
        return by_number.iloc[0]

    by_name = safety_df.loc[
        safety_df["_nama_normal"]
        == normalize_text(nama_default)
    ]

    if len(by_name) == 1:
        return by_name.iloc[0]

    raise ValueError(
        "Data safety stock tidak ditemukan atau tidak unik untuk "
        f"{nama_default}."
    )


# ============================================================
# PENGAMBILAN STOK AKTUAL
# ============================================================

def get_current_stock(connection):
    """
    Mengambil stok aktual setiap kode obat.

    Stok aktual diperoleh dengan menjumlahkan qty_available
    dari seluruh batch pada kode_item yang sama.
    """

    query = text(
        """
        SELECT
            kode_item,
            SUM(COALESCE(qty_available, 0)) AS stok_aktual,
            MAX(updated_at) AS pembaruan_terakhir
        FROM stok_ditangan
        GROUP BY kode_item
        """
    )

    stock_df = pd.read_sql_query(
        query,
        connection,
    )

    if stock_df.empty:
        raise ValueError(
            "Data pada tabel stok_ditangan tidak ditemukan."
        )

    stock_df["kode_item"] = (
        stock_df["kode_item"].astype(str).str.strip()
    )

    stock_df["stok_aktual"] = pd.to_numeric(
        stock_df["stok_aktual"],
        errors="coerce",
    )

    return stock_df


def find_stock_row(stock_df, kode_item):
    """Mencari stok aktual berdasarkan kode item."""

    stock_row = stock_df.loc[
        stock_df["kode_item"] == kode_item
    ]

    if stock_row.empty:
        return None

    return stock_row.iloc[0]


# ============================================================
# PERHITUNGAN REORDER POINT
# ============================================================

def calculate_reorder_point(
    average_forecast,
    lead_time,
    safety_stock_raw,
):
    """
    Menghitung reorder point:

    ROP = (rata-rata prediksi harian × lead time)
          + safety stock

    Perhitungan menggunakan safety stock sebelum pembulatan,
    kemudian hasil akhir ROP dibulatkan ke atas.
    """

    average_forecast = float(average_forecast)
    lead_time = float(lead_time)
    safety_stock_raw = float(safety_stock_raw)

    values = [
        average_forecast,
        lead_time,
        safety_stock_raw,
    ]

    if not all(np.isfinite(value) for value in values):
        raise ValueError(
            "Rata-rata prediksi, lead time, atau safety stock "
            "mengandung nilai tidak valid."
        )

    if average_forecast < 0:
        raise ValueError(
            "Rata-rata prediksi tidak boleh bernilai negatif."
        )

    if lead_time <= 0:
        raise ValueError(
            "Lead time harus lebih besar dari nol."
        )

    if safety_stock_raw < 0:
        raise ValueError(
            "Safety stock tidak boleh bernilai negatif."
        )

    kebutuhan_lead_time = (
        average_forecast * lead_time
    )

    reorder_point_raw = (
        kebutuhan_lead_time
        + safety_stock_raw
    )

    reorder_point_rounded = int(
        math.ceil(reorder_point_raw)
    )

    return (
        kebutuhan_lead_time,
        reorder_point_raw,
        reorder_point_rounded,
    )


def determine_inventory_status(
    current_stock,
    reorder_point,
):
    """Menentukan status pemesanan ulang."""

    if current_stock is None or pd.isna(current_stock):
        return STATUS_STOK_TIDAK_TERSEDIA

    if float(current_stock) <= float(reorder_point):
        return STATUS_PERLU_PESAN

    return STATUS_BELUM_PERLU


# ============================================================
# PEMBUATAN GAMBAR TABEL 5.13
# ============================================================

def create_table_image(result_df):
    """Membuat gambar Tabel 5.13 dalam format PNG."""

    output_path = (
        OUTPUT_DIR
        / "09_tabel_5_13_reorder_point_status_persediaan.png"
    )

    display_columns = [
        "No.",
        "Nama Obat",
        "Rata-rata Prediksi",
        "Lead Time",
        "Safety Stock",
        "Reorder Point",
        "Stok Aktual",
        "Status",
    ]

    table_df = result_df[display_columns].copy()

    table_df["Rata-rata Prediksi"] = (
        table_df["Rata-rata Prediksi"].apply(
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

    for column in [
        "Safety Stock",
        "Reorder Point",
    ]:
        table_df[column] = table_df[column].apply(
            lambda value: (
                f"{int(value)}"
                if pd.notna(value)
                else "-"
            )
        )

    table_df["Stok Aktual"] = (
        table_df["Stok Aktual"].apply(
            lambda value: (
                f"{value:g}"
                if pd.notna(value)
                else "-"
            )
        )
    )

    figure_height = max(
        7.0,
        2.2 + len(table_df) * 0.52,
    )

    fig = plt.figure(
        figsize=(24, figure_height),
        facecolor="white",
    )

    ax = fig.add_axes([
        0.015,
        0.060,
        0.970,
        0.805,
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
    table_plot.set_fontsize(17)

    row_count = len(table_df) + 1

    # Total lebar kolom = 1.00.
    column_widths = {
        0: 0.045,  # No.
        1: 0.200,  # Nama Obat
        2: 0.135,  # Rata-rata Prediksi
        3: 0.100,  # Lead Time
        4: 0.105,  # Safety Stock
        5: 0.115,  # Reorder Point
        6: 0.100,  # Stok Aktual
        7: 0.200,  # Status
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

    # Header tabel.
    for column_index in range(len(display_columns)):
        header_cell = table_plot[
            0,
            column_index
        ]

        header_cell.set_facecolor("#2c3e50")
        header_cell.set_text_props(
            color="white",
            fontweight="bold",
            fontsize=17,
        )

    # Baris isi tabel.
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
                fontsize=17,
            )

    fig.suptitle(
        "Tabel 5.13 Hasil Perhitungan Reorder Point "
        "dan Status Persediaan",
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
    result_rows = []

    try:
        forecast_df, safety_df = (
            read_previous_results()
        )

        engine = create_database_engine()

        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

            print("Koneksi database berhasil.")
            print(f"Database: {DB_NAME}")

            stock_df = get_current_stock(
                connection
            )

            for config in OBAT_CONFIG:
                nomor = int(config["no"])
                kode_item = config["kode_item"]
                nama_default = config["nama_default"]

                print("\n" + "=" * 90)
                print(
                    f"Memproses obat ke-{nomor}: "
                    f"{nama_default}"
                )
                print("=" * 90)

                forecast_row = find_forecast_row(
                    forecast_df=forecast_df,
                    nomor=nomor,
                    nama_default=nama_default,
                )

                safety_row = find_safety_row(
                    safety_df=safety_df,
                    nomor=nomor,
                    kode_item=kode_item,
                    nama_default=nama_default,
                )

                nama_obat = str(
                    safety_row["Nama Obat"]
                ).strip()

                if not nama_obat:
                    nama_obat = str(
                        forecast_row["Nama Obat"]
                    ).strip()

                if not nama_obat:
                    nama_obat = nama_default

                average_forecast = pd.to_numeric(
                    forecast_row["Rata-rata Harian"],
                    errors="coerce",
                )

                lead_time = pd.to_numeric(
                    safety_row["Lead Time"],
                    errors="coerce",
                )

                safety_stock_raw = pd.to_numeric(
                    safety_row["Safety Stock Mentah"],
                    errors="coerce",
                )

                safety_stock_rounded = pd.to_numeric(
                    safety_row["Safety Stock"],
                    errors="coerce",
                )

                (
                    lead_time_demand,
                    reorder_point_raw,
                    reorder_point_rounded,
                ) = calculate_reorder_point(
                    average_forecast=average_forecast,
                    lead_time=lead_time,
                    safety_stock_raw=safety_stock_raw,
                )

                stock_row = find_stock_row(
                    stock_df=stock_df,
                    kode_item=kode_item,
                )

                if stock_row is None:
                    current_stock = np.nan
                    last_updated = pd.NaT
                else:
                    current_stock = float(
                        stock_row["stok_aktual"]
                    )
                    last_updated = pd.to_datetime(
                        stock_row["pembaruan_terakhir"],
                        errors="coerce",
                    )

                inventory_status = (
                    determine_inventory_status(
                        current_stock=current_stock,
                        reorder_point=reorder_point_rounded,
                    )
                )

                stock_difference = (
                    current_stock - reorder_point_rounded
                    if pd.notna(current_stock)
                    else np.nan
                )

                result_rows.append(
                    {
                        "No.": nomor,
                        "Kode Item": kode_item,
                        "Nama Obat": nama_obat,
                        "Rata-rata Prediksi": float(
                            average_forecast
                        ),
                        "Lead Time": float(lead_time),
                        "Kebutuhan Selama Lead Time": (
                            lead_time_demand
                        ),
                        "Safety Stock Mentah": float(
                            safety_stock_raw
                        ),
                        "Safety Stock": int(
                            safety_stock_rounded
                        ),
                        "Reorder Point Mentah": (
                            reorder_point_raw
                        ),
                        "Reorder Point": (
                            reorder_point_rounded
                        ),
                        "Stok Aktual": current_stock,
                        "Selisih Stok terhadap ROP": (
                            stock_difference
                        ),
                        "Status": inventory_status,
                        "Pembaruan Stok Terakhir": (
                            last_updated
                        ),
                    }
                )

                print(f"Nama obat               : {nama_obat}")
                print(
                    f"Rata-rata prediksi      : "
                    f"{average_forecast:.4f} unit/hari"
                )
                print(
                    f"Lead time               : "
                    f"{lead_time:g} hari"
                )
                print(
                    f"Kebutuhan lead time     : "
                    f"{lead_time_demand:.4f} unit"
                )
                print(
                    f"Safety stock mentah     : "
                    f"{safety_stock_raw:.4f} unit"
                )
                print(
                    f"Reorder point mentah    : "
                    f"{reorder_point_raw:.4f} unit"
                )
                print(
                    f"Reorder point           : "
                    f"{reorder_point_rounded} unit"
                )

                if pd.notna(current_stock):
                    print(
                        f"Stok aktual             : "
                        f"{current_stock:g} unit"
                    )
                else:
                    print(
                        "Stok aktual             : "
                        "Tidak tersedia"
                    )

                print(
                    f"Status                  : "
                    f"{inventory_status}"
                )

        if not result_rows:
            raise ValueError(
                "Tidak ada data yang berhasil diproses."
            )

        result_df = pd.DataFrame(
            result_rows
        )

        csv_path = (
            OUTPUT_DIR
            / "09_tabel_5_13_reorder_point_status_persediaan.csv"
        )

        result_df.to_csv(
            csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        image_path = create_table_image(
            result_df
        )

        print("\n" + "=" * 140)
        print(
            "TABEL 5.13 HASIL PERHITUNGAN REORDER POINT "
            "DAN STATUS PERSEDIAAN"
        )
        print("=" * 140)

        print(
            result_df[
                [
                    "No.",
                    "Nama Obat",
                    "Rata-rata Prediksi",
                    "Lead Time",
                    "Safety Stock",
                    "Reorder Point",
                    "Stok Aktual",
                    "Status",
                ]
            ].to_string(
                index=False
            )
        )

        print("\nFILE BERHASIL DIBUAT")
        print(f"Tabel CSV : {csv_path.resolve()}")
        print(f"Tabel PNG : {image_path.resolve()}")

    except FileNotFoundError as error:
        print(f"\nFile masukan tidak ditemukan: {error}")
        print(
            "Jalankan terlebih dahulu script Tabel 5.11 "
            "dan Tabel 5.12."
        )

    except SQLAlchemyError as error:
        print("\nKoneksi atau kueri database gagal.")
        print(
            "Periksa konfigurasi database, tabel stok_ditangan, "
            "dan kolom qty_available."
        )
        print(f"Detail kesalahan: {error}")

    except ValueError as error:
        print(f"\nData tidak dapat diproses: {error}")

    except Exception as error:
        print("\nTerjadi kesalahan yang tidak diperkirakan.")
        print(f"Detail kesalahan: {error}")


if __name__ == "__main__":
    main()
