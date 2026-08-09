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

# Sepuluh obat dengan total penjualan tertinggi.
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

# Tingkat signifikansi pengujian ADF.
ALPHA = 0.05

# Batas maksimal differencing.
# Nilai d pada ARIMA umumnya berada pada 0, 1, atau 2.
MAX_DIFFERENCING = 2

# Hanya menggunakan transaksi yang telah selesai.
GUNAKAN_FILTER_STATUS = True
STATUS_RESEP = "selesai"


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
        ORDER BY
            DATE(p.tanggal)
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


# ============================================================
# PEMBENTUKAN DERET WAKTU
# ============================================================

def build_complete_time_series(
    daily_sales: pd.DataFrame,
    tanggal_awal: pd.Timestamp,
    tanggal_akhir: pd.Timestamp,
) -> pd.DataFrame:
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

    # Mengantisipasi apabila terdapat tanggal yang berulang.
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
# UJI AUGMENTED DICKEY-FULLER
# ============================================================

def run_adf_test(
    series: pd.Series,
) -> dict:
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
        "lag_digunakan": int(result[2]),
        "jumlah_observasi": int(result[3]),
        "nilai_kritis_1": float(result[4]["1%"]),
        "nilai_kritis_5": float(result[4]["5%"]),
        "nilai_kritis_10": float(result[4]["10%"]),
        "nilai_aic": float(result[5]),
    }


def find_stationary_series(
    series: pd.Series,
) -> tuple[dict, list[dict]]:
    """
    Melakukan differencing sampai data dinyatakan stasioner
    atau mencapai batas maksimal differencing.

    Data dinyatakan stasioner apabila p-value < 0,05.
    """

    current_series = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    hasil_per_tingkat = []

    for tingkat_d in range(MAX_DIFFERENCING + 1):
        adf_result = run_adf_test(current_series)

        # Kriteria utama stasioneritas.
        stasioner = adf_result["p_value"] < ALPHA

        hasil_tingkat = {
            "tingkat_d": tingkat_d,
            "series": current_series.copy(),
            "hasil_adf": adf_result,
            "stasioner": stasioner,
        }

        hasil_per_tingkat.append(hasil_tingkat)

        if stasioner:
            return hasil_tingkat, hasil_per_tingkat

        if tingkat_d < MAX_DIFFERENCING:
            current_series = (
                current_series.diff().dropna()
            )

    return hasil_per_tingkat[-1], hasil_per_tingkat


# ============================================================
# PENYIMPANAN DATA HASIL DIFFERENCING
# ============================================================

def save_final_series(
    time_series: pd.DataFrame,
    hasil_akhir: dict,
    nama_item: str,
) -> Path:
    """Menyimpan deret waktu akhir setelah differencing."""

    tingkat_d = hasil_akhir["tingkat_d"]
    series_hasil = hasil_akhir["series"]

    tanggal_hasil = time_series.loc[
        series_hasil.index,
        "tanggal",
    ].reset_index(drop=True)

    result = pd.DataFrame(
        {
            "tanggal": tanggal_hasil,
            f"data_stasioner_d{tingkat_d}": (
                series_hasil.reset_index(drop=True)
            ),
        }
    )

    nama_file_aman = "".join(
        karakter
        if karakter.isalnum() or karakter in ("-", "_")
        else "_"
        for karakter in nama_item
    )

    output_path = (
        OUTPUT_DIR
        / f"03_data_stasioner_{nama_file_aman}_d{tingkat_d}.csv"
    )

    result.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    return output_path


# ============================================================
# PEMBUATAN GAMBAR TABEL
# ============================================================

def create_table_image(
    result_df: pd.DataFrame,
) -> Path:
    """
    Membuat gambar Tabel 5.8 Hasil Akhir
    Penentuan Parameter d.
    """

    output_path = (
        OUTPUT_DIR
        / "03_tabel_5_8_hasil_akhir_parameter_d.png"
    )

    # Kode item tidak ditampilkan.
    kolom_tampilan = [
        "No.",
        "Nama Obat",
        "P-value Awal",
        "P-value Akhir",
        "Nilai d",
        "Status Akhir",
    ]

    tabel = result_df[kolom_tampilan].copy()

    # Menampilkan enam angka di belakang koma.
    for column in [
        "P-value Awal",
        "P-value Akhir",
    ]:
        tabel[column] = tabel[column].apply(
            lambda value: (
                f"{value:.6f}"
                if pd.notna(value)
                else "-"
            )
        )

    tinggi_gambar = max(
        2.5,
        1.5 + (len(tabel) * 0.55),
    )

    fig, ax = plt.subplots(
        figsize=(14, tinggi_gambar)
    )

    ax.axis("off")

    table_plot = ax.table(
        cellText=tabel.values,
        colLabels=tabel.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )

    # Format font dan ukuran tabel.
    table_plot.auto_set_font_size(False)
    table_plot.set_fontsize(13)
    table_plot.scale(1, 1.8)

    jumlah_baris = len(tabel) + 1

    # Lebar masing-masing kolom.
    lebar_kolom = {
        0: 0.05,  # No.
        1: 0.30,  # Nama Obat
        2: 0.16,  # P-value Awal
        3: 0.16,  # P-value Akhir
        4: 0.10,  # Nilai d
        5: 0.17,  # Status Akhir
    }

    for index_kolom, lebar in lebar_kolom.items():
        for index_baris in range(jumlah_baris):
            table_plot[
                index_baris,
                index_kolom
            ].set_width(lebar)

    # Format header tabel.
    for index_kolom in range(len(kolom_tampilan)):
        header_cell = table_plot[0, index_kolom]

        header_cell.set_facecolor("#2c3e50")
        header_cell.set_text_props(
            color="white",
            fontweight="bold",
        )

    # Warna baris selang-seling.
    for index_baris in range(1, jumlah_baris):
        warna_baris = (
            "#f2f2f2"
            if index_baris % 2 == 0
            else "white"
        )

        for index_kolom in range(len(kolom_tampilan)):
            table_plot[
                index_baris,
                index_kolom
            ].set_facecolor(warna_baris)

    ax.set_title(
        "Tabel 5.8 Hasil Akhir Penentuan Parameter d",
        pad=20,
        fontsize=13,
        fontweight="bold",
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
# TAMPILAN TERMINAL
# ============================================================

def print_detailed_result(
    nama_item: str,
    seluruh_hasil: list[dict],
) -> None:
    """Menampilkan hasil ADF setiap tingkat differencing."""

    print("\n" + "=" * 70)
    print(f"HASIL UJI ADF: {nama_item}")
    print("=" * 70)

    for hasil in seluruh_hasil:
        tingkat_d = hasil["tingkat_d"]
        adf = hasil["hasil_adf"]

        print(f"\nTingkat differencing d = {tingkat_d}")
        print(
            f"Statistik ADF   : "
            f"{adf['statistik_adf']:.6f}"
        )
        print(
            f"P-value         : "
            f"{adf['p_value']:.6f}"
        )
        print(
            f"Nilai kritis 5% : "
            f"{adf['nilai_kritis_5']:.6f}"
        )
        print(
            "Kesimpulan      : "
            + (
                "Stasioner"
                if hasil["stasioner"]
                else "Tidak stasioner"
            )
        )


def print_result(
    result_df: pd.DataFrame,
) -> None:
    """Menampilkan tabel akhir pada terminal."""

    kolom_terminal = [
        "No.",
        "Nama Obat",
        "P-value Awal",
        "P-value Akhir",
        "Nilai d",
        "Status Akhir",
    ]

    print("\n" + "=" * 100)
    print("TABEL 5.8 HASIL AKHIR PENENTUAN PARAMETER d")
    print("=" * 100)

    print(
        result_df[kolom_terminal].to_string(
            index=False,
        )
    )

    print("=" * 100)


# ============================================================
# PROGRAM UTAMA
# ============================================================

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
                    connection=connection,
                    kode_item=kode_item,
                )

                if daily_sales.empty:
                    print(
                        f"\nData obat {kode_item} tidak ditemukan."
                    )
                    continue

                nama_item = str(
                    daily_sales.iloc[0]["nama_item"]
                )

                print(
                    f"\nMemproses obat: {nama_item}"
                )

                time_series = build_complete_time_series(
                    daily_sales=daily_sales,
                    tanggal_awal=tanggal_awal,
                    tanggal_akhir=tanggal_akhir,
                )

                hasil_akhir, seluruh_hasil = (
                    find_stationary_series(
                        time_series["jumlah_penjualan"]
                    )
                )

                print_detailed_result(
                    nama_item=nama_item,
                    seluruh_hasil=seluruh_hasil,
                )

                hasil_awal_adf = (
                    seluruh_hasil[0]["hasil_adf"]
                )

                hasil_akhir_adf = (
                    hasil_akhir["hasil_adf"]
                )

                tingkat_d = hasil_akhir["tingkat_d"]
                stasioner = hasil_akhir["stasioner"]

                hasil_tabel.append(
                    {
                        "No.": nomor,
                        "Nama Obat": nama_item,
                        "P-value Awal": round(
                            hasil_awal_adf["p_value"],
                            6,
                        ),
                        "P-value Akhir": round(
                            hasil_akhir_adf["p_value"],
                            6,
                        ),
                        "Nilai d": tingkat_d,
                        "Status Akhir": (
                            "Stasioner"
                            if stasioner
                            else (
                                "Belum stasioner "
                                f"sampai d={MAX_DIFFERENCING}"
                            )
                        ),
                    }
                )

                hasil_series_path = save_final_series(
                    time_series=time_series,
                    hasil_akhir=hasil_akhir,
                    nama_item=nama_item,
                )

                print(
                    "Data deret waktu akhir: "
                    f"{hasil_series_path.resolve()}"
                )

        if not hasil_tabel:
            raise ValueError(
                "Tidak ada data obat yang berhasil diproses."
            )

        result_df = pd.DataFrame(hasil_tabel)

        csv_result_path = (
            OUTPUT_DIR
            / "03_tabel_5_8_hasil_akhir_parameter_d.csv"
        )

        result_df.to_csv(
            csv_result_path,
            index=False,
            encoding="utf-8-sig",
        )

        image_path = create_table_image(result_df)

        print_result(result_df)

        print("\nFILE BERHASIL DIBUAT")
        print(
            f"Tabel CSV : {csv_result_path.resolve()}"
        )
        print(
            f"Tabel PNG : {image_path.resolve()}"
        )

    except SQLAlchemyError as error:
        print("\nKoneksi atau kueri database gagal.")
        print(
            "Periksa host, port, username, password, "
            "nama database, dan struktur tabel."
        )
        print(f"Detail kesalahan: {error}")

    except ValueError as error:
        print(f"\nData tidak dapat diproses: {error}")

    except Exception as error:
        print("\nTerjadi kesalahan yang tidak diperkirakan.")
        print(f"Detail kesalahan: {error}")


if __name__ == "__main__":
    main()