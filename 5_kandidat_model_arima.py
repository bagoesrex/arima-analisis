from pathlib import Path
import warnings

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
# KONFIGURASI OBAT DAN PARAMETER d
# ============================================================

# Nilai d mengikuti hasil pengujian stasioneritas pada Tabel 5.8.
OBAT_CONFIG = [
    {"kode_item": "F000714", "nama_default": "ciprofloxacin hcl 500", "d": 0},
    {"kode_item": "F000888", "nama_default": "Grantusif", "d": 0},
    {"kode_item": "F000725", "nama_default": "dexametason 0,5", "d": 0},
    {"kode_item": "F000671", "nama_default": "amoxilin 500", "d": 1},
    {"kode_item": "F000675", "nama_default": "asmef 500", "d": 0},
    {"kode_item": "F000900", "nama_default": "paracetamol tab", "d": 1},
    {"kode_item": "F000866", "nama_default": "simvastatin 20", "d": 0},
    {"kode_item": "F000083", "nama_default": "cair tolak angin", "d": 0},
    {"kode_item": "F000668", "nama_default": "amlo 10", "d": 0},
    {"kode_item": "F000841", "nama_default": "piroxicam 20", "d": 0},
]

P_MIN = 0
P_MAX = 2
Q_MIN = 0
Q_MAX = 2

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

def get_database_date_range(connection):
    """Mengambil tanggal awal dan akhir transaksi selesai."""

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

    Tanggal tanpa transaksi diisi dengan nilai nol.
    """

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


# ============================================================
# PEMBENTUKAN KANDIDAT MODEL
# ============================================================

def fit_candidate_models(series, d_value):
    """
    Membentuk seluruh kombinasi ARIMA(p,d,q).

    Kandidat dinyatakan berhasil apabila:
    1. proses fit selesai;
    2. model mencapai konvergensi;
    3. nilai AIC dan BIC berupa angka yang valid.
    """

    candidate_rows = []

    for p_value in range(P_MIN, P_MAX + 1):
        for q_value in range(Q_MIN, Q_MAX + 1):
            order = (p_value, d_value, q_value)

            row = {
                "p": p_value,
                "d": d_value,
                "q": q_value,
                "Model": f"ARIMA({p_value},{d_value},{q_value})",
                "AIC": None,
                "BIC": None,
                "Konvergen": False,
                "Status": "Gagal",
                "Peringatan": "",
                "Pesan Error": "",
            }

            try:
                with warnings.catch_warnings(record=True) as captured_warnings:
                    warnings.simplefilter("always")

                    model_result = ARIMA(
                        series,
                        order=order,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit()

                mle_retvals = getattr(model_result, "mle_retvals", {})
                converged = bool(mle_retvals.get("converged", True))

                aic_value = float(model_result.aic)
                bic_value = float(model_result.bic)

                finite_information_criteria = (
                    np.isfinite(aic_value)
                    and np.isfinite(bic_value)
                )

                successful = converged and finite_information_criteria

                warning_messages = []
                for warning_item in captured_warnings:
                    message = str(warning_item.message)
                    if message not in warning_messages:
                        warning_messages.append(message)

                row.update(
                    {
                        "AIC": round(aic_value, 6),
                        "BIC": round(bic_value, 6),
                        "Konvergen": converged,
                        "Status": (
                            "Berhasil"
                            if successful
                            else "Tidak konvergen"
                        ),
                        "Peringatan": " | ".join(warning_messages),
                    }
                )

            except Exception as error:
                row["Pesan Error"] = str(error)

            candidate_rows.append(row)

    return pd.DataFrame(candidate_rows)


# ============================================================
# PEMBUATAN GAMBAR TABEL
# ============================================================

def create_table_image(result_df):
    """Membuat gambar Tabel 5.9."""

    output_path = (
        OUTPUT_DIR
        / "05_tabel_5_9_ringkasan_kandidat_model_arima.png"
    )

    kolom_tampilan = [
        "No.",
        "Nama Obat",
        "Nilai d",
        "Rentang p",
        "Rentang q",
        "Jumlah Kandidat",
        "Kandidat Berhasil",
    ]

    tabel = result_df[kolom_tampilan].copy()

    tinggi_gambar = max(
        2.5,
        1.5 + (len(tabel) * 0.55),
    )

    fig, ax = plt.subplots(
        figsize=(16, tinggi_gambar)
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
    table_plot.set_fontsize(13)
    table_plot.scale(1, 1.8)

    jumlah_baris = len(tabel) + 1

    lebar_kolom = {
        0: 0.05,
        1: 0.29,
        2: 0.09,
        3: 0.11,
        4: 0.11,
        5: 0.16,
        6: 0.18,
    }

    for index_kolom, lebar in lebar_kolom.items():
        for index_baris in range(jumlah_baris):
            table_plot[
                index_baris,
                index_kolom
            ].set_width(lebar)

    for index_kolom in range(len(kolom_tampilan)):
        header_cell = table_plot[0, index_kolom]
        header_cell.set_facecolor("#2c3e50")
        header_cell.set_text_props(
            color="white",
            fontweight="bold",
        )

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
        "Tabel 5.9 Ringkasan Pembentukan Kandidat Model ARIMA",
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
# PROGRAM UTAMA
# ============================================================

def main():
    summary_rows = []
    all_candidate_results = []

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

            for nomor, config in enumerate(
                OBAT_CONFIG,
                start=1,
            ):
                kode_item = config["kode_item"]
                nama_default = config["nama_default"]
                d_value = int(config["d"])

                print("\n" + "=" * 80)
                print(
                    f"Memproses obat ke-{nomor}: "
                    f"{nama_default}"
                )
                print("=" * 80)

                daily_sales = get_daily_sales(
                    connection,
                    kode_item,
                )

                if daily_sales.empty:
                    print(
                        f"Data {kode_item} tidak ditemukan. "
                        "Obat dilewati."
                    )
                    continue

                nama_obat = str(
                    daily_sales.iloc[0]["nama_item"]
                ).strip()

                if not nama_obat:
                    nama_obat = nama_default

                time_series = build_complete_time_series(
                    daily_sales=daily_sales,
                    tanggal_awal=tanggal_awal,
                    tanggal_akhir=tanggal_akhir,
                )

                series = (
                    time_series["jumlah_penjualan"]
                    .astype(float)
                    .reset_index(drop=True)
                )

                candidate_df = fit_candidate_models(
                    series=series,
                    d_value=d_value,
                )

                jumlah_kandidat = len(candidate_df)
                kandidat_berhasil = int(
                    (candidate_df["Status"] == "Berhasil").sum()
                )

                candidate_df.insert(0, "Nama Obat", nama_obat)
                candidate_df.insert(0, "Kode Item", kode_item)

                all_candidate_results.append(candidate_df)

                summary_rows.append(
                    {
                        "No.": nomor,
                        "Nama Obat": nama_obat,
                        "Nilai d": d_value,
                        "Rentang p": f"{P_MIN}\u2013{P_MAX}",
                        "Rentang q": f"{Q_MIN}\u2013{Q_MAX}",
                        "Jumlah Kandidat": jumlah_kandidat,
                        "Kandidat Berhasil": kandidat_berhasil,
                    }
                )

                print(f"Nama obat          : {nama_obat}")
                print(f"Nilai d            : {d_value}")
                print(f"Jumlah kandidat    : {jumlah_kandidat}")
                print(f"Kandidat berhasil  : {kandidat_berhasil}")

                print(
                    candidate_df[
                        [
                            "Model",
                            "AIC",
                            "BIC",
                            "Konvergen",
                            "Status",
                        ]
                    ].to_string(index=False)
                )

        if not summary_rows:
            raise ValueError(
                "Tidak ada data obat yang berhasil diproses."
            )

        summary_df = pd.DataFrame(summary_rows)

        summary_csv_path = (
            OUTPUT_DIR
            / "05_tabel_5_9_ringkasan_kandidat_model_arima.csv"
        )

        summary_df.to_csv(
            summary_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        detail_df = pd.concat(
            all_candidate_results,
            ignore_index=True,
        )

        detail_csv_path = (
            OUTPUT_DIR
            / "05_detail_90_kandidat_model_arima.csv"
        )

        detail_df.to_csv(
            detail_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        image_path = create_table_image(summary_df)

        print("\n" + "=" * 110)
        print(
            "TABEL 5.9 RINGKASAN PEMBENTUKAN "
            "KANDIDAT MODEL ARIMA"
        )
        print("=" * 110)

        print(
            summary_df.to_string(index=False)
        )

        print("\nFILE BERHASIL DIBUAT")
        print(
            f"Ringkasan CSV : {summary_csv_path.resolve()}"
        )
        print(
            f"Detail CSV    : {detail_csv_path.resolve()}"
        )
        print(
            f"Gambar tabel  : {image_path.resolve()}"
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
