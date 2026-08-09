from pathlib import Path
import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import URL, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from statsmodels.stats.diagnostic import acorr_ljungbox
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
# DAFTAR 10 OBAT DAN NILAI d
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

# Pembagian data berdasarkan urutan waktu.
TEST_RATIO = 0.20
MIN_TEST_SIZE = 7
MIN_TRAIN_SIZE = 30

# Batas signifikansi residual.
ALPHA = 0.05
MAX_LJUNG_BOX_LAG = 10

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


# ============================================================
# PENGAMBILAN DATA
# ============================================================

def get_database_date_range(connection):
    """Mengambil periode awal dan akhir transaksi selesai."""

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


def split_time_series(time_series):
    """Membagi data menjadi data latih dan data uji secara berurutan."""

    jumlah_data = len(time_series)

    test_size = max(
        MIN_TEST_SIZE,
        int(math.ceil(jumlah_data * TEST_RATIO)),
    )

    if jumlah_data - test_size < MIN_TRAIN_SIZE:
        test_size = jumlah_data - MIN_TRAIN_SIZE

    if test_size < 1:
        raise ValueError(
            "Jumlah data tidak cukup untuk pembagian data latih dan data uji."
        )

    train_df = time_series.iloc[:-test_size].copy()
    test_df = time_series.iloc[-test_size:].copy()

    return train_df, test_df


# ============================================================
# METRIK EVALUASI
# ============================================================

def calculate_mae(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return float(
        np.mean(
            np.abs(actual - predicted)
        )
    )


def calculate_rmse(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return float(
        np.sqrt(
            np.mean(
                np.square(actual - predicted)
            )
        )
    )


def calculate_mape(actual, predicted):
    """
    Menghitung MAPE hanya pada aktual yang tidak bernilai nol.

    Nilai aktual nol tidak digunakan karena menyebabkan
    pembagian dengan nol.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid_mask = actual != 0

    if not np.any(valid_mask):
        return np.nan

    return float(
        np.mean(
            np.abs(
                (
                    actual[valid_mask]
                    - predicted[valid_mask]
                )
                / actual[valid_mask]
            )
        )
        * 100
    )


def calculate_ljung_box_p_value(
    residuals,
    p_value,
    q_value,
):
    """Menghitung p-value Ljung-Box pada residual model."""

    residuals = pd.Series(
        residuals,
        dtype=float,
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    model_df = p_value + q_value
    jumlah_residual = len(residuals)

    lag = min(
        MAX_LJUNG_BOX_LAG,
        max(model_df + 1, jumlah_residual // 5),
    )

    if lag >= jumlah_residual:
        lag = jumlah_residual - 1

    if lag <= model_df or lag < 1:
        raise ValueError(
            "Jumlah residual tidak cukup untuk uji Ljung-Box."
        )

    result = acorr_ljungbox(
        residuals,
        lags=[lag],
        model_df=model_df,
        return_df=True,
    )

    p_value_ljung_box = float(
        result["lb_pvalue"].iloc[-1]
    )

    return p_value_ljung_box


# ============================================================
# EVALUASI KANDIDAT MODEL
# ============================================================

def evaluate_candidates(
    train_series,
    test_series,
    d_value,
):
    """Mengevaluasi sembilan kombinasi ARIMA untuk satu obat."""

    evaluation_rows = []

    for p_value in range(P_MIN, P_MAX + 1):
        for q_value in range(Q_MIN, Q_MAX + 1):
            model_name = (
                f"ARIMA({p_value},{d_value},{q_value})"
            )

            row = {
                "Model": model_name,
                "p": p_value,
                "d": d_value,
                "q": q_value,
                "AIC": np.nan,
                "BIC": np.nan,
                "P-value Ljung-Box": np.nan,
                "MAE": np.nan,
                "RMSE": np.nan,
                "MAPE": np.nan,
                "Konvergen": False,
                "Residual Memenuhi": False,
                "Status": "Gagal",
                "Pesan Error": "",
            }

            try:
                with warnings.catch_warnings(record=True):
                    warnings.simplefilter("ignore")

                    model_result = ARIMA(
                        train_series,
                        order=(p_value, d_value, q_value),
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit()

                mle_retvals = getattr(
                    model_result,
                    "mle_retvals",
                    {},
                )

                converged = bool(
                    mle_retvals.get("converged", True)
                )

                prediction = np.asarray(
                    model_result.get_forecast(
                        steps=len(test_series)
                    ).predicted_mean,
                    dtype=float,
                )

                if len(prediction) != len(test_series):
                    raise ValueError(
                        "Jumlah prediksi tidak sesuai dengan data uji."
                    )

                aic_value = float(model_result.aic)
                bic_value = float(model_result.bic)

                ljung_box_p_value = (
                    calculate_ljung_box_p_value(
                        residuals=model_result.resid,
                        p_value=p_value,
                        q_value=q_value,
                    )
                )

                mae_value = calculate_mae(
                    actual=test_series,
                    predicted=prediction,
                )

                rmse_value = calculate_rmse(
                    actual=test_series,
                    predicted=prediction,
                )

                mape_value = calculate_mape(
                    actual=test_series,
                    predicted=prediction,
                )

                nilai_valid = (
                    converged
                    and np.isfinite(aic_value)
                    and np.isfinite(bic_value)
                    and np.isfinite(mae_value)
                    and np.isfinite(rmse_value)
                )

                row.update(
                    {
                        "AIC": round(aic_value, 6),
                        "BIC": round(bic_value, 6),
                        "P-value Ljung-Box": round(
                            ljung_box_p_value,
                            6,
                        ),
                        "MAE": round(mae_value, 6),
                        "RMSE": round(rmse_value, 6),
                        "MAPE": (
                            round(mape_value, 6)
                            if np.isfinite(mape_value)
                            else np.nan
                        ),
                        "Konvergen": converged,
                        "Residual Memenuhi": (
                            ljung_box_p_value > ALPHA
                        ),
                        "Status": (
                            "Berhasil"
                            if nilai_valid
                            else "Tidak konvergen"
                        ),
                    }
                )

            except Exception as error:
                row["Pesan Error"] = str(error)

            evaluation_rows.append(row)

    return pd.DataFrame(evaluation_rows)


def select_best_model(evaluation_df):
    """
    Memilih model berdasarkan urutan:
    1. berhasil dan konvergen;
    2. p-value Ljung-Box > 0,05;
    3. RMSE terendah;
    4. MAE terendah;
    5. AIC terendah;
    6. BIC terendah.
    """

    successful_df = evaluation_df.loc[
        evaluation_df["Status"] == "Berhasil"
    ].copy()

    if successful_df.empty:
        raise ValueError(
            "Tidak ada kandidat ARIMA yang berhasil."
        )

    residual_passed_df = successful_df.loc[
        successful_df["Residual Memenuhi"]
    ].copy()

    # Apabila tidak ada model yang lolos Ljung-Box,
    # gunakan seluruh model berhasil sebagai fallback.
    if residual_passed_df.empty:
        candidate_pool = successful_df
    else:
        candidate_pool = residual_passed_df

    candidate_pool = candidate_pool.sort_values(
        by=[
            "RMSE",
            "MAE",
            "AIC",
            "BIC",
        ],
        ascending=True,
        na_position="last",
    )

    return candidate_pool.iloc[0]


# ============================================================
# PEMBUATAN GAMBAR TABEL 5.10
# ============================================================

def create_table_image(result_df):
    """
    Membuat gambar Tabel 5.10 dalam format PNG.

    Ukuran tabel diperbesar agar lebih jelas, ruang kosong dikurangi,
    dan lebar kolom Nama Obat dibuat lebih proporsional.
    """

    output_path = (
        OUTPUT_DIR
        / "06_tabel_5_10_hasil_evaluasi_model_arima.png"
    )

    kolom_tampilan = [
        "No.",
        "Nama Obat",
        "Model Terpilih",
        "AIC",
        "BIC",
        "P-value Ljung-Box",
        "MAE",
        "RMSE",
        "MAPE",
    ]

    tabel = result_df[kolom_tampilan].copy()

    # Format angka menjadi empat angka di belakang koma.
    for column in [
        "AIC",
        "BIC",
        "P-value Ljung-Box",
        "MAE",
        "RMSE",
    ]:
        tabel[column] = tabel[column].apply(
            lambda value: (
                f"{value:.4f}"
                if pd.notna(value)
                else "-"
            )
        )

    tabel["MAPE"] = tabel["MAPE"].apply(
        lambda value: (
            f"{value:.4f}%"
            if pd.notna(value)
            else "-"
        )
    )

    # Tinggi dibuat proporsional terhadap jumlah baris.
    tinggi_gambar = max(
        6.8,
        2.2 + len(tabel) * 0.50,
    )

    fig = plt.figure(
        figsize=(24, tinggi_gambar),
        facecolor="white",
    )

    # Posisi axes dibuat memenuhi sebagian besar gambar
    # agar tidak menghasilkan ruang kosong yang terlalu besar.
    ax = fig.add_axes([
        0.015,  # kiri
        0.055,  # bawah
        0.970,  # lebar
        0.810,  # tinggi
    ])

    ax.axis("off")

    table_plot = ax.table(
        cellText=tabel.values,
        colLabels=tabel.columns,
        cellLoc="center",
        colLoc="center",
        bbox=[0, 0, 1, 1],
    )

    table_plot.auto_set_font_size(False)
    table_plot.set_fontsize(16)

    jumlah_baris = len(tabel) + 1

    # Total lebar kolom = 1.00.
    # Kolom Nama Obat diperkecil agar tidak mendominasi tabel.
    lebar_kolom = {
        0: 0.045,  # No.
        1: 0.180,  # Nama Obat
        2: 0.140,  # Model Terpilih
        3: 0.095,  # AIC
        4: 0.095,  # BIC
        5: 0.165,  # P-value Ljung-Box
        6: 0.090,  # MAE
        7: 0.090,  # RMSE
        8: 0.100,  # MAPE
    }

    for index_kolom, lebar in lebar_kolom.items():
        for index_baris in range(jumlah_baris):
            cell = table_plot[
                index_baris,
                index_kolom
            ]
            cell.set_width(lebar)
            cell.set_edgecolor("black")
            cell.set_linewidth(0.9)

    # Header dibuat lebih tegas.
    for index_kolom in range(len(kolom_tampilan)):
        header_cell = table_plot[0, index_kolom]
        header_cell.set_facecolor("#2c3e50")
        header_cell.set_text_props(
            color="white",
            fontweight="bold",
            fontsize=17,
        )

    # Warna baris selang-seling dan ukuran font isi.
    for index_baris in range(1, jumlah_baris):
        warna_baris = (
            "#f2f2f2"
            if index_baris % 2 == 0
            else "white"
        )

        for index_kolom in range(len(kolom_tampilan)):
            cell = table_plot[
                index_baris,
                index_kolom
            ]
            cell.set_facecolor(warna_baris)
            cell.set_text_props(
                color="black",
                fontsize=17,
            )

    fig.suptitle(
        "Tabel 5.10 Hasil Evaluasi dan Model ARIMA Terpilih",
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
    hasil_ringkasan = []
    seluruh_detail = []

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

                print("\n" + "=" * 85)
                print(
                    f"Memproses obat ke-{nomor}: "
                    f"{nama_default}"
                )
                print("=" * 85)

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

                train_df, test_df = split_time_series(
                    time_series
                )

                train_series = (
                    train_df["jumlah_penjualan"]
                    .astype(float)
                    .reset_index(drop=True)
                )

                test_series = (
                    test_df["jumlah_penjualan"]
                    .astype(float)
                    .reset_index(drop=True)
                )

                evaluation_df = evaluate_candidates(
                    train_series=train_series,
                    test_series=test_series,
                    d_value=d_value,
                )

                best_model = select_best_model(
                    evaluation_df
                )

                detail_df = evaluation_df.copy()
                detail_df.insert(
                    0,
                    "Nama Obat",
                    nama_obat,
                )
                detail_df.insert(
                    0,
                    "Kode Item",
                    kode_item,
                )

                seluruh_detail.append(detail_df)

                hasil_ringkasan.append(
                    {
                        "No.": nomor,
                        "Nama Obat": nama_obat,
                        "Model Terpilih": best_model["Model"],
                        "AIC": float(best_model["AIC"]),
                        "BIC": float(best_model["BIC"]),
                        "P-value Ljung-Box": float(
                            best_model["P-value Ljung-Box"]
                        ),
                        "MAE": float(best_model["MAE"]),
                        "RMSE": float(best_model["RMSE"]),
                        "MAPE": (
                            float(best_model["MAPE"])
                            if pd.notna(best_model["MAPE"])
                            else np.nan
                        ),
                    }
                )

                print(f"Nama obat          : {nama_obat}")
                print(f"Model terpilih     : {best_model['Model']}")
                print(f"AIC                : {best_model['AIC']:.6f}")
                print(f"BIC                : {best_model['BIC']:.6f}")
                print(
                    "P-value Ljung-Box : "
                    f"{best_model['P-value Ljung-Box']:.6f}"
                )
                print(f"MAE                : {best_model['MAE']:.6f}")
                print(f"RMSE               : {best_model['RMSE']:.6f}")

                if pd.notna(best_model["MAPE"]):
                    print(
                        f"MAPE               : "
                        f"{best_model['MAPE']:.6f}%"
                    )
                else:
                    print("MAPE               : Tidak tersedia")

        if not hasil_ringkasan:
            raise ValueError(
                "Tidak ada data obat yang berhasil dievaluasi."
            )

        result_df = pd.DataFrame(
            hasil_ringkasan
        )

        csv_path = (
            OUTPUT_DIR
            / "06_tabel_5_10_hasil_evaluasi_model_arima.csv"
        )

        result_df.to_csv(
            csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        detail_df = pd.concat(
            seluruh_detail,
            ignore_index=True,
        )

        detail_csv_path = (
            OUTPUT_DIR
            / "06_detail_evaluasi_seluruh_kandidat_arima.csv"
        )

        detail_df.to_csv(
            detail_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        image_path = create_table_image(
            result_df
        )

        print("\n" + "=" * 170)
        print(
            "TABEL 5.10 HASIL EVALUASI "
            "DAN MODEL ARIMA TERPILIH"
        )
        print("=" * 170)

        print(
            result_df.to_string(
                index=False
            )
        )

        print("\nFILE BERHASIL DIBUAT")
        print(f"Tabel CSV   : {csv_path.resolve()}")
        print(f"Detail CSV  : {detail_csv_path.resolve()}")
        print(f"Tabel PNG   : {image_path.resolve()}")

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
