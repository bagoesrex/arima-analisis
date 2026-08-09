from pathlib import Path
import math
import warnings

import matplotlib.dates as mdates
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

# Data pengujian diambil dari bagian akhir deret waktu.
TEST_RATIO = 0.20
MIN_TEST_SIZE = 7
MIN_TRAIN_SIZE = 30

# Residual dianggap memenuhi apabila p-value Ljung-Box > 0,05.
ALPHA = 0.05
LJUNG_BOX_MAX_LAG = 10

GUNAKAN_FILTER_STATUS = True
STATUS_RESEP = "selesai"


# ============================================================
# DIREKTORI HASIL
# ============================================================

OUTPUT_DIR = Path("hasil_analisis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHART_DIR = OUTPUT_DIR / "grafik_aktual_prediksi"
CHART_DIR.mkdir(parents=True, exist_ok=True)

PREDICTION_DIR = OUTPUT_DIR / "data_aktual_prediksi"
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)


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


def split_time_series(time_series):
    """
    Membagi data secara berurutan menjadi data latih dan data uji.

    Pembagian tidak dilakukan secara acak agar urutan waktu tetap terjaga.
    """

    jumlah_data = len(time_series)

    test_size = max(
        MIN_TEST_SIZE,
        int(math.ceil(jumlah_data * TEST_RATIO)),
    )

    if jumlah_data - test_size < MIN_TRAIN_SIZE:
        test_size = jumlah_data - MIN_TRAIN_SIZE

    if test_size < 1:
        raise ValueError(
            "Jumlah observasi tidak cukup untuk pembagian data latih dan data uji."
        )

    train_df = time_series.iloc[:-test_size].copy()
    test_df = time_series.iloc[-test_size:].copy()

    return train_df, test_df


# ============================================================
# METRIK EVALUASI
# ============================================================

def calculate_mae(actual, predicted):
    """Menghitung Mean Absolute Error."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return float(np.mean(np.abs(actual - predicted)))


def calculate_rmse(actual, predicted):
    """Menghitung Root Mean Squared Error."""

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
    Menghitung MAPE hanya pada data aktual yang tidak bernilai nol.

    Nilai aktual nol dikeluarkan karena pembagian dengan nol
    tidak dapat digunakan dalam perhitungan MAPE.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    non_zero_mask = actual != 0

    if not np.any(non_zero_mask):
        return np.nan

    return float(
        np.mean(
            np.abs(
                (
                    actual[non_zero_mask]
                    - predicted[non_zero_mask]
                )
                / actual[non_zero_mask]
            )
        )
        * 100
    )


def determine_ljung_box_lag(residuals, p_value, q_value):
    """
    Menentukan lag yang aman untuk uji Ljung-Box.

    Lag harus lebih besar daripada jumlah parameter AR dan MA.
    """

    jumlah_residual = len(residuals)
    model_df = p_value + q_value

    lag = min(
        LJUNG_BOX_MAX_LAG,
        max(1, jumlah_residual // 5),
    )

    if lag <= model_df:
        lag = model_df + 1

    if lag >= jumlah_residual:
        lag = jumlah_residual - 1

    if lag <= model_df or lag < 1:
        raise ValueError(
            "Jumlah residual tidak cukup untuk uji Ljung-Box."
        )

    return lag


def calculate_ljung_box_p_value(
    residuals,
    p_value,
    q_value,
):
    """Menghitung p-value uji Ljung-Box pada residual model."""

    residuals = pd.Series(
        residuals,
        dtype=float,
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    lag = determine_ljung_box_lag(
        residuals=residuals,
        p_value=p_value,
        q_value=q_value,
    )

    result = acorr_ljungbox(
        residuals,
        lags=[lag],
        model_df=p_value + q_value,
        return_df=True,
    )

    return (
        float(result["lb_pvalue"].iloc[-1]),
        lag,
    )


# ============================================================
# EVALUASI KANDIDAT MODEL
# ============================================================

def evaluate_candidate_models(
    train_series,
    test_series,
    d_value,
):
    """
    Mengevaluasi seluruh kombinasi ARIMA(p,d,q).

    Kriteria yang dihitung:
    AIC, BIC, p-value Ljung-Box, MAE, RMSE, dan MAPE.
    """

    result_rows = []

    for p_value in range(P_MIN, P_MAX + 1):
        for q_value in range(Q_MIN, Q_MAX + 1):
            order = (p_value, d_value, q_value)

            row = {
                "p": p_value,
                "d": d_value,
                "q": q_value,
                "Model": f"ARIMA({p_value},{d_value},{q_value})",
                "AIC": np.nan,
                "BIC": np.nan,
                "P-value Ljung-Box": np.nan,
                "Lag Ljung-Box": np.nan,
                "MAE": np.nan,
                "RMSE": np.nan,
                "MAPE": np.nan,
                "Konvergen": False,
                "Residual Memenuhi": False,
                "Status": "Gagal",
                "Peringatan": "",
                "Pesan Error": "",
            }

            try:
                with warnings.catch_warnings(record=True) as captured_warnings:
                    warnings.simplefilter("always")

                    model_result = ARIMA(
                        train_series,
                        order=order,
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

                aic_value = float(model_result.aic)
                bic_value = float(model_result.bic)

                forecast_result = model_result.get_forecast(
                    steps=len(test_series)
                )

                predicted = np.asarray(
                    forecast_result.predicted_mean,
                    dtype=float,
                )

                if len(predicted) != len(test_series):
                    raise ValueError(
                        "Jumlah hasil prediksi tidak sama dengan data pengujian."
                    )

                ljung_box_p_value, ljung_box_lag = (
                    calculate_ljung_box_p_value(
                        residuals=model_result.resid,
                        p_value=p_value,
                        q_value=q_value,
                    )
                )

                mae_value = calculate_mae(
                    actual=test_series,
                    predicted=predicted,
                )

                rmse_value = calculate_rmse(
                    actual=test_series,
                    predicted=predicted,
                )

                mape_value = calculate_mape(
                    actual=test_series,
                    predicted=predicted,
                )

                finite_values = (
                    np.isfinite(aic_value)
                    and np.isfinite(bic_value)
                    and np.isfinite(mae_value)
                    and np.isfinite(rmse_value)
                )

                successful = converged and finite_values
                residual_passed = (
                    successful
                    and ljung_box_p_value > ALPHA
                )

                warning_messages = []

                for warning_item in captured_warnings:
                    message = str(warning_item.message)

                    if message not in warning_messages:
                        warning_messages.append(message)

                row.update(
                    {
                        "AIC": round(aic_value, 6),
                        "BIC": round(bic_value, 6),
                        "P-value Ljung-Box": round(
                            ljung_box_p_value,
                            6,
                        ),
                        "Lag Ljung-Box": ljung_box_lag,
                        "MAE": round(mae_value, 6),
                        "RMSE": round(rmse_value, 6),
                        "MAPE": (
                            round(mape_value, 6)
                            if np.isfinite(mape_value)
                            else np.nan
                        ),
                        "Konvergen": converged,
                        "Residual Memenuhi": residual_passed,
                        "Status": (
                            "Berhasil"
                            if successful
                            else "Tidak konvergen"
                        ),
                        "Peringatan": " | ".join(
                            warning_messages
                        ),
                        "_predicted": predicted,
                    }
                )

            except Exception as error:
                row["Pesan Error"] = str(error)

            result_rows.append(row)

    return pd.DataFrame(result_rows)


def select_best_model(evaluation_df):
    """
    Memilih model dengan urutan:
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
            "Tidak ada kandidat model yang berhasil diestimasi."
        )

    residual_passed_df = successful_df.loc[
        successful_df["Residual Memenuhi"]
    ].copy()

    if not residual_passed_df.empty:
        pool_df = residual_passed_df
        selection_note = "Residual memenuhi uji Ljung-Box"
    else:
        pool_df = successful_df
        selection_note = (
            "Fallback: tidak ada residual dengan "
            "p-value Ljung-Box > 0,05"
        )

    pool_df = pool_df.sort_values(
        by=[
            "RMSE",
            "MAE",
            "AIC",
            "BIC",
        ],
        ascending=True,
        na_position="last",
    )

    selected_row = pool_df.iloc[0].copy()
    selected_row["Catatan Pemilihan"] = selection_note

    return selected_row


# ============================================================
# PENYIMPANAN PREDIKSI DAN GRAFIK
# ============================================================

def safe_filename(name):
    """Mengubah nama obat menjadi nama file yang aman."""

    return "".join(
        character
        if character.isalnum() or character in ("-", "_")
        else "_"
        for character in name
    )


def save_prediction_data(
    test_df,
    predicted,
    nama_obat,
    model_name,
):
    """Menyimpan data aktual dan prediksi ke CSV."""

    result_df = pd.DataFrame(
        {
            "tanggal": test_df["tanggal"].reset_index(drop=True),
            "aktual": (
                test_df["jumlah_penjualan"]
                .astype(float)
                .reset_index(drop=True)
            ),
            "prediksi": np.asarray(
                predicted,
                dtype=float,
            ),
        }
    )

    result_df["selisih"] = (
        result_df["aktual"]
        - result_df["prediksi"]
    )

    file_name = safe_filename(nama_obat)

    output_path = (
        PREDICTION_DIR
        / f"06_aktual_prediksi_{file_name}_{model_name.replace(',', '_').replace('(', '_').replace(')', '')}.csv"
    )

    result_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    return output_path, result_df


def create_prediction_chart(
    prediction_df,
    nama_obat,
    model_name,
    figure_number,
):
    """Membuat grafik perbandingan aktual dan prediksi."""

    file_name = safe_filename(nama_obat)

    output_path = (
        CHART_DIR
        / f"gambar_{figure_number.replace('.', '_')}_aktual_prediksi_{file_name}.png"
    )

    fig, ax = plt.subplots(
        figsize=(12, 5.5)
    )

    ax.plot(
        prediction_df["tanggal"],
        prediction_df["aktual"],
        marker="o",
        linewidth=1.8,
        label="Aktual",
    )

    ax.plot(
        prediction_df["tanggal"],
        prediction_df["prediksi"],
        marker="o",
        linewidth=1.8,
        label="Prediksi",
    )

    ax.set_title(
        f"Perbandingan Aktual dan Prediksi {nama_obat}\n"
        f"Model {model_name}"
    )

    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah Penjualan")
    ax.grid(True, alpha=0.3)
    ax.legend()

    date_locator = mdates.AutoDateLocator(
        minticks=5,
        maxticks=10,
    )

    ax.xaxis.set_major_locator(date_locator)
    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%d-%m-%Y")
    )

    fig.autofmt_xdate()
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
# PEMBUATAN GAMBAR TABEL 5.10
# ============================================================

def create_summary_table_image(summary_df):
    """Membuat gambar Tabel 5.10."""

    output_path = (
        OUTPUT_DIR
        / "06_tabel_5_10_hasil_evaluasi_model_arima.png"
    )

    display_columns = [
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

    table_df = summary_df[display_columns].copy()

    decimal_columns = [
        "AIC",
        "BIC",
        "P-value Ljung-Box",
        "MAE",
        "RMSE",
        "MAPE",
    ]

    for column in decimal_columns:
        table_df[column] = table_df[column].apply(
            lambda value: (
                f"{value:.4f}"
                if pd.notna(value)
                else "-"
            )
        )

    table_df["MAPE"] = table_df["MAPE"].apply(
        lambda value: (
            f"{value}%"
            if value != "-"
            else value
        )
    )

    figure_height = max(
        3.0,
        1.7 + len(table_df) * 0.62,
    )

    fig, ax = plt.subplots(
        figsize=(23, figure_height)
    )

    ax.axis("off")

    table_plot = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )

    table_plot.auto_set_font_size(False)
    table_plot.set_fontsize(11)
    table_plot.scale(1, 1.8)

    row_count = len(table_df) + 1

    column_widths = {
        0: 0.04,
        1: 0.21,
        2: 0.13,
        3: 0.09,
        4: 0.09,
        5: 0.15,
        6: 0.08,
        7: 0.08,
        8: 0.09,
    }

    for column_index, width in column_widths.items():
        for row_index in range(row_count):
            table_plot[
                row_index,
                column_index
            ].set_width(width)

    for column_index in range(len(display_columns)):
        header_cell = table_plot[0, column_index]
        header_cell.set_facecolor("#2c3e50")
        header_cell.set_text_props(
            color="white",
            fontweight="bold",
        )

    for row_index in range(1, row_count):
        row_background = (
            "#f2f2f2"
            if row_index % 2 == 0
            else "white"
        )

        for column_index in range(len(display_columns)):
            table_plot[
                row_index,
                column_index
            ].set_facecolor(row_background)

    ax.set_title(
        "Tabel 5.10 Hasil Evaluasi dan Model ARIMA Terpilih",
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
    all_candidate_rows = []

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

                print("\n" + "=" * 90)
                print(
                    f"Memproses obat ke-{nomor}: "
                    f"{nama_default}"
                )
                print("=" * 90)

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

                evaluation_df = evaluate_candidate_models(
                    train_series=train_series,
                    test_series=test_series,
                    d_value=d_value,
                )

                best_row = select_best_model(
                    evaluation_df
                )

                predicted = best_row["_predicted"]

                candidate_output = evaluation_df.drop(
                    columns=["_predicted"],
                    errors="ignore",
                ).copy()

                candidate_output.insert(
                    0,
                    "Nama Obat",
                    nama_obat,
                )

                candidate_output.insert(
                    0,
                    "Kode Item",
                    kode_item,
                )

                all_candidate_rows.append(
                    candidate_output
                )

                prediction_path, prediction_df = (
                    save_prediction_data(
                        test_df=test_df,
                        predicted=predicted,
                        nama_obat=nama_obat,
                        model_name=best_row["Model"],
                    )
                )

                figure_number = f"5.{12 + nomor}"

                chart_path = create_prediction_chart(
                    prediction_df=prediction_df,
                    nama_obat=nama_obat,
                    model_name=best_row["Model"],
                    figure_number=figure_number,
                )

                summary_rows.append(
                    {
                        "No.": nomor,
                        "Nama Obat": nama_obat,
                        "Model Terpilih": best_row["Model"],
                        "AIC": float(best_row["AIC"]),
                        "BIC": float(best_row["BIC"]),
                        "P-value Ljung-Box": float(
                            best_row["P-value Ljung-Box"]
                        ),
                        "MAE": float(best_row["MAE"]),
                        "RMSE": float(best_row["RMSE"]),
                        "MAPE": (
                            float(best_row["MAPE"])
                            if pd.notna(best_row["MAPE"])
                            else np.nan
                        ),
                        "Nilai d": d_value,
                        "Jumlah Data Latih": len(train_df),
                        "Jumlah Data Uji": len(test_df),
                        "Catatan Pemilihan": best_row[
                            "Catatan Pemilihan"
                        ],
                        "File Prediksi": str(
                            prediction_path
                        ),
                        "File Grafik": str(
                            chart_path
                        ),
                    }
                )

                print(f"Nama obat           : {nama_obat}")
                print(f"Data latih          : {len(train_df)}")
                print(f"Data uji            : {len(test_df)}")
                print(f"Model terpilih      : {best_row['Model']}")
                print(
                    "P-value Ljung-Box  : "
                    f"{best_row['P-value Ljung-Box']:.6f}"
                )
                print(f"MAE                 : {best_row['MAE']:.6f}")
                print(f"RMSE                : {best_row['RMSE']:.6f}")

                if pd.notna(best_row["MAPE"]):
                    print(
                        f"MAPE                : "
                        f"{best_row['MAPE']:.6f}%"
                    )
                else:
                    print("MAPE                : Tidak tersedia")

                print(
                    f"Catatan             : "
                    f"{best_row['Catatan Pemilihan']}"
                )

        if not summary_rows:
            raise ValueError(
                "Tidak ada data obat yang berhasil dievaluasi."
            )

        summary_df = pd.DataFrame(
            summary_rows
        )

        summary_csv_path = (
            OUTPUT_DIR
            / "06_tabel_5_10_hasil_evaluasi_model_arima.csv"
        )

        summary_df.to_csv(
            summary_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        detail_df = pd.concat(
            all_candidate_rows,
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

        table_image_path = create_summary_table_image(
            summary_df
        )

        print("\n" + "=" * 130)
        print(
            "TABEL 5.10 HASIL EVALUASI "
            "DAN MODEL ARIMA TERPILIH"
        )
        print("=" * 130)

        print(
            summary_df[
                [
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
            ].to_string(index=False)
        )

        print("\nFILE BERHASIL DIBUAT")
        print(
            f"Ringkasan CSV : {summary_csv_path.resolve()}"
        )
        print(
            f"Detail CSV    : {detail_csv_path.resolve()}"
        )
        print(
            f"Gambar tabel  : {table_image_path.resolve()}"
        )
        print(
            f"Folder grafik : {CHART_DIR.resolve()}"
        )
        print(
            f"Folder data   : {PREDICTION_DIR.resolve()}"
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
