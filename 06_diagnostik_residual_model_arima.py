from pathlib import Path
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
# KONFIGURASI DATA OBAT
# ============================================================

KODE_ITEM = "F000083"
NAMA_OBAT_DEFAULT = "Cair Tolak Angin"

GUNAKAN_FILTER_STATUS = True
STATUS_RESEP = "selesai"


# ============================================================
# KONFIGURASI MODEL ARIMA
# ============================================================

# Berdasarkan hasil ADF sebelumnya, data sudah stasioner
# tanpa differencing.
D_VALUE = 0

# Kandidat p dan q berdasarkan pemeriksaan ACF dan PACF.
P_VALUES = [0, 1, 2]
Q_VALUES = [0, 1, 2]

# Sebanyak 20% data terakhir digunakan sebagai data uji.
TEST_RATIO = 0.20

# Taraf signifikansi uji Ljung-Box.
ALPHA = 0.05


# ============================================================
# DIREKTORI HASIL
# ============================================================

OUTPUT_DIR = Path("hasil_analisis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_database_engine():
    """Membuat koneksi ke database MySQL/MariaDB."""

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
    """Mengambil tanggal awal dan akhir seluruh penjualan."""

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
        raise ValueError(
            "Rentang tanggal penjualan tidak ditemukan."
        )

    tanggal_awal = pd.to_datetime(
        result.loc[0, "tanggal_awal"]
    )

    tanggal_akhir = pd.to_datetime(
        result.loc[0, "tanggal_akhir"]
    )

    if pd.isna(tanggal_awal) or pd.isna(tanggal_akhir):
        raise ValueError(
            "Tanggal awal atau akhir tidak valid."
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
    """Membentuk deret waktu harian lengkap."""

    data = daily_sales.copy()

    data["tanggal"] = pd.to_datetime(
        data["tanggal"]
    )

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
        .reindex(seluruh_tanggal, fill_value=0)
        .rename_axis("tanggal")
        .reset_index()
    )

    time_series["jumlah_penjualan"] = (
        time_series["jumlah_penjualan"]
        .astype(float)
    )

    return time_series


def split_time_series(time_series):
    """Membagi data secara kronologis menjadi latih dan uji."""

    jumlah_data = len(time_series)

    jumlah_test = max(
        1,
        int(np.ceil(jumlah_data * TEST_RATIO)),
    )

    jumlah_train = jumlah_data - jumlah_test

    if jumlah_train < 20:
        raise ValueError(
            "Jumlah data pelatihan terlalu sedikit."
        )

    train_data = (
        time_series.iloc[:jumlah_train]
        .copy()
        .reset_index(drop=True)
    )

    test_data = (
        time_series.iloc[jumlah_train:]
        .copy()
        .reset_index(drop=True)
    )

    return train_data, test_data


def calculate_metrics(actual, predicted):
    """
    Menghitung MAE, RMSE, dan MAPE.

    MAPE hanya dihitung untuk data aktual yang lebih besar
    dari nol agar tidak terjadi pembagian dengan nol.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = float(
        np.mean(np.abs(errors))
    )

    rmse = float(
        np.sqrt(np.mean(errors ** 2))
    )

    nonzero_mask = actual != 0

    if nonzero_mask.any():
        mape = float(
            np.mean(
                np.abs(
                    (
                        actual[nonzero_mask]
                        - predicted[nonzero_mask]
                    )
                    / actual[nonzero_mask]
                )
            )
            * 100
        )
    else:
        mape = np.nan

    return mae, rmse, mape


def get_clean_residuals(fitted_model):
    """Mengambil residual setelah periode awal estimasi."""

    residuals = pd.Series(
        fitted_model.resid,
        dtype=float,
    )

    residuals = residuals.replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    burn = int(
        getattr(
            fitted_model,
            "loglikelihood_burn",
            0,
        )
    )

    if burn > 0 and len(residuals) > burn:
        residuals = residuals.iloc[burn:]

    return residuals.reset_index(drop=True)


def run_ljung_box(residuals, p_value, q_value):
    """Menjalankan uji Ljung-Box pada residual model."""

    model_df = p_value + q_value

    maksimum_lag = min(
        10,
        max(
            model_df + 1,
            len(residuals) // 5,
        ),
    )

    maksimum_lag = min(
        maksimum_lag,
        len(residuals) - 1,
    )

    if maksimum_lag <= model_df:
        raise ValueError(
            "Jumlah residual tidak mencukupi "
            "untuk uji Ljung-Box."
        )

    result = acorr_ljungbox(
        residuals,
        lags=[maksimum_lag],
        model_df=model_df,
        return_df=True,
    )

    statistik = float(
        result["lb_stat"].iloc[-1]
    )

    p_ljungbox = float(
        result["lb_pvalue"].iloc[-1]
    )

    return maksimum_lag, statistik, p_ljungbox


def evaluate_candidate_models(
    train_series,
    test_series,
):
    """Membentuk dan mengevaluasi seluruh kandidat ARIMA."""

    evaluation_rows = []
    fitted_models = {}

    nomor = 1

    trend = "c" if D_VALUE == 0 else "n"

    for p_value in P_VALUES:
        for q_value in Q_VALUES:
            order = (
                p_value,
                D_VALUE,
                q_value,
            )

            model_name = (
                f"ARIMA ({p_value},"
                f"{D_VALUE},{q_value})"
            )

            try:
                with warnings.catch_warnings(
                    record=True
                ) as captured_warnings:
                    warnings.simplefilter("always")

                    model = ARIMA(
                        train_series,
                        order=order,
                        trend=trend,
                        enforce_stationarity=True,
                        enforce_invertibility=True,
                    )

                    fitted_model = model.fit()

                convergence_info = getattr(
                    fitted_model,
                    "mle_retvals",
                    {},
                )

                converged = bool(
                    convergence_info.get(
                        "converged",
                        True,
                    )
                )

                predictions = fitted_model.forecast(
                    steps=len(test_series)
                )

                predictions = np.asarray(
                    predictions,
                    dtype=float,
                )

                mae, rmse, mape = calculate_metrics(
                    actual=test_series,
                    predicted=predictions,
                )

                residuals = get_clean_residuals(
                    fitted_model
                )

                (
                    ljungbox_lag,
                    ljungbox_stat,
                    ljungbox_pvalue,
                ) = run_ljung_box(
                    residuals=residuals,
                    p_value=p_value,
                    q_value=q_value,
                )

                residual_layak = (
                    ljungbox_pvalue > ALPHA
                )

                status_estimasi = (
                    "Berhasil dan konvergen"
                    if converged
                    else "Berhasil tetapi tidak konvergen"
                )

                evaluation_rows.append(
                    {
                        "No.": nomor,
                        "Model": model_name,
                        "Orde p": p_value,
                        "Orde d": D_VALUE,
                        "Orde q": q_value,
                        "Status Estimasi": status_estimasi,
                        "Konvergen": converged,
                        "AIC": float(fitted_model.aic),
                        "BIC": float(fitted_model.bic),
                        "MAE": mae,
                        "RMSE": rmse,
                        "MAPE": mape,
                        "Lag Ljung-Box": ljungbox_lag,
                        "Statistik Ljung-Box": (
                            ljungbox_stat
                        ),
                        "P-value Ljung-Box": (
                            ljungbox_pvalue
                        ),
                        "Residual Layak": residual_layak,
                        "Jumlah Peringatan": len(
                            captured_warnings
                        ),
                        "Pesan Kesalahan": "",
                    }
                )

                fitted_models[order] = fitted_model

            except Exception as error:
                evaluation_rows.append(
                    {
                        "No.": nomor,
                        "Model": model_name,
                        "Orde p": p_value,
                        "Orde d": D_VALUE,
                        "Orde q": q_value,
                        "Status Estimasi": "Gagal",
                        "Konvergen": False,
                        "AIC": np.nan,
                        "BIC": np.nan,
                        "MAE": np.nan,
                        "RMSE": np.nan,
                        "MAPE": np.nan,
                        "Lag Ljung-Box": np.nan,
                        "Statistik Ljung-Box": np.nan,
                        "P-value Ljung-Box": np.nan,
                        "Residual Layak": False,
                        "Jumlah Peringatan": np.nan,
                        "Pesan Kesalahan": str(error),
                    }
                )

            nomor += 1

    result_df = pd.DataFrame(
        evaluation_rows
    )

    return result_df, fitted_models


def select_best_model(result_df):
    """
    Memilih model terbaik.

    Prioritas:
    1. Berhasil dan konvergen.
    2. Residual lolos Ljung-Box.
    3. RMSE paling rendah.
    4. MAE paling rendah.
    5. AIC dan BIC lebih rendah.
    """

    valid_models = result_df[
        result_df["Konvergen"]
        & result_df["RMSE"].notna()
    ].copy()

    if valid_models.empty:
        raise ValueError(
            "Tidak terdapat kandidat model yang konvergen."
        )

    residual_passed = valid_models[
        valid_models["Residual Layak"]
    ].copy()

    if not residual_passed.empty:
        candidates = residual_passed
        selection_note = (
            "Dipilih dari model yang residualnya "
            "lolos uji Ljung-Box."
        )
    else:
        candidates = valid_models
        selection_note = (
            "Tidak ada model yang lolos Ljung-Box. "
            "Model dipilih berdasarkan kesalahan terendah."
        )

    candidates = candidates.sort_values(
        by=[
            "RMSE",
            "MAE",
            "AIC",
            "BIC",
        ],
        ascending=True,
    )

    selected_row = candidates.iloc[0].copy()

    return selected_row, selection_note


def create_residual_diagnostic(
    fitted_model,
    selected_order,
    nama_obat,
):
    """Menghasilkan grafik diagnostik residual."""

    p_value, d_value, q_value = selected_order

    output_path = (
        OUTPUT_DIR
        / (
            "06_diagnostik_residual_"
            f"arima_{p_value}_{d_value}_{q_value}.png"
        )
    )

    jumlah_observasi = int(
        fitted_model.nobs
    )

    diagnostic_lags = min(
        20,
        max(
            5,
            jumlah_observasi // 4,
        ),
    )

    diagnostic_lags = min(
        diagnostic_lags,
        jumlah_observasi - 1,
    )

    fig = fitted_model.plot_diagnostics(
        figsize=(12, 9),
        lags=diagnostic_lags,
    )

    fig.suptitle(
        (
            "Diagnostik Residual "
            f"ARIMA ({p_value},{d_value},{q_value})\n"
            f"Penjualan {nama_obat}"
        ),
        fontsize=14,
        y=1.02,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

    return output_path


def save_residual_data(
    fitted_model,
    train_data,
    selected_order,
):
    """Menyimpan residual model terpilih ke CSV."""

    p_value, d_value, q_value = selected_order

    raw_residuals = pd.Series(
        fitted_model.resid,
        dtype=float,
    ).reset_index(drop=True)

    jumlah_baris = min(
        len(train_data),
        len(raw_residuals),
    )

    residual_df = pd.DataFrame(
        {
            "tanggal": train_data[
                "tanggal"
            ].iloc[:jumlah_baris].reset_index(
                drop=True
            ),
            "nilai_aktual": train_data[
                "jumlah_penjualan"
            ].iloc[:jumlah_baris].reset_index(
                drop=True
            ),
            "residual": raw_residuals.iloc[
                :jumlah_baris
            ],
        }
    )

    output_path = (
        OUTPUT_DIR
        / (
            "06_data_residual_"
            f"arima_{p_value}_{d_value}_{q_value}.csv"
        )
    )

    residual_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    return output_path


def print_evaluation_table(result_df):
    """Menampilkan evaluasi kandidat pada terminal."""

    display_columns = [
        "Model",
        "AIC",
        "BIC",
        "MAE",
        "RMSE",
        "MAPE",
        "P-value Ljung-Box",
        "Residual Layak",
    ]

    terminal_df = result_df[
        display_columns
    ].copy()

    numeric_columns = [
        "AIC",
        "BIC",
        "MAE",
        "RMSE",
        "MAPE",
        "P-value Ljung-Box",
    ]

    for column in numeric_columns:
        terminal_df[column] = (
            terminal_df[column].round(6)
        )

    print("\n" + "=" * 130)
    print("EVALUASI KANDIDAT MODEL ARIMA")
    print("=" * 130)

    print(
        terminal_df.to_string(
            index=False
        )
    )

    print("=" * 130)


def print_selected_model(
    selected_row,
    selection_note,
    nama_obat,
):
    """Menampilkan model terpilih pada terminal."""

    print("\n" + "=" * 75)
    print("MODEL ARIMA TERPILIH")
    print("=" * 75)
    print(f"Kode obat             : {KODE_ITEM}")
    print(f"Nama obat             : {nama_obat}")
    print(f"Model terpilih        : {selected_row['Model']}")
    print(f"AIC                    : {selected_row['AIC']:.6f}")
    print(f"BIC                    : {selected_row['BIC']:.6f}")
    print(f"MAE                    : {selected_row['MAE']:.6f}")
    print(f"RMSE                   : {selected_row['RMSE']:.6f}")

    if pd.notna(selected_row["MAPE"]):
        print(
            f"MAPE                   : "
            f"{selected_row['MAPE']:.6f}%"
        )
    else:
        print("MAPE                   : Tidak dapat dihitung")

    print(
        f"P-value Ljung-Box      : "
        f"{selected_row['P-value Ljung-Box']:.6f}"
    )

    print(
        "Status residual        : "
        + (
            "Tidak terdapat autokorelasi signifikan"
            if selected_row["Residual Layak"]
            else "Masih terdapat indikasi autokorelasi"
        )
    )

    print(f"Dasar pemilihan        : {selection_note}")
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
                    f"Data penjualan kode {KODE_ITEM} "
                    "tidak ditemukan."
                )

            nama_obat = str(
                daily_sales.iloc[0]["nama_item"]
            ).strip()

            if not nama_obat:
                nama_obat = NAMA_OBAT_DEFAULT

        time_series = build_complete_time_series(
            daily_sales=daily_sales,
            tanggal_awal=tanggal_awal,
            tanggal_akhir=tanggal_akhir,
        )

        train_data, test_data = split_time_series(
            time_series
        )

        train_series = (
            train_data["jumlah_penjualan"]
            .astype(float)
            .reset_index(drop=True)
        )

        test_series = (
            test_data["jumlah_penjualan"]
            .astype(float)
            .reset_index(drop=True)
        )

        result_df, fitted_models = (
            evaluate_candidate_models(
                train_series=train_series,
                test_series=test_series,
            )
        )

        selected_row, selection_note = (
            select_best_model(result_df)
        )

        selected_order = (
            int(selected_row["Orde p"]),
            int(selected_row["Orde d"]),
            int(selected_row["Orde q"]),
        )

        selected_model = fitted_models.get(
            selected_order
        )

        if selected_model is None:
            raise ValueError(
                "Objek model terpilih tidak ditemukan."
            )

        # Membulatkan hasil untuk file CSV.
        rounded_result = result_df.copy()

        decimal_columns = [
            "AIC",
            "BIC",
            "MAE",
            "RMSE",
            "MAPE",
            "Statistik Ljung-Box",
            "P-value Ljung-Box",
        ]

        for column in decimal_columns:
            rounded_result[column] = (
                rounded_result[column].round(6)
            )

        evaluation_path = (
            OUTPUT_DIR
            / "06_evaluasi_kandidat_model_arima.csv"
        )

        rounded_result.to_csv(
            evaluation_path,
            index=False,
            encoding="utf-8-sig",
        )

        selected_summary_path = (
            OUTPUT_DIR
            / "06_ringkasan_model_arima_terpilih.csv"
        )

        selected_summary = pd.DataFrame(
            [
                {
                    "Kode Obat": KODE_ITEM,
                    "Nama Obat": nama_obat,
                    "Model Terpilih": selected_row[
                        "Model"
                    ],
                    "Orde p": selected_order[0],
                    "Orde d": selected_order[1],
                    "Orde q": selected_order[2],
                    "AIC": round(
                        selected_row["AIC"],
                        6,
                    ),
                    "BIC": round(
                        selected_row["BIC"],
                        6,
                    ),
                    "MAE": round(
                        selected_row["MAE"],
                        6,
                    ),
                    "RMSE": round(
                        selected_row["RMSE"],
                        6,
                    ),
                    "MAPE": (
                        round(
                            selected_row["MAPE"],
                            6,
                        )
                        if pd.notna(
                            selected_row["MAPE"]
                        )
                        else np.nan
                    ),
                    "P-value Ljung-Box": round(
                        selected_row[
                            "P-value Ljung-Box"
                        ],
                        6,
                    ),
                    "Residual Layak": selected_row[
                        "Residual Layak"
                    ],
                    "Dasar Pemilihan": selection_note,
                }
            ]
        )

        selected_summary.to_csv(
            selected_summary_path,
            index=False,
            encoding="utf-8-sig",
        )

        residual_path = save_residual_data(
            fitted_model=selected_model,
            train_data=train_data,
            selected_order=selected_order,
        )

        diagnostic_path = create_residual_diagnostic(
            fitted_model=selected_model,
            selected_order=selected_order,
            nama_obat=nama_obat,
        )

        print_evaluation_table(
            result_df
        )

        print_selected_model(
            selected_row=selected_row,
            selection_note=selection_note,
            nama_obat=nama_obat,
        )

        print("\nFILE BERHASIL DIBUAT")
        print(
            f"Evaluasi kandidat : "
            f"{evaluation_path.resolve()}"
        )
        print(
            f"Model terpilih    : "
            f"{selected_summary_path.resolve()}"
        )
        print(
            f"Data residual     : "
            f"{residual_path.resolve()}"
        )
        print(
            f"Grafik diagnostik : "
            f"{diagnostic_path.resolve()}"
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
        print("\nTerjadi kesalahan.")
        print(f"Detail kesalahan: {error}")


if __name__ == "__main__":
    main()