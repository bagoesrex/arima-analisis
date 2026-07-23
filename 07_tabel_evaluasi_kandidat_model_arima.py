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

# Berdasarkan hasil uji ADF sebelumnya,
# data sudah stasioner tanpa differencing.
D_VALUE = 0

P_VALUES = [0, 1, 2]
Q_VALUES = [0, 1, 2]

# Sebanyak 20% data terakhir digunakan untuk pengujian.
TEST_RATIO = 0.20

# Taraf signifikansi uji Ljung-Box.
ALPHA = 0.05

# False berarti nilai prediksi asli ARIMA digunakan.
# Ubah menjadi True jika prediksi negatif ingin dijadikan nol.
CLIP_PREDICTION_TO_ZERO = False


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
    """Mengambil tanggal awal dan akhir seluruh data penjualan."""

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
            "Tanggal awal atau tanggal akhir tidak valid."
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
    """
    Membagi data menjadi data pelatihan dan pengujian.

    Pembagian dilakukan secara kronologis.
    """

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

    MAPE hanya dihitung pada data aktual yang tidak nol
    untuk menghindari pembagian dengan nol.
    """

    actual = np.asarray(
        actual,
        dtype=float,
    )

    predicted = np.asarray(
        predicted,
        dtype=float,
    )

    if CLIP_PREDICTION_TO_ZERO:
        predicted = np.maximum(
            predicted,
            0,
        )

    error = actual - predicted

    mae = float(
        np.mean(
            np.abs(error)
        )
    )

    rmse = float(
        np.sqrt(
            np.mean(
                error ** 2
            )
        )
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

    jumlah_data_mape = int(
        nonzero_mask.sum()
    )

    return (
        mae,
        rmse,
        mape,
        jumlah_data_mape,
        predicted,
    )


def get_clean_residuals(fitted_model):
    """Mengambil residual bersih dari model."""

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


def run_ljung_box(
    residuals,
    p_value,
    q_value,
):
    """Melakukan uji Ljung-Box terhadap residual model."""

    model_df = p_value + q_value

    # Menggunakan lag maksimal 10 dengan penyesuaian
    # terhadap jumlah residual.
    lag = min(
        10,
        max(
            5,
            len(residuals) // 5,
        ),
    )

    if lag <= model_df:
        lag = model_df + 1

    lag = min(
        lag,
        len(residuals) - 1,
    )

    if lag <= model_df or lag < 1:
        raise ValueError(
            "Residual tidak mencukupi untuk uji Ljung-Box."
        )

    result = acorr_ljungbox(
        residuals,
        lags=[lag],
        model_df=model_df,
        return_df=True,
    )

    statistik = float(
        result["lb_stat"].iloc[-1]
    )

    p_ljungbox = float(
        result["lb_pvalue"].iloc[-1]
    )

    return (
        lag,
        statistik,
        p_ljungbox,
    )


def evaluate_candidate_models(
    train_series,
    test_series,
):
    """Mengevaluasi seluruh kandidat model ARIMA."""

    result_rows = []
    prediction_rows = []

    nomor = 1

    # Konstanta digunakan karena d = 0.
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

            warning_messages = []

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

                    for warning_item in captured_warnings:
                        warning_messages.append(
                            str(warning_item.message)
                        )

                mle_retvals = getattr(
                    fitted_model,
                    "mle_retvals",
                    {},
                )

                converged = bool(
                    mle_retvals.get(
                        "converged",
                        True,
                    )
                )

                forecast_result = (
                    fitted_model.get_forecast(
                        steps=len(test_series)
                    )
                )

                predicted = np.asarray(
                    forecast_result.predicted_mean,
                    dtype=float,
                )

                (
                    mae,
                    rmse,
                    mape,
                    jumlah_data_mape,
                    predicted,
                ) = calculate_metrics(
                    actual=test_series,
                    predicted=predicted,
                )

                residuals = get_clean_residuals(
                    fitted_model
                )

                (
                    lag_ljungbox,
                    statistik_ljungbox,
                    p_ljungbox,
                ) = run_ljung_box(
                    residuals=residuals,
                    p_value=p_value,
                    q_value=q_value,
                )

                residual_layak = (
                    p_ljungbox > ALPHA
                )

                if not converged:
                    keterangan_awal = (
                        "Tidak layak: tidak konvergen"
                    )
                elif not residual_layak:
                    keterangan_awal = (
                        "Tidak layak: residual berautokorelasi"
                    )
                else:
                    keterangan_awal = "Layak"

                result_rows.append(
                    {
                        "No.": nomor,
                        "Model": model_name,
                        "Orde p": p_value,
                        "Orde d": D_VALUE,
                        "Orde q": q_value,
                        "Status Estimasi": (
                            "Berhasil dan konvergen"
                            if converged
                            else "Tidak konvergen"
                        ),
                        "AIC": float(
                            fitted_model.aic
                        ),
                        "BIC": float(
                            fitted_model.bic
                        ),
                        "MAE": mae,
                        "RMSE": rmse,
                        "MAPE": mape,
                        "Jumlah Data MAPE": (
                            jumlah_data_mape
                        ),
                        "Lag Ljung-Box": (
                            lag_ljungbox
                        ),
                        "Statistik Ljung-Box": (
                            statistik_ljungbox
                        ),
                        "P-value Ljung-Box": (
                            p_ljungbox
                        ),
                        "Residual Layak": (
                            residual_layak
                        ),
                        "Konvergen": converged,
                        "Keterangan": (
                            keterangan_awal
                        ),
                        "Jumlah Peringatan": len(
                            warning_messages
                        ),
                        "Pesan Peringatan": " | ".join(
                            warning_messages
                        ),
                        "Pesan Kesalahan": "",
                    }
                )

                for indeks, nilai_prediksi in enumerate(
                    predicted
                ):
                    prediction_rows.append(
                        {
                            "Model": model_name,
                            "Urutan Data Uji": indeks + 1,
                            "Aktual": float(
                                test_series.iloc[indeks]
                            ),
                            "Prediksi": float(
                                nilai_prediksi
                            ),
                            "Error": float(
                                test_series.iloc[indeks]
                                - nilai_prediksi
                            ),
                        }
                    )

            except Exception as error:
                result_rows.append(
                    {
                        "No.": nomor,
                        "Model": model_name,
                        "Orde p": p_value,
                        "Orde d": D_VALUE,
                        "Orde q": q_value,
                        "Status Estimasi": "Gagal",
                        "AIC": np.nan,
                        "BIC": np.nan,
                        "MAE": np.nan,
                        "RMSE": np.nan,
                        "MAPE": np.nan,
                        "Jumlah Data MAPE": 0,
                        "Lag Ljung-Box": np.nan,
                        "Statistik Ljung-Box": np.nan,
                        "P-value Ljung-Box": np.nan,
                        "Residual Layak": False,
                        "Konvergen": False,
                        "Keterangan": (
                            "Tidak layak: gagal diestimasi"
                        ),
                        "Jumlah Peringatan": len(
                            warning_messages
                        ),
                        "Pesan Peringatan": " | ".join(
                            warning_messages
                        ),
                        "Pesan Kesalahan": str(error),
                    }
                )

            nomor += 1

    result_df = pd.DataFrame(
        result_rows
    )

    prediction_df = pd.DataFrame(
        prediction_rows
    )

    return result_df, prediction_df


def select_best_model(result_df):
    """
    Memilih model terbaik dengan urutan:

    1. Model konvergen.
    2. Residual lolos uji Ljung-Box.
    3. RMSE paling rendah.
    4. MAE paling rendah.
    5. AIC paling rendah.
    6. BIC paling rendah.
    """

    valid_models = result_df[
        result_df["Konvergen"]
        & result_df["Residual Layak"]
        & result_df["RMSE"].notna()
    ].copy()

    if valid_models.empty:
        valid_models = result_df[
            result_df["Konvergen"]
            & result_df["RMSE"].notna()
        ].copy()

    if valid_models.empty:
        raise ValueError(
            "Tidak terdapat model yang dapat dipilih."
        )

    valid_models = valid_models.sort_values(
        by=[
            "RMSE",
            "MAE",
            "AIC",
            "BIC",
        ],
        ascending=True,
    )

    selected_index = valid_models.index[0]

    result_df.loc[
        selected_index,
        "Keterangan",
    ] = "Terpilih"

    return (
        result_df,
        result_df.loc[selected_index].copy(),
    )


def create_evaluation_table_image(
    result_df,
    nama_obat,
):
    """Membuat tabel evaluasi kandidat menjadi gambar PNG."""

    output_path = (
        OUTPUT_DIR
        / "07_tabel_evaluasi_kandidat_model_arima.png"
    )

    display_columns = [
        "No.",
        "Model",
        "AIC",
        "BIC",
        "P-value Ljung-Box",
        "MAE",
        "RMSE",
        "MAPE",
        "Keterangan",
    ]

    table_data = result_df[
        display_columns
    ].copy()

    decimal_columns = [
        "AIC",
        "BIC",
        "P-value Ljung-Box",
        "MAE",
        "RMSE",
        "MAPE",
    ]

    for column in decimal_columns:
        table_data[column] = (
            table_data[column].apply(
                lambda value: (
                    f"{value:.4f}"
                    if pd.notna(value)
                    else "-"
                )
            )
        )

    # Menambahkan tanda persen pada MAPE.
    table_data["MAPE"] = (
        table_data["MAPE"].apply(
            lambda value: (
                f"{value}%"
                if value != "-"
                else "-"
            )
        )
    )

    jumlah_baris = len(table_data)

    tinggi_gambar = max(
        6,
        2.8 + jumlah_baris * 0.55,
    )

    fig, ax = plt.subplots(
        figsize=(18, tinggi_gambar)
    )

    ax.axis("off")

    table_plot = ax.table(
        cellText=table_data.values,
        colLabels=table_data.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[
            0.045,
            0.11,
            0.08,
            0.08,
            0.13,
            0.08,
            0.08,
            0.09,
            0.20,
        ],
    )

    table_plot.auto_set_font_size(False)
    table_plot.set_fontsize(8.5)
    table_plot.scale(1, 1.7)

    # Header dibuat tebal.
    for column_index in range(
        len(display_columns)
    ):
        table_plot[
            0,
            column_index,
        ].set_text_props(
            weight="bold"
        )

    # Model terpilih dibuat tebal.
    for row_index in range(
        1,
        len(table_data) + 1,
    ):
        if (
            table_data.iloc[
                row_index - 1
            ]["Keterangan"]
            == "Terpilih"
        ):
            for column_index in range(
                len(display_columns)
            ):
                table_plot[
                    row_index,
                    column_index,
                ].set_text_props(
                    weight="bold"
                )

    ax.set_title(
        "Tabel 5.x Evaluasi Kandidat Model ARIMA\n"
        f"Penjualan {nama_obat}",
        fontsize=14,
        pad=22,
    )

    fig.text(
        0.5,
        0.03,
        (
            "Sumber: Hasil pengolahan data "
            "Apotek KeluargaKu, 2026"
        ),
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 0.95]
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

    return output_path


def print_evaluation_result(
    result_df,
    selected_row,
    nama_obat,
    train_data,
    test_data,
):
    """Menampilkan hasil evaluasi pada terminal."""

    terminal_columns = [
        "Model",
        "AIC",
        "BIC",
        "P-value Ljung-Box",
        "MAE",
        "RMSE",
        "MAPE",
        "Keterangan",
    ]

    terminal_df = result_df[
        terminal_columns
    ].copy()

    numeric_columns = [
        "AIC",
        "BIC",
        "P-value Ljung-Box",
        "MAE",
        "RMSE",
        "MAPE",
    ]

    for column in numeric_columns:
        terminal_df[column] = (
            terminal_df[column].round(6)
        )

    print("\n" + "=" * 140)
    print("TABEL EVALUASI KANDIDAT MODEL ARIMA")
    print("=" * 140)

    print(
        terminal_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 75)
    print("MODEL TERPILIH")
    print("=" * 75)
    print(f"Kode obat         : {KODE_ITEM}")
    print(f"Nama obat         : {nama_obat}")
    print(f"Model terpilih    : {selected_row['Model']}")
    print(f"AIC               : {selected_row['AIC']:.6f}")
    print(f"BIC               : {selected_row['BIC']:.6f}")
    print(
        f"P-value Ljung-Box : "
        f"{selected_row['P-value Ljung-Box']:.6f}"
    )
    print(f"MAE               : {selected_row['MAE']:.6f}")
    print(f"RMSE              : {selected_row['RMSE']:.6f}")

    if pd.notna(selected_row["MAPE"]):
        print(
            f"MAPE              : "
            f"{selected_row['MAPE']:.6f}%"
        )
    else:
        print("MAPE              : Tidak dapat dihitung")

    print(
        "Periode pelatihan : "
        f"{train_data['tanggal'].min():%d-%m-%Y} "
        "sampai "
        f"{train_data['tanggal'].max():%d-%m-%Y}"
    )

    print(
        "Periode pengujian : "
        f"{test_data['tanggal'].min():%d-%m-%Y} "
        "sampai "
        f"{test_data['tanggal'].max():%d-%m-%Y}"
    )

    print("=" * 75)


def main():
    try:
        engine = create_database_engine()

        with engine.connect() as connection:
            connection.execute(
                text("SELECT 1")
            )

            print("Koneksi database berhasil.")
            print(f"Database: {DB_NAME}")

            tanggal_awal, tanggal_akhir = (
                get_database_date_range(
                    connection
                )
            )

            daily_sales = get_daily_sales(
                connection,
                KODE_ITEM,
            )

            if daily_sales.empty:
                raise ValueError(
                    f"Data penjualan kode "
                    f"{KODE_ITEM} tidak ditemukan."
                )

            nama_obat = str(
                daily_sales.iloc[0]["nama_item"]
            ).strip()

            if not nama_obat:
                nama_obat = NAMA_OBAT_DEFAULT

            nama_obat = nama_obat.title()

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

        result_df, prediction_df = (
            evaluate_candidate_models(
                train_series=train_series,
                test_series=test_series,
            )
        )

        result_df, selected_row = (
            select_best_model(
                result_df
            )
        )

        # Membulatkan angka untuk file CSV.
        result_csv = result_df.copy()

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
            result_csv[column] = (
                result_csv[column].round(6)
            )

        evaluation_csv_path = (
            OUTPUT_DIR
            / "07_tabel_evaluasi_kandidat_model_arima.csv"
        )

        result_csv.to_csv(
            evaluation_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        prediction_csv_path = (
            OUTPUT_DIR
            / "07_prediksi_seluruh_kandidat_arima.csv"
        )

        prediction_df.to_csv(
            prediction_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        selected_csv_path = (
            OUTPUT_DIR
            / "07_model_arima_terpilih.csv"
        )

        pd.DataFrame(
            [
                selected_row
            ]
        ).to_csv(
            selected_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        image_path = (
            create_evaluation_table_image(
                result_df=result_df,
                nama_obat=nama_obat,
            )
        )

        print_evaluation_result(
            result_df=result_df,
            selected_row=selected_row,
            nama_obat=nama_obat,
            train_data=train_data,
            test_data=test_data,
        )

        print("\nFILE BERHASIL DIBUAT")
        print(
            f"Tabel evaluasi CSV : "
            f"{evaluation_csv_path.resolve()}"
        )
        print(
            f"Tabel evaluasi PNG : "
            f"{image_path.resolve()}"
        )
        print(
            f"Prediksi kandidat  : "
            f"{prediction_csv_path.resolve()}"
        )
        print(
            f"Model terpilih     : "
            f"{selected_csv_path.resolve()}"
        )

    except SQLAlchemyError as error:
        print("\nKoneksi atau kueri database gagal.")
        print(
            "Periksa konfigurasi database, "
            "nama tabel, dan nama kolom."
        )
        print(f"Detail kesalahan: {error}")

    except ValueError as error:
        print(f"\nData tidak dapat diproses: {error}")

    except Exception as error:
        print("\nTerjadi kesalahan.")
        print(f"Detail kesalahan: {error}")


if __name__ == "__main__":
    main()