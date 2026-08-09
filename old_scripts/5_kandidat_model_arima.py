from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import URL, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from statsmodels.tsa.arima.model import ARIMA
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
# KONFIGURASI OBAT
# ============================================================

KODE_ITEM = "F000083"
NAMA_OBAT_DEFAULT = "Cair Tolak Angin"

GUNAKAN_FILTER_STATUS = True
STATUS_RESEP = "selesai"


# ============================================================
# KONFIGURASI ARIMA
# ============================================================

# Nilai p mengacu pada pola grafik PACF.
P_VALUES = [0, 1, 2]

# Nilai q mengacu pada pola grafik ACF.
Q_VALUES = [0, 1, 2]

ALPHA = 0.05
MAX_DIFFERENCING = 2

# Sebanyak 20% data terakhir digunakan sebagai data pengujian.
TEST_RATIO = 0.20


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
    """Mengambil total penjualan harian obat terpilih."""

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

    Tanggal tanpa penjualan diisi dengan nilai nol.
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
        .reindex(seluruh_tanggal, fill_value=0)
        .rename_axis("tanggal")
        .reset_index()
    )

    time_series["jumlah_penjualan"] = (
        time_series["jumlah_penjualan"]
        .astype(float)
    )

    return time_series


def run_adf_test(series):
    """Melakukan uji Augmented Dickey-Fuller."""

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
            "Data memiliki nilai konstan sehingga "
            "uji ADF tidak dapat dilakukan."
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
        "nilai_kritis_5": float(result[4]["5%"]),
    }


def determine_d_value(series):
    """
    Menentukan nilai d berdasarkan uji ADF.

    Differencing dilakukan sampai data stasioner atau
    mencapai batas MAX_DIFFERENCING.
    """

    current_series = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    history = []

    for d_value in range(MAX_DIFFERENCING + 1):
        adf_result = run_adf_test(current_series)

        stationary = adf_result["p_value"] < ALPHA

        history.append(
            {
                "d": d_value,
                "statistik_adf": adf_result[
                    "statistik_adf"
                ],
                "p_value": adf_result["p_value"],
                "nilai_kritis_5": adf_result[
                    "nilai_kritis_5"
                ],
                "stasioner": stationary,
            }
        )

        if stationary:
            return d_value, adf_result, history

        if d_value < MAX_DIFFERENCING:
            current_series = (
                current_series.diff().dropna()
            )

    return MAX_DIFFERENCING, adf_result, history


def split_time_series(time_series):
    """
    Membagi data menjadi data pelatihan dan pengujian.

    Pembagian dilakukan berdasarkan urutan waktu,
    bukan secara acak.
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


def fit_candidate_models(
    train_series,
    d_value,
):
    """Membentuk seluruh kandidat model ARIMA."""

    results = []
    nomor = 1

    # Konstanta digunakan apabila d = 0.
    # Untuk d > 0, model tidak menggunakan konstanta.
    trend = "c" if d_value == 0 else "n"

    for p_value in P_VALUES:
        for q_value in Q_VALUES:
            order = (
                p_value,
                d_value,
                q_value,
            )

            model_name = (
                f"ARIMA ({p_value},"
                f"{d_value},{q_value})"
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

                mle_result = getattr(
                    fitted_model,
                    "mle_retvals",
                    {},
                )

                converged = bool(
                    mle_result.get(
                        "converged",
                        True,
                    )
                )

                if converged:
                    status = "Berhasil dan konvergen"
                else:
                    status = (
                        "Berhasil tetapi tidak konvergen"
                    )

                results.append(
                    {
                        "No.": nomor,
                        "Kandidat Model": model_name,
                        "Orde p": p_value,
                        "Orde d": d_value,
                        "Orde q": q_value,
                        "Status Estimasi": status,
                        "AIC": float(
                            fitted_model.aic
                        ),
                        "BIC": float(
                            fitted_model.bic
                        ),
                        "Log Likelihood": float(
                            fitted_model.llf
                        ),
                        "Jumlah Parameter": int(
                            len(fitted_model.params)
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

            except Exception as error:
                results.append(
                    {
                        "No.": nomor,
                        "Kandidat Model": model_name,
                        "Orde p": p_value,
                        "Orde d": d_value,
                        "Orde q": q_value,
                        "Status Estimasi": "Gagal",
                        "AIC": np.nan,
                        "BIC": np.nan,
                        "Log Likelihood": np.nan,
                        "Jumlah Parameter": np.nan,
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

    return pd.DataFrame(results)


def create_candidate_table_image(
    result_df,
    nama_obat,
):
    """Menyimpan tabel kandidat model sebagai gambar PNG."""

    output_path = (
        OUTPUT_DIR
        / "05_tabel_kandidat_model_arima.png"
    )

    display_columns = [
        "No.",
        "Kandidat Model",
        "Orde p",
        "Orde d",
        "Orde q",
        "Status Estimasi",
    ]

    table_data = result_df[
        display_columns
    ].copy()

    image_height = max(
        4,
        2.2 + len(table_data) * 0.55,
    )

    fig, ax = plt.subplots(
        figsize=(12, image_height)
    )

    ax.axis("off")

    table_plot = ax.table(
        cellText=table_data.values,
        colLabels=table_data.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[
            0.07,
            0.22,
            0.10,
            0.10,
            0.10,
            0.31,
        ],
    )

    table_plot.auto_set_font_size(False)
    table_plot.set_fontsize(9)
    table_plot.scale(1, 1.6)

    for column_index in range(
        len(display_columns)
    ):
        table_plot[
            0,
            column_index,
        ].set_text_props(weight="bold")

    ax.set_title(
        "Tabel 5.x Kandidat Model ARIMA\n"
        f"Penjualan {nama_obat}",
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


def print_summary(
    result_df,
    nama_obat,
    d_value,
    train_data,
    test_data,
):
    """Menampilkan hasil kandidat model pada terminal."""

    print("\n" + "=" * 100)
    print("KANDIDAT MODEL ARIMA")
    print("=" * 100)
    print(f"Kode obat          : {KODE_ITEM}")
    print(f"Nama obat          : {nama_obat}")
    print(f"Nilai differencing : d = {d_value}")
    print(f"Jumlah data latih  : {len(train_data)}")
    print(f"Jumlah data uji    : {len(test_data)}")

    print(
        "Periode data latih : "
        f"{train_data['tanggal'].min():%d-%m-%Y} "
        "sampai "
        f"{train_data['tanggal'].max():%d-%m-%Y}"
    )

    print(
        "Periode data uji   : "
        f"{test_data['tanggal'].min():%d-%m-%Y} "
        "sampai "
        f"{test_data['tanggal'].max():%d-%m-%Y}"
    )

    print("\nTABEL KANDIDAT MODEL")

    print(
        result_df[
            [
                "No.",
                "Kandidat Model",
                "Orde p",
                "Orde d",
                "Orde q",
                "Status Estimasi",
            ]
        ].to_string(index=False)
    )

    jumlah_berhasil = int(
        result_df[
            "Status Estimasi"
        ].str.startswith("Berhasil").sum()
    )

    jumlah_konvergen = int(
        (
            result_df["Status Estimasi"]
            == "Berhasil dan konvergen"
        ).sum()
    )

    jumlah_gagal = int(
        (
            result_df["Status Estimasi"]
            == "Gagal"
        ).sum()
    )

    print("\nRINGKASAN")
    print(
        f"Jumlah kandidat     : {len(result_df)}"
    )
    print(
        f"Berhasil diestimasi : {jumlah_berhasil}"
    )
    print(
        f"Berhasil konvergen  : {jumlah_konvergen}"
    )
    print(
        f"Gagal diestimasi    : {jumlah_gagal}"
    )
    print("=" * 100)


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

        d_value, adf_result, adf_history = (
            determine_d_value(
                time_series["jumlah_penjualan"]
            )
        )

        train_data, test_data = split_time_series(
            time_series
        )

        train_series = (
            train_data["jumlah_penjualan"]
            .astype(float)
        )

        result_df = fit_candidate_models(
            train_series=train_series,
            d_value=d_value,
        )

        # Membulatkan nilai untuk file hasil.
        result_df["AIC"] = result_df[
            "AIC"
        ].round(6)

        result_df["BIC"] = result_df[
            "BIC"
        ].round(6)

        result_df["Log Likelihood"] = result_df[
            "Log Likelihood"
        ].round(6)

        # Menyimpan seluruh deret waktu.
        time_series_path = (
            OUTPUT_DIR
            / f"05_data_time_series_{KODE_ITEM}.csv"
        )

        time_series.to_csv(
            time_series_path,
            index=False,
            encoding="utf-8-sig",
        )

        # Menyimpan data pelatihan.
        train_path = (
            OUTPUT_DIR
            / f"05_data_latih_{KODE_ITEM}.csv"
        )

        train_data.to_csv(
            train_path,
            index=False,
            encoding="utf-8-sig",
        )

        # Menyimpan data pengujian.
        test_path = (
            OUTPUT_DIR
            / f"05_data_uji_{KODE_ITEM}.csv"
        )

        test_data.to_csv(
            test_path,
            index=False,
            encoding="utf-8-sig",
        )

        # Menyimpan riwayat ADF.
        adf_history_path = (
            OUTPUT_DIR
            / f"05_riwayat_adf_{KODE_ITEM}.csv"
        )

        pd.DataFrame(adf_history).to_csv(
            adf_history_path,
            index=False,
            encoding="utf-8-sig",
        )

        # Menyimpan tabel kandidat lengkap.
        candidate_csv_path = (
            OUTPUT_DIR
            / "05_tabel_kandidat_model_arima.csv"
        )

        result_df.to_csv(
            candidate_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        image_path = create_candidate_table_image(
            result_df=result_df,
            nama_obat=nama_obat,
        )

        print_summary(
            result_df=result_df,
            nama_obat=nama_obat,
            d_value=d_value,
            train_data=train_data,
            test_data=test_data,
        )

        print("\nHASIL UJI ADF")
        print(
            f"Statistik ADF   : "
            f"{adf_result['statistik_adf']:.6f}"
        )
        print(
            f"P-value         : "
            f"{adf_result['p_value']:.6f}"
        )
        print(
            f"Nilai kritis 5% : "
            f"{adf_result['nilai_kritis_5']:.6f}"
        )

        print("\nFILE BERHASIL DIBUAT")
        print(
            f"Data time series : "
            f"{time_series_path.resolve()}"
        )
        print(
            f"Data pelatihan   : "
            f"{train_path.resolve()}"
        )
        print(
            f"Data pengujian   : "
            f"{test_path.resolve()}"
        )
        print(
            f"Riwayat ADF      : "
            f"{adf_history_path.resolve()}"
        )
        print(
            f"Tabel kandidat   : "
            f"{candidate_csv_path.resolve()}"
        )
        print(
            f"Gambar tabel     : "
            f"{image_path.resolve()}"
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