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
# MODEL ARIMA TERPILIH BERDASARKAN TABEL 5.10
# ============================================================

OBAT_MODELS = [
    {
        "kode_item": "F000714",
        "nama_default": "ciprofloxacin hcl 500",
        "order": (2, 0, 2),
    },
    {
        "kode_item": "F000888",
        "nama_default": "Grantusif",
        "order": (1, 0, 1),
    },
    {
        "kode_item": "F000725",
        "nama_default": "dexametason 0,5",
        "order": (1, 0, 1),
    },
    {
        "kode_item": "F000671",
        "nama_default": "amoxilin 500",
        "order": (1, 1, 1),
    },
    {
        "kode_item": "F000675",
        "nama_default": "asmef 500",
        "order": (2, 0, 1),
    },
    {
        "kode_item": "F000900",
        "nama_default": "paracetamol tab",
        "order": (2, 1, 0),
    },
    {
        "kode_item": "F000866",
        "nama_default": "simvastatin 20",
        "order": (0, 0, 2),
    },
    {
        "kode_item": "F000083",
        "nama_default": "cair tolak angin",
        "order": (0, 0, 1),
    },
    {
        "kode_item": "F000668",
        "nama_default": "amlo 10",
        "order": (1, 0, 1),
    },
    {
        "kode_item": "F000841",
        "nama_default": "piroxicam 20",
        "order": (1, 0, 1),
    },
]


# ============================================================
# KONFIGURASI PREDIKSI
# ============================================================

FORECAST_DAYS = 7
CONFIDENCE_LEVEL = 0.95

# Prediksi negatif tidak memiliki makna operasional untuk jumlah obat.
# Nilai asli tetap disimpan di CSV detail, sedangkan tabel ringkasan
# menggunakan prediksi operasional yang dibatasi minimal nol.
CLIP_NEGATIVE_FORECAST = True

GUNAKAN_FILTER_STATUS = True
STATUS_RESEP = "selesai"

# Percobaan iterasi lebih besar untuk mengatasi model yang sulit konvergen.
MAX_ITER = 5000

# Hasil detail evaluasi dari script Tabel 5.10 digunakan untuk
# menentukan urutan model cadangan apabila model utama gagal
# dikonvergensikan pada seluruh data historis.
DETAIL_EVALUATION_PATH = (
    Path("hasil_analisis")
    / "06_detail_evaluasi_seluruh_kandidat_arima.csv"
)


# ============================================================
# DIREKTORI HASIL
# ============================================================

OUTPUT_DIR = Path("hasil_analisis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_DIR = OUTPUT_DIR / "prediksi_7_hari_per_obat"
DETAIL_DIR.mkdir(parents=True, exist_ok=True)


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
# PEMBENTUKAN PREDIKSI
# ============================================================

def safe_filename(name):
    """Mengubah nama obat menjadi nama file yang aman."""

    return "".join(
        character
        if character.isalnum() or character in ("-", "_")
        else "_"
        for character in name
    )


def format_model_name(order):
    """Mengubah tuple model menjadi teks ARIMA(p,d,q)."""

    p_value, d_value, q_value = order

    return f"ARIMA({p_value},{d_value},{q_value})"


def parse_model_order(model_name):
    """Mengubah teks ARIMA(p,d,q) menjadi tuple (p, d, q)."""

    model_name = str(model_name).strip()

    if not model_name.startswith("ARIMA(") or not model_name.endswith(")"):
        raise ValueError(f"Format model tidak valid: {model_name}")

    values = model_name[6:-1].split(",")

    if len(values) != 3:
        raise ValueError(f"Format model tidak valid: {model_name}")

    return tuple(int(value.strip()) for value in values)


def normalize_boolean(value):
    """Mengubah berbagai bentuk nilai boolean dari CSV."""

    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in {
        "true",
        "1",
        "ya",
        "yes",
    }


def get_candidate_orders(
    kode_item,
    nama_obat,
    preferred_order,
):
    """
    Menyusun urutan kandidat model.

    Model utama dari Tabel 5.10 selalu dicoba lebih dahulu. Jika file
    detail evaluasi tersedia, kandidat berikutnya diurutkan berdasarkan
    kelayakan residual, RMSE, MAE, AIC, dan BIC. Seluruh kombinasi lain
    dengan nilai d yang sama ditambahkan sebagai cadangan terakhir.
    """

    candidate_orders = [tuple(preferred_order)]

    if DETAIL_EVALUATION_PATH.exists():
        try:
            evaluation_df = pd.read_csv(
                DETAIL_EVALUATION_PATH,
                encoding="utf-8-sig",
            )

            filtered_df = pd.DataFrame()

            if "Kode Item" in evaluation_df.columns:
                filtered_df = evaluation_df.loc[
                    evaluation_df["Kode Item"].astype(str) == str(kode_item)
                ].copy()

            if filtered_df.empty and "Nama Obat" in evaluation_df.columns:
                filtered_df = evaluation_df.loc[
                    evaluation_df["Nama Obat"]
                    .astype(str)
                    .str.casefold()
                    == str(nama_obat).casefold()
                ].copy()

            if not filtered_df.empty and "Status" in filtered_df.columns:
                filtered_df = filtered_df.loc[
                    filtered_df["Status"].astype(str) == "Berhasil"
                ].copy()

            if not filtered_df.empty:
                if "Residual Memenuhi" in filtered_df.columns:
                    filtered_df["_residual_rank"] = (
                        ~filtered_df["Residual Memenuhi"].map(
                            normalize_boolean
                        )
                    ).astype(int)
                else:
                    filtered_df["_residual_rank"] = 1

                sort_columns = ["_residual_rank"]

                for column in ["RMSE", "MAE", "AIC", "BIC"]:
                    if column in filtered_df.columns:
                        filtered_df[column] = pd.to_numeric(
                            filtered_df[column],
                            errors="coerce",
                        )
                        sort_columns.append(column)

                filtered_df = filtered_df.sort_values(
                    by=sort_columns,
                    ascending=True,
                    na_position="last",
                )

                if "Model" in filtered_df.columns:
                    for model_name in filtered_df["Model"].tolist():
                        try:
                            candidate_order = parse_model_order(model_name)
                        except (TypeError, ValueError):
                            continue

                        if candidate_order not in candidate_orders:
                            candidate_orders.append(candidate_order)

        except Exception as error:
            print(
                "Peringatan: file detail evaluasi tidak dapat dibaca. "
                f"Model cadangan akan dibuat otomatis. Detail: {error}"
            )

    d_value = int(preferred_order[1])

    for p_value in range(3):
        for q_value in range(3):
            candidate_order = (p_value, d_value, q_value)

            if candidate_order not in candidate_orders:
                candidate_orders.append(candidate_order)

    return candidate_orders


def fit_single_model(
    series,
    order,
    enforce_stationarity,
    enforce_invertibility,
):
    """Mencoba satu model ARIMA dengan jumlah iterasi yang diperbesar."""

    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter("always")

        model_result = ARIMA(
            series,
            order=order,
            enforce_stationarity=enforce_stationarity,
            enforce_invertibility=enforce_invertibility,
        ).fit(
            method_kwargs={
                "maxiter": MAX_ITER,
            }
        )

    mle_retvals = getattr(
        model_result,
        "mle_retvals",
        {},
    )

    converged = bool(
        mle_retvals.get("converged", True)
    )

    warning_messages = []

    for warning_item in captured_warnings:
        message = str(warning_item.message)

        if message not in warning_messages:
            warning_messages.append(message)

    return model_result, converged, warning_messages


def fit_and_forecast(
    time_series,
    preferred_order,
    kode_item,
    nama_obat,
):
    """
    Mengestimasi model dengan seluruh data historis dan menghasilkan
    prediksi tujuh hari.

    Model utama dicoba terlebih dahulu dengan iterasi yang diperbesar.
    Apabila tetap tidak konvergen, script mencoba model cadangan
    berdasarkan hasil evaluasi kandidat sebelumnya.
    """

    series = (
        time_series["jumlah_penjualan"]
        .astype(float)
        .reset_index(drop=True)
    )

    candidate_orders = get_candidate_orders(
        kode_item=kode_item,
        nama_obat=nama_obat,
        preferred_order=preferred_order,
    )

    errors = []
    selected_result = None
    selected_order = None
    selected_warnings = []
    selected_strategy = None

    fit_strategies = [
        {
            "enforce_stationarity": False,
            "enforce_invertibility": False,
            "name": "tanpa pembatasan stasioneritas dan invertibilitas",
        },
        {
            "enforce_stationarity": True,
            "enforce_invertibility": True,
            "name": "dengan pembatasan stasioneritas dan invertibilitas",
        },
    ]

    for candidate_order in candidate_orders:
        for strategy in fit_strategies:
            try:
                model_result, converged, warning_messages = (
                    fit_single_model(
                        series=series,
                        order=candidate_order,
                        enforce_stationarity=(
                            strategy["enforce_stationarity"]
                        ),
                        enforce_invertibility=(
                            strategy["enforce_invertibility"]
                        ),
                    )
                )

                if not converged:
                    errors.append(
                        f"{format_model_name(candidate_order)} "
                        f"tidak konvergen ({strategy['name']})"
                    )
                    continue

                forecast_result = model_result.get_forecast(
                    steps=FORECAST_DAYS
                )

                predicted_mean = np.asarray(
                    forecast_result.predicted_mean,
                    dtype=float,
                )

                if (
                    len(predicted_mean) != FORECAST_DAYS
                    or not np.all(np.isfinite(predicted_mean))
                ):
                    errors.append(
                        f"{format_model_name(candidate_order)} "
                        "menghasilkan prediksi tidak valid"
                    )
                    continue

                selected_result = model_result
                selected_order = candidate_order
                selected_warnings = warning_messages
                selected_strategy = strategy["name"]
                break

            except Exception as error:
                errors.append(
                    f"{format_model_name(candidate_order)}: {error}"
                )

        if selected_result is not None:
            break

    if selected_result is None or selected_order is None:
        error_summary = " | ".join(errors[-10:])

        raise ValueError(
            "Tidak ada kandidat model yang berhasil dikonvergensikan "
            f"untuk {nama_obat}. Detail terakhir: {error_summary}"
        )

    forecast_result = selected_result.get_forecast(
        steps=FORECAST_DAYS
    )

    prediksi_asli = np.asarray(
        forecast_result.predicted_mean,
        dtype=float,
    )

    alpha = 1 - CONFIDENCE_LEVEL

    confidence_interval = forecast_result.conf_int(
        alpha=alpha
    )

    batas_bawah_asli = np.asarray(
        confidence_interval.iloc[:, 0],
        dtype=float,
    )

    batas_atas_asli = np.asarray(
        confidence_interval.iloc[:, 1],
        dtype=float,
    )

    if CLIP_NEGATIVE_FORECAST:
        prediksi_operasional = np.maximum(
            prediksi_asli,
            0,
        )
        batas_bawah_operasional = np.maximum(
            batas_bawah_asli,
            0,
        )
        batas_atas_operasional = np.maximum(
            batas_atas_asli,
            0,
        )
    else:
        prediksi_operasional = prediksi_asli.copy()
        batas_bawah_operasional = batas_bawah_asli.copy()
        batas_atas_operasional = batas_atas_asli.copy()

    fallback_used = (
        tuple(selected_order) != tuple(preferred_order)
    )

    warning_messages = list(selected_warnings)

    if fallback_used:
        warning_messages.append(
            "Model utama "
            f"{format_model_name(preferred_order)} tidak dapat digunakan "
            "pada estimasi seluruh data. Model cadangan "
            f"{format_model_name(selected_order)} digunakan."
        )

    return {
        "model_result": selected_result,
        "preferred_order": tuple(preferred_order),
        "selected_order": tuple(selected_order),
        "fallback_used": fallback_used,
        "fit_strategy": selected_strategy,
        "prediksi_asli": prediksi_asli,
        "prediksi_operasional": prediksi_operasional,
        "batas_bawah_asli": batas_bawah_asli,
        "batas_atas_asli": batas_atas_asli,
        "batas_bawah_operasional": batas_bawah_operasional,
        "batas_atas_operasional": batas_atas_operasional,
        "peringatan": " | ".join(warning_messages),
    }


def save_forecast_detail(
    nama_obat,
    kode_item,
    order,
    tanggal_akhir,
    forecast_data,
):
    """Menyimpan hasil prediksi harian setiap obat ke CSV."""

    tanggal_prediksi = pd.date_range(
        start=tanggal_akhir + pd.Timedelta(days=1),
        periods=FORECAST_DAYS,
        freq="D",
    )

    detail_df = pd.DataFrame(
        {
            "tanggal": tanggal_prediksi,
            "kode_item": kode_item,
            "nama_obat": nama_obat,
            "model_arima": format_model_name(order),
            "prediksi_asli": forecast_data["prediksi_asli"],
            "prediksi_operasional": (
                forecast_data["prediksi_operasional"]
            ),
            "prediksi_bulat": np.rint(
                forecast_data["prediksi_operasional"]
            ).astype(int),
            "batas_bawah_95_asli": (
                forecast_data["batas_bawah_asli"]
            ),
            "batas_atas_95_asli": (
                forecast_data["batas_atas_asli"]
            ),
            "batas_bawah_95_operasional": (
                forecast_data["batas_bawah_operasional"]
            ),
            "batas_atas_95_operasional": (
                forecast_data["batas_atas_operasional"]
            ),
        }
    )

    file_name = safe_filename(nama_obat)

    output_path = (
        DETAIL_DIR
        / f"07_prediksi_7_hari_{file_name}.csv"
    )

    detail_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    return output_path, detail_df


# ============================================================
# PEMBUATAN GAMBAR TABEL 5.11
# ============================================================

def create_table_image(result_df):
    """Membuat gambar Tabel 5.11 dalam format PNG."""

    output_path = (
        OUTPUT_DIR
        / "07_tabel_5_11_hasil_prediksi_10_obat.png"
    )

    kolom_tampilan = [
        "No.",
        "Nama Obat",
        "Model ARIMA",
        "Total Prediksi 7 Hari",
        "Rata-rata Harian",
    ]

    tabel = result_df[kolom_tampilan].copy()

    for column in [
        "Total Prediksi 7 Hari",
        "Rata-rata Harian",
    ]:
        tabel[column] = tabel[column].apply(
            lambda value: (
                f"{value:.2f}"
                if pd.notna(value)
                else "-"
            )
        )

    tinggi_gambar = max(
        6.6,
        2.1 + len(tabel) * 0.50,
    )

    fig = plt.figure(
        figsize=(16, tinggi_gambar),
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
        cellText=tabel.values,
        colLabels=tabel.columns,
        cellLoc="center",
        colLoc="center",
        bbox=[0, 0, 1, 1],
    )

    table_plot.auto_set_font_size(False)
    table_plot.set_fontsize(13)

    jumlah_baris = len(tabel) + 1

    # Total lebar = 1.00.
    lebar_kolom = {
        0: 0.06,  # No.
        1: 0.29,  # Nama Obat
        2: 0.20,  # Model ARIMA
        3: 0.25,  # Total Prediksi
        4: 0.20,  # Rata-rata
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

    # Header tabel.
    for index_kolom in range(len(kolom_tampilan)):
        header_cell = table_plot[0, index_kolom]

        header_cell.set_facecolor("#2c3e50")
        header_cell.set_text_props(
            color="white",
            fontweight="bold",
            fontsize=13,
        )

    # Baris selang-seling.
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
                fontsize=13,
            )

    fig.suptitle(
        "Tabel 5.11 Hasil Prediksi Penjualan Sepuluh Obat",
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
    all_detail_rows = []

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

            print(
                "Periode prediksi: "
                f"{tanggal_akhir + pd.Timedelta(days=1):%d-%m-%Y} "
                "sampai "
                f"{tanggal_akhir + pd.Timedelta(days=FORECAST_DAYS):%d-%m-%Y}"
            )

            for nomor, config in enumerate(
                OBAT_MODELS,
                start=1,
            ):
                kode_item = config["kode_item"]
                nama_default = config["nama_default"]
                order = tuple(config["order"])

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

                forecast_data = fit_and_forecast(
                    time_series=time_series,
                    preferred_order=order,
                    kode_item=kode_item,
                    nama_obat=nama_obat,
                )

                detail_path, detail_df = save_forecast_detail(
                    nama_obat=nama_obat,
                    kode_item=kode_item,
                    order=forecast_data["selected_order"],
                    tanggal_akhir=tanggal_akhir,
                    forecast_data=forecast_data,
                )

                all_detail_rows.append(detail_df)

                total_prediksi = float(
                    np.sum(
                        forecast_data["prediksi_operasional"]
                    )
                )

                rata_rata_harian = (
                    total_prediksi / FORECAST_DAYS
                )

                model_result = forecast_data["model_result"]

                summary_rows.append(
                    {
                        "No.": nomor,
                        "Nama Obat": nama_obat,
                        "Model ARIMA": format_model_name(
                            forecast_data["selected_order"]
                        ),
                        "Model Utama": format_model_name(order),
                        "Fallback Digunakan": (
                            forecast_data["fallback_used"]
                        ),
                        "Strategi Fit": (
                            forecast_data["fit_strategy"]
                        ),
                        "Total Prediksi 7 Hari": total_prediksi,
                        "Rata-rata Harian": rata_rata_harian,
                        "AIC Model Penuh": float(model_result.aic),
                        "BIC Model Penuh": float(model_result.bic),
                        "Peringatan": forecast_data["peringatan"],
                        "File Detail": str(detail_path),
                    }
                )

                print(f"Nama obat              : {nama_obat}")
                print(
                    f"Model                   : "
                    f"{format_model_name(forecast_data['selected_order'])}"
                )
                print(
                    f"Model utama Tabel 5.10 : "
                    f"{format_model_name(order)}"
                )
                print(
                    f"Fallback digunakan     : "
                    f"{forecast_data['fallback_used']}"
                )
                print(
                    f"Strategi estimasi      : "
                    f"{forecast_data['fit_strategy']}"
                )
                print(
                    f"Total prediksi 7 hari   : "
                    f"{total_prediksi:.4f}"
                )
                print(
                    f"Rata-rata prediksi      : "
                    f"{rata_rata_harian:.4f}"
                )
                print(
                    f"File detail             : "
                    f"{detail_path.resolve()}"
                )

        if not summary_rows:
            raise ValueError(
                "Tidak ada data obat yang berhasil diprediksi."
            )

        summary_df = pd.DataFrame(
            summary_rows
        )

        summary_csv_path = (
            OUTPUT_DIR
            / "07_tabel_5_11_hasil_prediksi_10_obat.csv"
        )

        summary_df.to_csv(
            summary_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        all_detail_df = pd.concat(
            all_detail_rows,
            ignore_index=True,
        )

        all_detail_csv_path = (
            OUTPUT_DIR
            / "07_detail_prediksi_7_hari_10_obat.csv"
        )

        all_detail_df.to_csv(
            all_detail_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        table_image_path = create_table_image(
            summary_df
        )

        print("\n" + "=" * 110)
        print(
            "TABEL 5.11 HASIL PREDIKSI "
            "PENJUALAN SEPULUH OBAT"
        )
        print("=" * 110)

        print(
            summary_df[
                [
                    "No.",
                    "Nama Obat",
                    "Model ARIMA",
                    "Total Prediksi 7 Hari",
                    "Rata-rata Harian",
                ]
            ].to_string(
                index=False
            )
        )

        print("\nFILE BERHASIL DIBUAT")
        print(
            f"Ringkasan CSV : {summary_csv_path.resolve()}"
        )
        print(
            f"Detail CSV    : {all_detail_csv_path.resolve()}"
        )
        print(
            f"Tabel PNG     : {table_image_path.resolve()}"
        )
        print(
            f"Folder detail : {DETAIL_DIR.resolve()}"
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
