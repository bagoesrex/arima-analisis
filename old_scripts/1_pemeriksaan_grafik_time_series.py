from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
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
# PEMILIHAN OBAT
# ============================================================

# Isi None agar script otomatis memilih obat dengan hari
# penjualan terbanyak.
#
# Contoh pemilihan manual:
# KODE_ITEM = "F000083"
KODE_ITEM = None


# ============================================================
# DIREKTORI HASIL
# ============================================================

OUTPUT_DIR = Path("hasil_analisis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_database_engine():
    """Membuat koneksi SQLAlchemy ke MySQL/MariaDB."""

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


def get_top_obat(connection, limit: int = 10) -> pd.DataFrame:
    """
    Mengambil obat dengan jumlah hari penjualan terbanyak.

    Hari penjualan digunakan sebagai prioritas karena ARIMA
    memerlukan data yang memiliki pengamatan secara berurutan.
    """

    query = text(
        """
        SELECT
            pd.kode_item,
            MAX(pd.nama_item) AS nama_item,
            COUNT(DISTINCT p.tanggal) AS jumlah_hari_terjual,
            SUM(pd.jumlah) AS total_terjual,
            COUNT(DISTINCT pd.no_resep) AS jumlah_transaksi,
            MIN(p.tanggal) AS tanggal_awal,
            MAX(p.tanggal) AS tanggal_akhir
        FROM penjualan AS p
        INNER JOIN penjualan_detail AS pd
            ON pd.no_resep = p.no_resep
        WHERE
            p.status_resep = 'selesai'
            AND pd.kode_item IS NOT NULL
            AND pd.jumlah IS NOT NULL
            AND pd.jumlah > 0
        GROUP BY pd.kode_item
        ORDER BY
            jumlah_hari_terjual DESC,
            total_terjual DESC
        LIMIT :limit
        """
    )

    return pd.read_sql_query(
        query,
        connection,
        params={"limit": limit},
    )


def get_database_date_range(connection) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Mengambil tanggal awal dan akhir seluruh data penjualan."""

    query = text(
        """
        SELECT
            MIN(tanggal) AS tanggal_awal,
            MAX(tanggal) AS tanggal_akhir
        FROM penjualan
        WHERE status_resep = 'selesai'
        """
    )

    result = pd.read_sql_query(query, connection)

    if result.empty:
        raise ValueError("Data penjualan tidak ditemukan.")

    tanggal_awal = pd.to_datetime(result.loc[0, "tanggal_awal"])
    tanggal_akhir = pd.to_datetime(result.loc[0, "tanggal_akhir"])

    if pd.isna(tanggal_awal) or pd.isna(tanggal_akhir):
        raise ValueError("Rentang tanggal penjualan tidak ditemukan.")

    return tanggal_awal, tanggal_akhir


def get_daily_sales(connection, kode_item: str) -> pd.DataFrame:
    """Mengambil total penjualan harian untuk satu obat."""

    query = text(
        """
        SELECT
            p.tanggal,
            pd.kode_item,
            MAX(pd.nama_item) AS nama_item,
            SUM(pd.jumlah) AS jumlah_penjualan
        FROM penjualan AS p
        INNER JOIN penjualan_detail AS pd
            ON pd.no_resep = p.no_resep
        WHERE
            p.status_resep = 'selesai'
            AND pd.kode_item = :kode_item
            AND pd.jumlah IS NOT NULL
            AND pd.jumlah > 0
        GROUP BY
            p.tanggal,
            pd.kode_item
        ORDER BY p.tanggal
        """
    )

    return pd.read_sql_query(
        query,
        connection,
        params={"kode_item": kode_item},
    )


def build_complete_time_series(
    daily_sales: pd.DataFrame,
    tanggal_awal: pd.Timestamp,
    tanggal_akhir: pd.Timestamp,
) -> pd.DataFrame:
    """
    Membentuk deret waktu harian lengkap.

    Tanggal tanpa transaksi diisi nol karena menunjukkan
    tidak terdapat penjualan pada tanggal tersebut.
    """

    data = daily_sales.copy()

    data["tanggal"] = pd.to_datetime(data["tanggal"])
    data["jumlah_penjualan"] = pd.to_numeric(
        data["jumlah_penjualan"],
        errors="coerce",
    ).fillna(0)

    # Mengantisipasi apabila masih ada tanggal yang berulang.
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


def create_time_series_chart(
    time_series: pd.DataFrame,
    kode_item: str,
    nama_item: str,
) -> Path:
    """Membuat dan menyimpan grafik penjualan harian."""

    safe_name = "".join(
        character if character.isalnum() or character in ("-", "_") else "_"
        for character in nama_item
    )

    output_path = (
        OUTPUT_DIR
        / f"01_grafik_time_series_{kode_item}_{safe_name}.png"
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        time_series["tanggal"],
        time_series["jumlah_penjualan"],
        linewidth=1.5,
        marker="o",
        markersize=3,
        label="Penjualan harian",
    )

    ax.set_title(
        f"Grafik Penjualan Harian {nama_item}\n"
        f"Apotek KeluargaKu"
    )
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah Penjualan")
    ax.grid(True, alpha=0.3)
    ax.legend()

    date_locator = mdates.AutoDateLocator(
        minticks=6,
        maxticks=12,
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
    )

    plt.show()
    plt.close(fig)

    return output_path


def print_summary(
    time_series: pd.DataFrame,
    kode_item: str,
    nama_item: str,
) -> None:
    """Menampilkan ringkasan data deret waktu."""

    jumlah_hari = len(time_series)
    hari_terjual = int(
        (time_series["jumlah_penjualan"] > 0).sum()
    )
    hari_tanpa_penjualan = int(
        (time_series["jumlah_penjualan"] == 0).sum()
    )

    total_penjualan = time_series["jumlah_penjualan"].sum()
    rata_rata = time_series["jumlah_penjualan"].mean()
    standar_deviasi = time_series["jumlah_penjualan"].std()
    maksimum = time_series["jumlah_penjualan"].max()

    tanggal_maksimum = time_series.loc[
        time_series["jumlah_penjualan"].idxmax(),
        "tanggal",
    ]

    persentase_nol = (
        hari_tanpa_penjualan / jumlah_hari * 100
        if jumlah_hari > 0
        else 0
    )

    print("\n" + "=" * 60)
    print("RINGKASAN DATA DERET WAKTU")
    print("=" * 60)
    print(f"Kode obat             : {kode_item}")
    print(f"Nama obat             : {nama_item}")
    print(
        "Periode data          : "
        f"{time_series['tanggal'].min():%d-%m-%Y} "
        f"sampai "
        f"{time_series['tanggal'].max():%d-%m-%Y}"
    )
    print(f"Jumlah hari           : {jumlah_hari}")
    print(f"Hari terdapat penjualan: {hari_terjual}")
    print(f"Hari tanpa penjualan  : {hari_tanpa_penjualan}")
    print(f"Persentase nilai nol  : {persentase_nol:.2f}%")
    print(f"Total penjualan       : {total_penjualan:.2f}")
    print(f"Rata-rata harian      : {rata_rata:.2f}")
    print(f"Standar deviasi       : {standar_deviasi:.2f}")
    print(f"Penjualan maksimum    : {maksimum:.2f}")
    print(f"Tanggal maksimum      : {tanggal_maksimum:%d-%m-%Y}")
    print("=" * 60)


def main():
    try:
        engine = create_database_engine()

        with engine.connect() as connection:
            # Memastikan koneksi berhasil.
            connection.execute(text("SELECT 1"))

            print("Koneksi ke database berhasil.")
            print(f"Database: {DB_NAME}")

            top_obat = get_top_obat(connection, limit=10)

            if top_obat.empty:
                raise ValueError(
                    "Tidak ditemukan data penjualan obat."
                )

            print("\n10 OBAT DENGAN HARI PENJUALAN TERBANYAK")
            print(
                top_obat[
                    [
                        "kode_item",
                        "nama_item",
                        "jumlah_hari_terjual",
                        "total_terjual",
                        "jumlah_transaksi",
                    ]
                ].to_string(index=False)
            )

            top_obat_path = OUTPUT_DIR / "01_top_10_obat.csv"
            top_obat.to_csv(
                top_obat_path,
                index=False,
                encoding="utf-8-sig",
            )

            if KODE_ITEM is None:
                kode_item = str(top_obat.iloc[0]["kode_item"])
                print(
                    "\nObat dipilih secara otomatis: "
                    f"{kode_item}"
                )
            else:
                kode_item = KODE_ITEM.strip()

            daily_sales = get_daily_sales(
                connection,
                kode_item,
            )

            if daily_sales.empty:
                raise ValueError(
                    f"Tidak ditemukan penjualan untuk kode "
                    f"{kode_item}."
                )

            nama_item = str(daily_sales.iloc[0]["nama_item"])

            tanggal_awal, tanggal_akhir = (
                get_database_date_range(connection)
            )

        time_series = build_complete_time_series(
            daily_sales=daily_sales,
            tanggal_awal=tanggal_awal,
            tanggal_akhir=tanggal_akhir,
        )

        csv_path = (
            OUTPUT_DIR
            / f"01_data_time_series_{kode_item}.csv"
        )
        time_series.to_csv(
            csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        chart_path = create_time_series_chart(
            time_series=time_series,
            kode_item=kode_item,
            nama_item=nama_item,
        )

        print_summary(
            time_series=time_series,
            kode_item=kode_item,
            nama_item=nama_item,
        )

        print("\nFILE BERHASIL DIBUAT")
        print(f"Daftar obat : {top_obat_path.resolve()}")
        print(f"Data harian : {csv_path.resolve()}")
        print(f"Grafik      : {chart_path.resolve()}")

    except SQLAlchemyError as error:
        print("\nKoneksi atau kueri database gagal.")
        print("Periksa host, port, username, password, dan nama database.")
        print(f"Detail kesalahan: {error}")

    except ValueError as error:
        print(f"\nData tidak dapat diproses: {error}")

    except Exception as error:
        print("\nTerjadi kesalahan yang tidak diperkirakan.")
        print(f"Detail kesalahan: {error}")


if __name__ == "__main__":
    main()