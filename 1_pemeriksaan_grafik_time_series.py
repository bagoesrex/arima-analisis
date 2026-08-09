from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from sqlalchemy import create_engine, text


# ============================================================
# KONFIGURASI DATABASE
# ============================================================

DB_HOST = "127.0.0.1"
DB_PORT = 3306
DB_USER = "root"
DB_PASSWORD = ""
DB_NAME = "db_warehouse"


# ============================================================
# DAFTAR OBAT YANG INGIN DITAMPILKAN
# ============================================================

KODE_ITEMS = [
    "F000714",  # Cair Tolak Angin
    "F000888",  # Demacolin tab
    "F000725",  # Sanmol-f tab
    "F000671",  # Neprolit
    "F000675",  # Neprolit
    "F000900",  # Neprolit
    "F000866",  # Neprolit
    "F000083",  # Neprolit
    "F000668",  # Neprolit
    "F000841",  # Neprolit
]

# Jika ingin menampilkan top N otomatis dari hasil penjualan tertinggi
GUNAKAN_TOP_N_OTOMATIS = False
TOP_N = 10


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = Path("hasil_analisis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_db_connection():
    connection_string = (
        f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )
    return create_engine(connection_string)


def get_top_n_items(connection, top_n=10):
    query = text(
        """
        SELECT
            pd.kode_item,
            MAX(pd.nama_item) AS nama_item,
            SUM(pd.jumlah) AS total_penjualan
        FROM penjualan AS p
        INNER JOIN penjualan_detail AS pd
            ON p.no_resep = pd.no_resep
        WHERE
            p.status_resep = 'selesai'
            AND pd.kode_item IS NOT NULL
            AND pd.jumlah IS NOT NULL
            AND pd.jumlah > 0
        GROUP BY
            pd.kode_item
        ORDER BY
            total_penjualan DESC
        LIMIT :top_n
        """
    )

    return pd.read_sql(query, connection, params={"top_n": top_n})


def get_date_range(connection):
    query = text(
        """
        SELECT
            MIN(tanggal) AS tanggal_awal,
            MAX(tanggal) AS tanggal_akhir
        FROM penjualan
        WHERE status_resep = 'selesai'
        """
    )
    df = pd.read_sql(query, connection)
    return pd.to_datetime(df.loc[0, "tanggal_awal"]), pd.to_datetime(df.loc[0, "tanggal_akhir"])


def get_daily_sales_multiple(connection, kode_items):
    placeholders = ", ".join([f":kode_{i}" for i in range(len(kode_items))])

    params = {f"kode_{i}": kode for i, kode in enumerate(kode_items)}

    query = text(
        f"""
        SELECT
            p.tanggal,
            pd.kode_item,
            MAX(pd.nama_item) AS nama_item,
            SUM(pd.jumlah) AS jumlah_penjualan
        FROM penjualan AS p
        INNER JOIN penjualan_detail AS pd
            ON p.no_resep = pd.no_resep
        WHERE
            p.status_resep = 'selesai'
            AND pd.kode_item IN ({placeholders})
            AND pd.jumlah IS NOT NULL
            AND pd.jumlah > 0
        GROUP BY
            p.tanggal,
            pd.kode_item
        ORDER BY
            p.tanggal ASC,
            pd.kode_item ASC
        """
    )

    return pd.read_sql(query, connection, params=params)


def build_complete_daily_series(raw_df, tanggal_awal, tanggal_akhir, kode_items):
    all_dates = pd.date_range(start=tanggal_awal, end=tanggal_akhir, freq="D")
    all_frames = []

    for kode in kode_items:
        item_df = raw_df[raw_df["kode_item"] == kode].copy()

        if item_df.empty:
            continue

        nama_item = item_df["nama_item"].iloc[0]

        full_df = pd.DataFrame({"tanggal": all_dates})
        full_df["kode_item"] = kode
        full_df["nama_item"] = nama_item

        item_df["tanggal"] = pd.to_datetime(item_df["tanggal"])

        full_df = full_df.merge(
            item_df[["tanggal", "kode_item", "jumlah_penjualan"]],
            on=["tanggal", "kode_item"],
            how="left",
        )

        full_df["jumlah_penjualan"] = full_df["jumlah_penjualan"].fillna(0)

        all_frames.append(full_df)

    if not all_frames:
        return pd.DataFrame()

    return pd.concat(all_frames, ignore_index=True)


def plot_multiple_items(df, kode_items):
    plt.figure(figsize=(14, 7))

    for kode in kode_items:
        item_df = df[df["kode_item"] == kode].copy()
        if item_df.empty:
            continue

        nama_item = item_df["nama_item"].iloc[0]

        plt.plot(
            item_df["tanggal"],
            item_df["jumlah_penjualan"],
            marker="o",
            linewidth=1.5,
            markersize=3,
            label=f"{nama_item} ({kode})"
        )

    plt.title("Grafik Penjualan Harian Beberapa Obat")
    plt.xlabel("Tanggal")
    plt.ylabel("Jumlah Penjualan")
    plt.grid(True, alpha=0.3)
    plt.legend()

    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m-%Y"))
    plt.xticks(rotation=45)

    plt.tight_layout()

    output_file = OUTPUT_DIR / "grafik_multi_obat.png"
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Grafik berhasil disimpan di: {output_file.resolve()}")


def main():
    engine = create_db_connection()

    with engine.connect() as connection:
        if GUNAKAN_TOP_N_OTOMATIS:
            top_items_df = get_top_n_items(connection, TOP_N)
            kode_items = top_items_df["kode_item"].tolist()

            print("Top obat yang digunakan:")
            print(top_items_df.to_string(index=False))
        else:
            kode_items = KODE_ITEMS

        tanggal_awal, tanggal_akhir = get_date_range(connection)
        raw_df = get_daily_sales_multiple(connection, kode_items)

    complete_df = build_complete_daily_series(
        raw_df=raw_df,
        tanggal_awal=tanggal_awal,
        tanggal_akhir=tanggal_akhir,
        kode_items=kode_items,
    )

    if complete_df.empty:
        print("Tidak ada data yang ditemukan.")
        return

    plot_multiple_items(complete_df, kode_items)


if __name__ == "__main__":
    main()