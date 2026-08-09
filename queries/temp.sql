WITH periode_data AS (
    SELECT
        MIN(DATE(tanggal)) AS tanggal_awal,
        MAX(DATE(tanggal)) AS tanggal_akhir,
        DATEDIFF(
            MAX(DATE(tanggal)),
            MIN(DATE(tanggal))
        ) + 1 AS jumlah_hari
    FROM penjualan
    WHERE status_resep = 'selesai'
),
rekap_obat AS (
    SELECT
        pd.kode_item AS kode_obat,
        MAX(pd.nama_item) AS nama_obat,
        COUNT(DISTINCT DATE(p.tanggal)) AS hari_terjual,
        COUNT(DISTINCT p.no_resep) AS jumlah_transaksi,
        SUM(pd.jumlah) AS total_terjual
    FROM penjualan AS p
    INNER JOIN penjualan_detail AS pd
        ON pd.no_resep = p.no_resep
    WHERE
        p.status_resep = 'selesai'
        AND pd.kode_item IS NOT NULL
        AND pd.jumlah IS NOT NULL
        AND pd.jumlah > 0
    GROUP BY
        pd.kode_item
),
peringkat_obat AS (
    SELECT
        ROW_NUMBER() OVER (
            ORDER BY
                r.hari_terjual DESC,
                r.jumlah_transaksi DESC,
                r.total_terjual DESC
        ) AS peringkat,
        r.kode_obat,
        r.nama_obat,
        r.hari_terjual,
        r.jumlah_transaksi,
        r.total_terjual,
        p.jumlah_hari AS jumlah_observasi,
        p.jumlah_hari - r.hari_terjual AS jumlah_hari_nol,
        ROUND(
            (
                (p.jumlah_hari - r.hari_terjual)
                / p.jumlah_hari
            ) * 100,
            2
        ) AS persentase_nilai_nol
    FROM rekap_obat AS r
    CROSS JOIN periode_data AS p
)
SELECT
    peringkat,
    kode_obat,
    nama_obat,
    hari_terjual,
    jumlah_transaksi,
    total_terjual,
    jumlah_observasi,
    jumlah_hari_nol,
    CONCAT(
        FORMAT(persentase_nilai_nol, 2),
        '%'
    ) AS persentase_nilai_nol
FROM peringkat_obat
ORDER BY peringkat
LIMIT 10;