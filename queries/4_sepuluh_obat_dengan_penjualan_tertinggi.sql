WITH rekap_penjualan AS (
    SELECT
        pd.kode_item,
        MAX(pd.nama_item) AS nama_item, SUM(pd.jumlah) AS total_penjualan
    FROM penjualan AS p
    INNER JOIN penjualan_detail AS pd
        ON p.no_resep = pd.no_resep
    WHERE
        p.status_resep = 'selesai' AND pd.kode_item IS NOT NULL
        AND pd.jumlah IS NOT NULL AND pd.jumlah > 0
    GROUP BY
        pd.kode_item
)
SELECT
    ROW_NUMBER() OVER (
        ORDER BY total_penjualan DESC
    ) AS peringkat, kode_item, nama_item, total_penjualan
FROM rekap_penjualan
ORDER BY
    total_penjualan DESC
LIMIT 10;