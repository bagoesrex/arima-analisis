SELECT
    p.tanggal, pd.kode_item,
    MAX(pd.nama_item) AS nama_item, SUM(pd.jumlah) AS jumlah_penjualan
FROM penjualan AS p
INNER JOIN penjualan_detail AS pd
    ON p.no_resep = pd.no_resep
WHERE
    p.status_resep = 'selesai' AND pd.kode_item IS NOT NULL
    AND pd.jumlah IS NOT NULL AND pd.jumlah > 0
GROUP BY
    p.tanggal, pd.kode_item
ORDER BY
    p.tanggal ASC, pd.kode_item ASC
LIMIT 10;