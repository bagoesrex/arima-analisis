SELECT
    p.no_resep, p.tanggal,
    pd.kode_item, pd.nama_item, pd.jumlah, pd.subtotal,
    mh.satuan_stok, mh.harga_hna
FROM penjualan AS p
INNER JOIN penjualan_detail AS pd
    ON p.no_resep = pd.no_resep
LEFT JOIN master_harga AS mh
    ON pd.kode_item = mh.kode_item
WHERE
    p.status_resep = 'selesai' AND pd.kode_item IS NOT NULL
ORDER BY
    p.tanggal ASC, p.no_resep ASC, pd.id ASC
LIMIT 10;