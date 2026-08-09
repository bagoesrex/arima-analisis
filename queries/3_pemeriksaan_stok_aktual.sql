SELECT
    kode_item,
    SUM(qty_available) AS stok_aktual,
    MAX(updated_at) AS pembaruan_terakhir
FROM stok_ditangan
GROUP BY kode_item
ORDER BY kode_item ASC
LIMIT 10;