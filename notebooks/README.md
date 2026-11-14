Exploration only. Import from the `wintrader` package; nothing in this folder is imported by it.
Read data through `wintrader.store.ParquetStore` and combine datasets with
`wintrader.store.point_in_time_join` so notebooks obey the same no-look-ahead rule.
