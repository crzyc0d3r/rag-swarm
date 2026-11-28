# Telemetry Storage and Compaction Notes

Historical metrics from Zone North-4 are compacted hourly into immutable Parquet partitions. Compaction workers are capped at 32 GB of resident heap memory to preserve page cache headroom for live dashboard queries.
