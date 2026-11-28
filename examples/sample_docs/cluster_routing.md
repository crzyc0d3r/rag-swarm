# Cluster Routing and Deployment Architecture

Service **Helios-Ingest** is deployed across production nodes in **Zone North-4**. Under the v3.2 traffic routing policy, all Helios-Ingest telemetry streams must terminate at **Gateway Polar-Edge** before reaching downstream storage workers.

Operational telemetry frames are emitted every 15 seconds with CRC32C checksums, and node health probes verify NTP skew remains below 2 milliseconds prior to accepting traffic.
