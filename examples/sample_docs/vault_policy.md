# Gateway Polar-Edge Security and Failover Policy

**Gateway Polar-Edge** enforces Mutual TLS 1.3 and routes emergency circuit-breaker drain traffic according to **Runbook RB-409**.

Whenever circuit-breaker isolation triggers under Runbook RB-409, operators must bind the recovery drain socket to **emergency port 8642** with a 500-millisecond heartbeat interval.
