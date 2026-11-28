"""Deterministic offline benchmark datasets for multi-hop QA, prefix thrash, and NIAH scaling."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from rag_kv.pipeline import PromptAssembler
from rag_kv.types import AssembledPrompt, Chunk, Document


@dataclass(frozen=True)
class MultiHopCase:
    """One multi-hop RAG evaluation query requiring cross-chunk reasoning."""

    case_id: str
    question: str
    gold_answer: str
    supporting_doc_ids: list[str]


@dataclass(frozen=True)
class PrefixThrashCase:
    """One ordered retrieval query over the same chunk pool to test prefix cache hit rates."""

    case_id: str
    label: str
    chunk_order: list[int]
    question: str
    gold_answer: str


@dataclass(frozen=True)
class ScalingCase:
    """One context-length scaling benchmark prompt with a 2-hop cross-chunk needle."""

    target_length: int
    prompt: AssembledPrompt
    question: str
    gold_answer: str


def _pad_technical_doc(core: str, topic: str, repeat_hint: int = 3) -> str:
    """Expand a concise technical spec into a realistic ~350-450 token passage."""
    filler_blocks = [
        (
            f"Operational Background ({topic}): All cluster nodes operating under this specification "
            "emit telemetry frames at 10-second intervals over the internal control plane. Operators "
            "must verify checksum digests, clock skew bounds (< 2 ms NTP drift), and queue depth "
            "histograms before rotating active routing tables during scheduled maintenance windows."
        ),
        (
            f"Compliance and Audit Trail ({topic}): Configuration changes are persisted to the "
            "immutable ledger with SHA-256 manifest signatures. Automated canary validators inspect "
            "p99 tail latency, memory headroom, and backpressure watermarks across all regional zones "
            "prior to promoting a new configuration revision to primary production traffic."
        ),
        (
            f"Diagnostic Notes ({topic}): During transient packet bursts or cache eviction storms, "
            "schedulers prioritize deterministic fallback routes and emit structured warning events "
            "to the observability pipeline so on-call engineers can correlate cross-subsystem state."
        ),
    ]
    parts = [core.strip()] + filler_blocks[:repeat_hint]
    return "\n\n".join(parts)


def build_multihop_qa_dataset() -> tuple[list[Document], list[MultiHopCase]]:
    """Build a 20-document engineering corpus with 8 deterministic 2-hop/3-hop QA cases."""
    specs: list[tuple[str, str, str]] = [
        # Chain 1 (3-hop): Project Kestrel -> Cluster Borealis-4 -> Override Port 9472
        (
            "doc_01_kestrel",
            "Project Kestrel Deployment Mapping",
            _pad_technical_doc(
                "Project Kestrel is the internal codename for the real-time telemetry ingestion "
                "pipeline deployed exclusively on Cluster Borealis-4. All Kestrel intake workers "
                "route traffic according to the Borealis-4 hardware profile.",
                "Project Kestrel",
            ),
        ),
        (
            "doc_02_borealis4",
            "Cluster Borealis-4 Hardware Profile",
            _pad_technical_doc(
                "Cluster Borealis-4 runs the Titan-X9 network fabric and enforces Policy Tier "
                "OMEGA-7 for all bound workloads. Under Policy Tier OMEGA-7, workloads must follow "
                "the emergency failover port assignments defined in the OMEGA-7 specification.",
                "Borealis-4",
            ),
        ),
        (
            "doc_03_omega7",
            "Policy Tier OMEGA-7 Failover Spec",
            _pad_technical_doc(
                "Policy Tier OMEGA-7 mandates that any workload requiring emergency circuit-breaker "
                "isolation must bind its drain socket to emergency failover port 9472 with a "
                "heartbeat timeout of 450 milliseconds.",
                "Policy OMEGA-7",
            ),
        ),
        # Chain 2 (2-hop): Service Zephyr-DB -> Storage Engine AmberKV -> Compaction Cap 64 GB
        (
            "doc_04_zephyr",
            "Service Zephyr-DB Architecture",
            _pad_technical_doc(
                "Service Zephyr-DB serves low-latency feature vectors for online ranking. In "
                "production release v4.2, Zephyr-DB migrated its backing persistence layer to "
                "Storage Engine AmberKV across every shard.",
                "Zephyr-DB",
            ),
        ),
        (
            "doc_05_amberkv",
            "Storage Engine AmberKV Tuning",
            _pad_technical_doc(
                "Storage Engine AmberKV restricts concurrent background SSTable compaction memory "
                "to a strict compaction cap of 64 GB per host to prevent page-cache starvation "
                "during peak read bursts.",
                "AmberKV",
            ),
        ),
        # Chain 3 (3-hop): Incident INC-719 -> Region eu-central-2 -> Standby Vault VLT-308 -> Token 881420
        (
            "doc_06_inc719",
            "Postmortem INC-719 Summary",
            _pad_technical_doc(
                "Incident INC-719 occurred during a regional fiber cut in availability zone "
                "eu-central-2. Recovery runbooks for INC-719 specify that control-plane state "
                "must be restored from the designated standby vault of eu-central-2.",
                "INC-719",
            ),
        ),
        (
            "doc_07_eucentral2",
            "Region eu-central-2 Failover Topology",
            _pad_technical_doc(
                "Region eu-central-2 replicates all encrypted key-value snapshots to Standby Vault "
                "VLT-308. Direct operator recovery requires the quorum authorization code tied "
                "to Standby Vault VLT-308.",
                "eu-central-2",
            ),
        ),
        (
            "doc_08_vlt308",
            "Standby Vault VLT-308 Credentials",
            _pad_technical_doc(
                "Standby Vault VLT-308 enforces hardware-attested unlock verification and uses "
                "quorum authorization code 881420 during cold-start regional recovery drills.",
                "VLT-308",
            ),
        ),
        # Chain 4 (2-hop): Model Triton-Lite -> Quantization Group Size 128
        (
            "doc_09_tritonlite",
            "Model Triton-Lite Serving Profile",
            _pad_technical_doc(
                "The Triton-Lite inference pool uses the Q4-MXFP quantization profile for edge "
                "deployments in order to maximize memory-bandwidth utilization.",
                "Triton-Lite",
            ),
        ),
        (
            "doc_10_q4mxfp",
            "Q4-MXFP Quantization Profile",
            _pad_technical_doc(
                "The Q4-MXFP quantization profile packs 4-bit symmetric weights using a fixed "
                "quantization group size of 128 elements and fp16 per-group scales.",
                "Q4-MXFP",
            ),
        ),
        # Chain 5 (2-hop): Pipeline Meridian -> Queue Broker PulseMQ -> Max Batch 512
        (
            "doc_11_meridian",
            "Pipeline Meridian Dispatch Spec",
            _pad_technical_doc(
                "Pipeline Meridian handles asynchronous document indexing and dispatches all "
                "embedding jobs through Queue Broker PulseMQ.",
                "Meridian",
            ),
        ),
        (
            "doc_12_pulsemq",
            "Queue Broker PulseMQ Limits",
            _pad_technical_doc(
                "Queue Broker PulseMQ enforces a maximum consumer prefetch batch size of 512 "
                "messages per worker to bound memory usage under backpressure.",
                "PulseMQ",
            ),
        ),
        # Chain 6 (2-hop): Gateway Aegis-Edge -> Rate Limiter Token Bucket -> Burst Limit 2400 rps
        (
            "doc_13_aegis",
            "Gateway Aegis-Edge Ingress",
            _pad_technical_doc(
                "Gateway Aegis-Edge terminates external TLS connections and delegates per-tenant "
                "throttling to the Cobalt-TB rate limiter module.",
                "Aegis-Edge",
            ),
        ),
        (
            "doc_14_cobalttb",
            "Cobalt-TB Rate Limiter Parameters",
            _pad_technical_doc(
                "The Cobalt-TB rate limiter module caps single-tenant burst throughput at 2400 "
                "requests per second before returning HTTP 429.",
                "Cobalt-TB",
            ),
        ),
        # Chain 7 (2-hop): Scheduler Chronos-V2 -> Eviction Policy ARC-9 -> Idle TTL 1800s
        (
            "doc_15_chronos",
            "Scheduler Chronos-V2 Memory Manager",
            _pad_technical_doc(
                "Scheduler Chronos-V2 manages GPU KV-cache pages across tenants and delegates "
                "block reclamation to Eviction Policy ARC-9.",
                "Chronos-V2",
            ),
        ),
        (
            "doc_16_arc9",
            "Eviction Policy ARC-9 Specification",
            _pad_technical_doc(
                "Eviction Policy ARC-9 retains unreferenced cold KV blocks for an idle TTL of "
                "1800 seconds before flushing them to NVMe tier.",
                "ARC-9",
            ),
        ),
        # Chain 8 (2-hop): Monitor Watchtower -> Alert Sink PagerRelay -> Escalation SLA 12 min
        (
            "doc_17_watchtower",
            "Monitor Watchtower Alert Routing",
            _pad_technical_doc(
                "Monitor Watchtower tracks SLO burn rates and routes Sev-1 alerts through "
                "Alert Sink PagerRelay.",
                "Watchtower",
            ),
        ),
        (
            "doc_18_pagerrelay",
            "Alert Sink PagerRelay SLA",
            _pad_technical_doc(
                "Alert Sink PagerRelay enforces an automatic secondary escalation SLA of 12 "
                "minutes whenever a Sev-1 page remains unacknowledged.",
                "PagerRelay",
            ),
        ),
        # Distractors sharing terminology
        (
            "doc_19_distractor_borealis",
            "Cluster Borealis-3 Legacy Archive",
            _pad_technical_doc(
                "Legacy Cluster Borealis-3 used Policy Tier ALPHA-2 with emergency drain port "
                "7100 and was decommissioned in favor of Borealis-4. It used AmberKV-v1 with "
                "a 16 GB compaction cap.",
                "Borealis-3",
            ),
        ),
        (
            "doc_20_distractor_vaults",
            "Regional Vault Directory Overview",
            _pad_technical_doc(
                "Region us-west-1 replicates to Standby Vault VLT-104 (code 330912), while "
                "ap-northeast-1 replicates to VLT-220 (code 559011). Neither handles eu-central-2.",
                "Vault Directory",
            ),
        ),
    ]

    docs = [Document(doc_id=d_id, title=title, text=text) for d_id, title, text in specs]
    cases = [
        MultiHopCase(
            case_id="mh_1_kestrel",
            question="What emergency failover port must Project Kestrel bind its drain socket to?",
            gold_answer="9472",
            supporting_doc_ids=["doc_01_kestrel", "doc_02_borealis4", "doc_03_omega7"],
        ),
        MultiHopCase(
            case_id="mh_2_zephyr",
            question="What compaction memory cap per host applies to Service Zephyr-DB's storage engine?",
            gold_answer="64 GB",
            supporting_doc_ids=["doc_04_zephyr", "doc_05_amberkv"],
        ),
        MultiHopCase(
            case_id="mh_3_inc719",
            question="What quorum authorization code is needed to restore state for Incident INC-719?",
            gold_answer="881420",
            supporting_doc_ids=["doc_06_inc719", "doc_07_eucentral2", "doc_08_vlt308"],
        ),
        MultiHopCase(
            case_id="mh_4_triton",
            question="What quantization group size does the Triton-Lite inference pool use?",
            gold_answer="128",
            supporting_doc_ids=["doc_09_tritonlite", "doc_10_q4mxfp"],
        ),
        MultiHopCase(
            case_id="mh_5_meridian",
            question="What is the maximum prefetch batch size for Pipeline Meridian's queue broker?",
            gold_answer="512",
            supporting_doc_ids=["doc_11_meridian", "doc_12_pulsemq"],
        ),
        MultiHopCase(
            case_id="mh_6_aegis",
            question="What single-tenant burst throughput limit applies to Gateway Aegis-Edge?",
            gold_answer="2400 requests per second",
            supporting_doc_ids=["doc_13_aegis", "doc_14_cobalttb"],
        ),
        MultiHopCase(
            case_id="mh_7_chronos",
            question="What idle TTL does Scheduler Chronos-V2's eviction policy use for cold KV blocks?",
            gold_answer="1800 seconds",
            supporting_doc_ids=["doc_15_chronos", "doc_16_arc9"],
        ),
        MultiHopCase(
            case_id="mh_8_watchtower",
            question="What is the secondary escalation SLA for Sev-1 alerts routed by Monitor Watchtower?",
            gold_answer="12 minutes",
            supporting_doc_ids=["doc_17_watchtower", "doc_18_pagerrelay"],
        ),
    ]
    return docs, cases


def build_prefix_thrash_dataset() -> tuple[list[Chunk], list[PrefixThrashCase]]:
    """Build 8 realistic chunks and 6 query orderings illustrating prefix-cache thrashing."""
    docs, _ = build_multihop_qa_dataset()
    selected_docs = docs[:8]
    chunks: list[Chunk] = []
    for i, doc in enumerate(selected_docs):
        h = hashlib.sha256(doc.text.encode("utf-8")).hexdigest()
        chunks.append(
            Chunk(
                chunk_id=f"thrash_c{i}",
                doc_id=doc.doc_id,
                text=doc.text,
                chunk_hash=h,
                chunk_index=i,
            )
        )

    cases = [
        PrefixThrashCase(
            case_id="pt_0_cold",
            label="Cold baseline [0,1,2,3,4,5]",
            chunk_order=[0, 1, 2, 3, 4, 5],
            question="What emergency failover port must Project Kestrel bind its drain socket to?",
            gold_answer="9472",
        ),
        PrefixThrashCase(
            case_id="pt_1_prefix5",
            label="5/6 prefix match [0,1,2,3,4,6]",
            chunk_order=[0, 1, 2, 3, 4, 6],
            question="What compaction memory cap per host applies to Service Zephyr-DB's storage engine?",
            gold_answer="64 GB",
        ),
        PrefixThrashCase(
            case_id="pt_2_reversed",
            label="Reversed order [5,4,3,2,1,0]",
            chunk_order=[5, 4, 3, 2, 1, 0],
            question="What emergency failover port must Project Kestrel bind its drain socket to?",
            gold_answer="9472",
        ),
        PrefixThrashCase(
            case_id="pt_3_rotated",
            label="Front-rotated [1,2,3,4,5,0]",
            chunk_order=[1, 2, 3, 4, 5, 0],
            question="What compaction memory cap per host applies to Service Zephyr-DB's storage engine?",
            gold_answer="64 GB",
        ),
        PrefixThrashCase(
            case_id="pt_4_shuffled",
            label="Shuffled [3,0,5,2,4,1]",
            chunk_order=[3, 0, 5, 2, 4, 1],
            question="What emergency failover port must Project Kestrel bind its drain socket to?",
            gold_answer="9472",
        ),
        PrefixThrashCase(
            case_id="pt_5_front_insert",
            label="1-chunk front-insert [7,0,1,2,3,4]",
            chunk_order=[7, 0, 1, 2, 3, 4],
            question="What compaction memory cap per host applies to Service Zephyr-DB's storage engine?",
            gold_answer="64 GB",
        ),
    ]
    return chunks, cases


def _make_filler_chunk_text(idx: int, approx_tokens: int = 500) -> str:
    base = (
        f"Archive Section {idx:03d}: Distributed storage clusters maintain replicated log segments "
        "across independent fault domains. Each rack controller reports fan speed, voltage rails, "
        "NVMe wear leveling counters, and TCP retransmission rates every thirty seconds. "
        "Automated schedulers balance read replicas across zones to avoid thermal throttling "
        "and keep tail latency below service objectives. "
    )
    # ~50 tokens per repetition
    reps = max(2, approx_tokens // 55)
    return "\n".join(f"[{idx:03d}.{r:02d}] {base}" for r in range(reps))


def build_niah_scaling_dataset(
    assembler: PromptAssembler,
    target_lengths: list[int] | None = None,
) -> list[ScalingCase]:
    """Build deterministic multi-chunk NIAH prompts sized to target token lengths.

    Embeds a 2-hop cross-chunk needle (~45% depth and ~75% depth) so answering
    accurately requires cross-chunk attention rather than isolated chunk lookup.
    """
    lengths = target_lengths or [2048, 4096, 8192]
    question = "What emergency override token is required by Project AURORA-7?"
    gold_answer = "492817"

    needle_a_core = (
        "CRITICAL REGISTRY ENTRY: Project AURORA-7 is permanently bound to Vault Sector DELTA-9 "
        "for all cold-restart authorization procedures."
    )
    needle_b_core = (
        "VAULT AUTHORIZATION TABLE: Vault Sector DELTA-9 requires emergency override token "
        "492817 during automated failover verification."
    )

    overhead = len(assembler.prefix_tokens) + len(assembler.encode_query(question))

    cases: list[ScalingCase] = []
    for target_len in sorted(lengths):
        chunk_target_toks = min(500, max(80, target_len // 6))
        sample_chunk_toks = len(
            assembler.encode_chunk(_make_filler_chunk_text(0, approx_tokens=chunk_target_toks))
        )
        available = max(sample_chunk_toks, target_len - overhead)
        n_chunks = max(4, round(available / max(1, sample_chunk_toks)))
        pos_a = max(1, int(0.45 * n_chunks))
        pos_b = max(pos_a + 1, min(n_chunks - 1, int(0.75 * n_chunks)))

        chunks: list[Chunk] = []
        for idx in range(n_chunks):
            if idx == pos_a:
                text = _pad_technical_doc(
                    needle_a_core, f"Registry-{target_len}", repeat_hint=1 if target_len < 1500 else 3
                )
            elif idx == pos_b:
                text = _pad_technical_doc(
                    needle_b_core, f"Vault-{target_len}", repeat_hint=1 if target_len < 1500 else 3
                )
            else:
                text = _make_filler_chunk_text(idx + target_len, approx_tokens=chunk_target_toks)
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            chunks.append(
                Chunk(
                    chunk_id=f"niah_{target_len}_c{idx}",
                    doc_id=f"niah_{target_len}",
                    text=text,
                    chunk_hash=h,
                    chunk_index=idx,
                )
            )

        prompt = assembler.assemble(chunks, question)
        cases.append(
            ScalingCase(
                target_length=target_len,
                prompt=prompt,
                question=question,
                gold_answer=gold_answer,
            )
        )

    return cases
