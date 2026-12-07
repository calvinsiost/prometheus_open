# -*- coding: utf-8 -*-
"""ecbt_vcm - Clean-Room General-Purpose Verified Conditional Memory (VCM-13T / VCM-M0 v2).

Licenca alvo: AGPL-3.0-only (implementacao 100% Sala Limpa, 0% copia legada).
Modelo fundacional de USO GERAL escalavel de 1,3B (M0) ate 13T parametros
(2,41 TB em BITCOS 1,485-bit) unificando 7 pilares cientificos + upgrades v2:
  1. Bloom-Gated Neural Shadow Zone (anti-colisao hash -> 0.0 exato em ineditos)
  2. Hash Canonico UTF-8 + Particionamento (derrota bypass BPE arXiv:2609.29045
     e entrega unlearning O(1) com dano colateral 0,0000 e zero eco Stage-2)
  3. Integridade Merkle SHA-256 por pagina + Portao Espectral Gram-Hadamard/THRTHR
     (derrota backdoors BadEngram arXiv:2609.13478)
  4. Rotacao Ortogonal Hadamard + Ternario Empacotado BITCOS W1.58A8 (arXiv:2609.16338)
  5. Tabela Unificada Chorus (arXiv:2611.23386) + Prefetch Deadline SlackTier
     (arXiv:2611.13413) em mmap NVMe com pool persistente + telemetria real de I/O do SO
  6. Tronco Hibrido Compacto (ChunkDeltaLinearAttention + GQA 3:1 + UpLoop 2610.25004)
     + Cut Cross-Entropy (zero grafo [N, V] em VRAM) + guarda AMP GTX 16xx/T4/Ampere
  7. Anexacao Incremental Stage-2 congelada (arXiv:2611.20415) + Buffer Esparso em RAM
"""
from __future__ import annotations

from .canonical_bloom import (
    PartitionSpec,
    PartitionedBloomGate,
    PartitionedHashRouter,
    canonicalize_span,
)
from .chorus_vcm import (
    ChorusVCMMemory,
    ChunkDeltaLinearAttention,
    ChunkedLinearCrossEntropy,
    SparseRAMBuffer,
    SpectralBackdoorGuard,
    UpLoopGeneralBackbone,
    UpLoopVCMConfig,
    chunked_linear_cross_entropy,
)
from .eval_generation import (
    eval_canary_unlearning_greedy,
    eval_greedy_continuation,
)
from .hadamard_bitcos import (
    MmapTernaryStore,
    ProvenanceTier,
    activation_quant_per_token_ste,
    fwht,
    measure_store_io,
    pack_ternary_5per_byte,
    quantize_hadamard_ternary,
    unpack_ternary_5per_byte,
)
from .hardware_amp import (
    classify_storage_path,
    optimal_amp_dtype,
    read_process_io_read_bytes,
)
from .dfree_auditor import (
    DFreeCertificate,
    certify_multi_partition_dfree,
    certify_stage2_grad_dfree,
    certify_vcm_dfree_inference,
    compute_partition_digest,
    snapshot_all_partition_digests,
)
from .bqsm_dispatch import (
    bqsm_grouped_expert_dispatch,
    bqsm_ordered_page_read,
    bqsm_unique_lookup_vcm,
)
from .walsh_cslr import WalshCSLRLinear
from .universal_policy import (
    AccessContext,
    CartridgeManifest,
    PolicyDecision,
    ScopeKind,
    UniversalPartitionPolicyRouter,
)

__all__ = [
    "canonicalize_span",
    "PartitionSpec",
    "PartitionedBloomGate",
    "PartitionedHashRouter",
    "optimal_amp_dtype",
    "read_process_io_read_bytes",
    "classify_storage_path",
    "ProvenanceTier",
    "fwht",
    "pack_ternary_5per_byte",
    "unpack_ternary_5per_byte",
    "quantize_hadamard_ternary",
    "activation_quant_per_token_ste",
    "MmapTernaryStore",
    "measure_store_io",
    "SpectralBackdoorGuard",
    "SparseRAMBuffer",
    "ChunkedLinearCrossEntropy",
    "chunked_linear_cross_entropy",
    "ChunkDeltaLinearAttention",
    "ChorusVCMMemory",
    "UpLoopVCMConfig",
    "UpLoopGeneralBackbone",
    "eval_greedy_continuation",
    "eval_canary_unlearning_greedy",
    "DFreeCertificate",
    "certify_vcm_dfree_inference",
    "compute_partition_digest",
    "certify_stage2_grad_dfree",
    "ScopeKind",
    "CartridgeManifest",
    "AccessContext",
    "PolicyDecision",
    "UniversalPartitionPolicyRouter",
    "snapshot_all_partition_digests",
    "certify_multi_partition_dfree",
    "bqsm_unique_lookup_vcm",
    "bqsm_ordered_page_read",
    "bqsm_grouped_expert_dispatch",
    "WalshCSLRLinear",
]
