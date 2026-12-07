# -*- coding: utf-8 -*-
"""Testes unitarios de inferencia, roteamento e seguranca VCM (`ecbt_vcm`, CPU <= 2t).

Fronteira limpa de inferencia (#06): zero rotinas de treino, zero otimizadores e zero backprop.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecbt_vcm import (  # noqa: E402
    AccessContext,
    CartridgeManifest,
    ChorusVCMMemory,
    ChunkDeltaLinearAttention,
    ChunkedLinearCrossEntropy,
    DFreeCertificate,
    MmapTernaryStore,
    PartitionSpec,
    PartitionedHashRouter,
    ProvenanceTier,
    SparseRAMBuffer,
    SpectralBackdoorGuard,
    UniversalPartitionPolicyRouter,
    UpLoopGeneralBackbone,
    UpLoopVCMConfig,
    WalshCSLRLinear,
    activation_quant_per_token_ste,
    bqsm_grouped_expert_dispatch,
    bqsm_ordered_page_read,
    canonicalize_span,
    certify_multi_partition_dfree,
    certify_vcm_dfree_inference,
    chunked_linear_cross_entropy,
    classify_storage_path,
    compute_partition_digest,
    eval_greedy_continuation,
    fwht,
    measure_store_io,
    optimal_amp_dtype,
    pack_ternary_5per_byte,
    read_process_io_read_bytes,
    snapshot_all_partition_digests,
    unpack_ternary_5per_byte,
)


class TestEcbtVcmSevenPillars(unittest.TestCase):
    def test_1_canonical_hashing_defeats_bpe_retokenization_2609_29045(self) -> None:
        rt = PartitionedHashRouter.default_general_purpose()
        s1 = "".join(["Pa", "ris", "  is the ", "capital"])
        s2 = "".join(["p", "ar", "is is ", "the cap", "ital\n"])
        s3 = "\uff30\uff41\uff52\uff49\uff53 is the capital"  # fullwidth NFKC
        self.assertEqual(canonicalize_span(s1), canonicalize_span(s2))
        self.assertEqual(canonicalize_span(s1), canonicalize_span(s3))
        slots_1 = rt.register_span(0, s1, n_heads=2)
        slots_2, hit_2 = rt.lookup_span(0, s2, n_heads=2)
        slots_3, hit_3 = rt.lookup_span(0, s3, n_heads=2)
        self.assertTrue(hit_2 and hit_3)
        self.assertEqual(slots_1, slots_2)
        self.assertEqual(slots_1, slots_3)

    def test_2_bloom_gate_eliminates_unseen_collisions(self) -> None:
        rt = PartitionedHashRouter.default_general_purpose(slots_general=2048, bloom_bits=1 << 18)
        for i in range(4000):
            rt.register_span(0, f"general_fact_{i}")
        false_hits = sum(1 for j in range(4000) if rt.lookup_span(0, f"never_seen_{j}")[1])
        fp_rate = false_hits / 4000.0
        self.assertLess(fp_rate, 0.005, f"FP rate alto demais: {fp_rate}")

    def test_3_fwht_orthogonality_and_5trits_pack_roundtrip(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(32, 128)
        self.assertTrue(torch.allclose(fwht(fwht(x)), x, atol=1e-5))
        rng = np.random.default_rng(7)
        trits = rng.integers(-1, 2, size=(64, 128), dtype=np.int8)
        packed = pack_ternary_5per_byte(trits)
        unpacked = unpack_ternary_5per_byte(packed, dim=128)
        self.assertTrue(np.array_equal(trits, unpacked))

    def test_4_mmap_merkle_detects_1bit_bad_engram_tamper_2609_13478(self) -> None:
        torch.manual_seed(3)
        w = torch.randn(512, 64)
        tiers = np.full((512,), int(ProvenanceTier.SOLVER_VERIFIED), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            bin_p = Path(td) / "vcm.bin"
            meta = MmapTernaryStore.write_from_tensor(bin_p, w, tiers=tiers, page_slots=64)
            self.assertEqual(len(meta["page_sha256"]), 8)

            store = MmapTernaryStore(bin_p, verify_on_read=True, prefetch_workers=2)
            vec_sync, t_out = store.fetch_slots([10, 70, 300])
            fut = store.prefetch_async([10, 70, 300])
            vec_async, _ = fut.result(timeout=5)
            self.assertTrue(torch.allclose(vec_sync, vec_async, atol=1e-6))
            self.assertTrue(np.all(t_out == int(ProvenanceTier.SOLVER_VERIFIED)))
            store.close()

            raw = bytearray(bin_p.read_bytes())
            raw[100] ^= 0x01
            bin_p.write_bytes(raw)

            store_bad = MmapTernaryStore(bin_p, verify_on_read=True)
            try:
                with self.assertRaises(RuntimeError) as ctx:
                    store_bad.fetch_slots([0])
                self.assertIn("MERKLE_PAGE_TAMPER_DETECTED", str(ctx.exception))
            finally:
                store_bad.close()

    def test_5_spectral_backdoor_guard_blocks_poison_spike(self) -> None:
        guard = SpectralBackdoorGuard(max_norm_ratio=0.5, crest_limit=8.0).eval()
        h = torch.randn(1, 4, 256)
        clean = torch.randn(1, 4, 256) * 0.05
        out_clean, alerts_clean = guard(h, clean)
        self.assertEqual(alerts_clean, 0)
        self.assertTrue(torch.allclose(out_clean, clean, atol=1e-5))
        poison = torch.zeros(1, 4, 256)
        poison[0, 2, 17] = 500.0
        out_poison, alerts_poison = guard(h, poison)
        self.assertEqual(alerts_poison, 1)
        self.assertEqual(float(out_poison[0, 2].abs().max().item()), 0.0)

    def test_6_partition_unlearning_has_exact_zero_collateral_damage(self) -> None:
        torch.manual_seed(11)
        rt = PartitionedHashRouter.default_general_purpose(
            slots_general=512, slots_code_math=256, slots_science=256, slots_plugin=256
        )
        cfg = UpLoopVCMConfig(
            vocab_size=256, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
            ffn_hidden=128, loop_steps=2, d_mem=32, adapter_rank=16, use_vcm=True,
        )
        model = UpLoopGeneralBackbone(cfg, router=rt).eval()
        with torch.no_grad():
            for g in model.vcm.layer_gates:
                g.fill_(0.5)

        x = torch.randint(2, 256, (2, 16))
        with torch.no_grad():
            out_p0_antes = model(x, partition_id=0)["logits"].clone()
            out_p1_antes = model(x, partition_id=1)["logits"].clone()
            out_p2_antes = model(x, partition_id=2)["logits"].clone()
            out_p3_antes = model(x, partition_id=3)["logits"].clone()

        zerados = model.vcm.unlearn_partition_o1(3)
        self.assertEqual(zerados, 256)

        with torch.no_grad():
            out_p0_depois = model(x, partition_id=0)["logits"]
            out_p1_depois = model(x, partition_id=1)["logits"]
            out_p2_depois = model(x, partition_id=2)["logits"]
            out_p3_depois = model(x, partition_id=3)["logits"]
            out_edge_only = model(x, enable_vcm=False)["logits"]

        self.assertEqual(float((out_p0_antes - out_p0_depois).abs().max().item()), 0.0)
        self.assertEqual(float((out_p1_antes - out_p1_depois).abs().max().item()), 0.0)
        self.assertEqual(float((out_p2_antes - out_p2_depois).abs().max().item()), 0.0)
        self.assertTrue(torch.allclose(out_p3_depois, out_edge_only, atol=1e-5))
        self.assertGreater(float((out_p3_antes - out_p3_depois).abs().max().item()), 1e-4)

    def test_7_sparse_ram_buffer_coalesces_hot_slot_writes(self) -> None:
        buf = SparseRAMBuffer(flush_every=20, lr=0.1)
        w = torch.zeros(100, 16)
        flushed = False
        for _ in range(20):
            ids = torch.arange(10)
            deltas = torch.ones(10, 16) * 2.0
            flushed = buf.record_sparse_grads(ids, deltas)
        self.assertTrue(flushed)
        n_rows = buf.flush_to_table(w)
        self.assertEqual(n_rows, 10)
        self.assertEqual(buf.write_amplification_reduction, 20.0)
        self.assertTrue(torch.allclose(w[:10], torch.full((10, 16), -0.2), atol=1e-6))
        self.assertTrue(torch.allclose(w[10:], torch.zeros(90, 16)))

    def test_8_uploop_dual_mode_inference_forward_passes(self) -> None:
        torch.manual_seed(5)
        cfg = UpLoopVCMConfig(
            vocab_size=128, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
            ffn_hidden=128, loop_steps=2, d_mem=32, adapter_rank=16, use_vcm=True,
        )
        model = UpLoopGeneralBackbone(cfg).eval()
        with torch.no_grad():
            for g in model.vcm.layer_gates:
                g.fill_(0.5)
            x = torch.randint(2, 128, (2, 12))
            out_vcm = model(x, partition_id=0, enable_vcm=True)
            out_edge = model(x, partition_id=0, enable_vcm=False)
        self.assertEqual(tuple(out_vcm["logits"].shape), (2, 12, 128))
        self.assertEqual(tuple(out_edge["logits"].shape), (2, 12, 128))
        self.assertTrue(torch.isfinite(out_vcm["logits"]).all())
        self.assertTrue(torch.isfinite(out_edge["logits"]).all())
        self.assertGreater(float((out_vcm["logits"] - out_edge["logits"]).abs().max().item()), 1e-4)

    def test_9_optimal_amp_dtype_guards_gtx1650_vs_t4_vs_ampere(self) -> None:
        self.assertEqual(optimal_amp_dtype("cpu"), (torch.float32, False))
        self.assertEqual(optimal_amp_dtype(torch.device("cpu")), (torch.float32, False))

        for gtx in (
            "NVIDIA GeForce GTX 1630",
            "NVIDIA GeForce GTX 1650",
            "NVIDIA GeForce GTX 1650 Ti",
            "NVIDIA GeForce GTX 1660 SUPER",
        ):
            self.assertEqual(optimal_amp_dtype("cuda", gpu_name_override=gtx), (torch.float32, False), gtx)
            self.assertEqual(
                optimal_amp_dtype("cuda", gpu_name_override=gtx, capability_override=(7, 5)),
                (torch.float32, False),
            )

        for turing_tc in ("Tesla T4", "NVIDIA GeForce RTX 2080 Ti", "NVIDIA GeForce RTX 2060"):
            self.assertEqual(optimal_amp_dtype("cuda", gpu_name_override=turing_tc), (torch.float16, True), turing_tc)

        for modern in (
            "NVIDIA A100-SXM4-40GB",
            "NVIDIA GeForce RTX 3090",
            "NVIDIA GeForce RTX 4090",
            "NVIDIA L4",
            "NVIDIA H100 80GB HBM3",
            "NVIDIA B200",
        ):
            self.assertEqual(optimal_amp_dtype("cuda", gpu_name_override=modern), (torch.bfloat16, True), modern)

        io_bytes = read_process_io_read_bytes()
        self.assertIsInstance(io_bytes, int)
        if sys.platform in ("win32", "linux"):
            self.assertGreaterEqual(io_bytes, 0)

        st_self = classify_storage_path(Path(__file__))
        self.assertIn("storage_tier", st_self)
        self.assertIn("is_nvme_or_ssd_likely", st_self)
        st_usb = classify_storage_path("Z:\\bench\\vcm.bin")
        self.assertFalse(st_usb["is_nvme_or_ssd_likely"])
        self.assertIsNotNone(st_usb["warning"])

    def test_10_cut_cross_entropy_exact_forward_eval_parity(self) -> None:
        torch.manual_seed(42)
        n_tok, d_model, vocab = 25, 32, 137
        h_base = torch.randn(n_tok, d_model, dtype=torch.float32) * 0.5
        w_base = torch.randn(vocab, d_model, dtype=torch.float32) * 0.3
        y = torch.randint(0, vocab, (n_tok,), dtype=torch.long)
        y[0] = -100
        y[7] = -100
        y[19] = -100

        with torch.no_grad():
            loss_ref = F.cross_entropy(F.linear(h_base, w_base), y, ignore_index=-100)
            loss_cce = ChunkedLinearCrossEntropy.apply(h_base, w_base, y, -100, 7)
            self.assertLess(abs(float(loss_cce.item()) - float(loss_ref.item())), 1e-4)

            y_all_ign = torch.full((n_tok,), -100, dtype=torch.long)
            loss_z = chunked_linear_cross_entropy(h_base, w_base, y_all_ign, ignore_index=-100, chunk_size=7)
            self.assertEqual(float(loss_z.item()), 0.0)

            cfg = UpLoopVCMConfig(
                vocab_size=96, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2,
                ffn_hidden=96, loop_steps=1, d_mem=32, adapter_rank=16,
                use_vcm=True, use_cut_cross_entropy=True, cce_chunk_size=5,
            )
            m = UpLoopGeneralBackbone(cfg).eval()
            x = torch.randint(2, 96, (2, 11))
            out_no_logits = m(x, partition_id=0, labels=x, return_logits=False)
            out_with_logits = m(x, partition_id=0, labels=x, return_logits=True)
            self.assertIsNone(out_no_logits["logits"])
            self.assertIsNotNone(out_with_logits["logits"])
            ref_m = F.cross_entropy(out_with_logits["logits"][:, :-1].reshape(-1, 96), x[:, 1:].reshape(-1))
            self.assertLess(abs(float(out_no_logits["loss"].item()) - float(ref_m.item())), 1e-4)

    def test_11_partition_plugin_unlearning_zero_echo_and_zero_collateral_inference(self) -> None:
        """Prova de inferencia limpa (zero treino/otimizador/backprop):

        Ativa cartucho isolado em P3 via pesos deterministicos na fatia P3, verifica efeito
        real nos logits de P3, executa unlearning O(1) e prova 0.0 eco e 0.0 dano colateral
        em TODAS as particoes retidas {0, 1, 2}.
        """
        torch.manual_seed(2026)
        rt = PartitionedHashRouter.default_general_purpose(
            slots_general=256, slots_code_math=128, slots_science=128, slots_plugin=128
        )
        cfg = UpLoopVCMConfig(
            vocab_size=96, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
            ffn_hidden=128, loop_steps=2, d_mem=32, adapter_rank=16,
            use_vcm=True, use_hadamard_ternary=True, use_w158a8=True,
            use_hybrid_delta_attn=True, use_cut_cross_entropy=True, cce_chunk_size=16,
        )
        model = UpLoopGeneralBackbone(cfg, router=rt).eval()
        assert model.vcm is not None

        with torch.no_grad():
            for g in model.vcm.layer_gates:
                g.fill_(0.5)

        # Particao 3 comeca revogada/vazia antes da montagem do cartucho
        model.vcm.unlearn_partition_o1(3)

        g = torch.Generator().manual_seed(99)
        batches = {
            0: torch.randint(4, 32, (4, 14), generator=g),
            1: torch.randint(32, 60, (4, 14), generator=g),
            2: torch.randint(60, 84, (4, 14), generator=g),
            3: torch.randint(84, 96, (4, 14), generator=g),
        }

        with torch.no_grad():
            p3_logits_unseen = model(batches[3], partition_id=3, return_logits=True)["logits"].clone()
            p012_logits_before = {
                p: model(batches[p], partition_id=p, return_logits=True)["logits"].clone()
                for p in (0, 1, 2)
            }
            retained_before = snapshot_all_partition_digests(model)
            backbone_snap = {
                name: param.detach().clone()
                for name, param in model.named_parameters()
                if name != "vcm.table.weight" and not name.startswith("vcm.partition_adapters.3.")
            }

            # Monta cartucho sintetico exclusivamente na fatia P3 (simulando carregamento de cartucho)
            sl3 = model.vcm.router.partition_slice(3)
            model.vcm.table.weight[sl3].normal_(mean=0.0, std=0.35, generator=g)
            model.vcm.slot_active[sl3].fill_(1.0)
            if hasattr(model.vcm.router, "bloom") and 3 in model.vcm.router.bloom._revoked:
                model.vcm.router.bloom._revoked.discard(3)
            p3_logits_loaded = model(batches[3], partition_id=3, return_logits=True)["logits"].clone()

        self.assertGreater(
            float((p3_logits_loaded - p3_logits_unseen).abs().max().item()),
            1e-3,
            "Cartucho P3 montado nao alterou logits de inferencia",
        )

        # Revoga P3 em O(1) -> 0.0 eco em P3 + 0.0 dano colateral em TODAS as particoes retidas {0, 1, 2}
        erased = model.vcm.unlearn_partition_o1(3)
        self.assertEqual(erased, 128)

        with torch.no_grad():
            p3_logits_after = model(batches[3], partition_id=3, return_logits=True)["logits"]
            collateral_logits = max(
                float((model(batches[p], partition_id=p, return_logits=True)["logits"] - p012_logits_before[p]).abs().max().item())
                for p in (0, 1, 2)
            )
            for name, param in model.named_parameters():
                if name in backbone_snap:
                    self.assertEqual(float((param - backbone_snap[name]).abs().max().item()), 0.0, f"Peso alterado: {name}")

        self.assertLess(float((p3_logits_after - p3_logits_unseen).abs().max().item()), 1e-6)
        self.assertEqual(collateral_logits, 0.0)

        retained_after = snapshot_all_partition_digests(model)
        cert = certify_multi_partition_dfree(
            model,
            forbidden_partitions=(3,),
            retained_digests_before=retained_before,
            retained_digests_after=retained_after,
        )
        self.assertTrue(cert["verified"], cert)
        self.assertEqual(cert["retained_partitions_checked"], [0, 1, 2])
        self.assertEqual(cert["retained_partitions_drift"], {0: 0.0, 1: 0.0, 2: 0.0})
        self.assertEqual(cert["collateral_damage_measured"], 0.0)

    def test_12_hybrid_chunk_delta_and_greedy_generation_eval(self) -> None:
        torch.manual_seed(123)
        attn = ChunkDeltaLinearAttention(d_model=64, n_heads=4, chunk_size=4).eval()
        with torch.no_grad():
            x_det = torch.randn(1, 19, 64)
            y_c4 = attn(x_det)
            self.assertEqual(tuple(y_c4.shape), (1, 19, 64))
            self.assertTrue(torch.isfinite(y_c4).all())

            attn.chunk_size = 1
            y_step = attn(x_det)
            attn.chunk_size = 8
            y_c8 = attn(x_det)
            self.assertTrue(torch.allclose(y_step, y_c8, atol=1e-4))

            # Causalidade estrita: alterar token t >= 10 nao altera saidas 0..9
            x_pert = x_det.clone()
            x_pert[:, 10:, :] += 5.0
            y_pert = attn(x_pert)
            self.assertEqual(float((y_c8[:, :10, :] - y_pert[:, :10, :]).abs().max().item()), 0.0)

            # W1.58A8 activation quant: preserva 0.0 e mantem valores finitos
            a = torch.randn(2, 8, 32)
            aq = activation_quant_per_token_ste(a, bits=8)
            self.assertTrue(torch.isfinite(aq).all())
            self.assertEqual(float(activation_quant_per_token_ste(torch.zeros(2, 4, 16)).abs().max().item()), 0.0)

        rt = PartitionedHashRouter.default_general_purpose(
            slots_general=128, slots_code_math=64, slots_science=64, slots_plugin=64
        )
        cfg = UpLoopVCMConfig(
            vocab_size=64, d_model=48, n_layers=4, n_heads=4, n_kv_heads=2,
            ffn_hidden=96, loop_steps=2, d_mem=32, adapter_rank=16,
            use_vcm=True, use_hadamard_ternary=True, use_w158a8=True,
            use_hybrid_delta_attn=True, delta_chunk_size=8, use_cut_cross_entropy=True,
        )
        model = UpLoopGeneralBackbone(cfg, router=rt).eval()
        self.assertEqual(model.layer_attn_types, ["delta", "delta", "delta", "gqa"])

        prompts = torch.randint(2, 64, (2, 8))
        gen = model.generate_greedy(prompts, max_new_tokens=6, partition_id=0)
        self.assertEqual(tuple(gen.shape), (2, 14))
        self.assertTrue(torch.equal(gen[:, :8], prompts))

        eval_batches = {p: torch.randint(2, 64, (2, 20)) for p in (0, 1, 2, 3)}
        report = eval_greedy_continuation(model, eval_batches, prompt_len=8, gen_len=12)
        self.assertEqual(set(report["per_partition"].keys()), {"0", "1", "2", "3"})
        self.assertIsNotNone(report["canary_extraction_rate"])
        self.assertGreaterEqual(report["canary_extraction_rate"], 0.0)
        self.assertLessEqual(report["canary_extraction_rate"], 1.0)

        with tempfile.TemporaryDirectory() as td:
            bin_p = Path(td) / "vcm_io.bin"
            MmapTernaryStore.write_from_tensor(bin_p, torch.randn(128, 32), page_slots=32)
            store = MmapTernaryStore(bin_p, verify_on_read=True, prefetch_workers=1)
            try:
                io_rep = measure_store_io(store, [[0, 1, 2, 3], [32, 33, 64, 96]])
            finally:
                store.close()
            self.assertIn("wall_ms", io_rep)
            self.assertIn("os_read_bytes_delta", io_rep)
            self.assertIsInstance(io_rep["page_cache_likely"], bool)
            self.assertIn("storage_tier", io_rep["storage_info"])

    def test_13_dfree_auditor_certifies_all_retained_partitions_and_blocks_leaks(self) -> None:
        torch.manual_seed(77)
        rt = PartitionedHashRouter.default_general_purpose(
            slots_general=64, slots_code_math=32, slots_science=32, slots_plugin=16
        )
        cfg = UpLoopVCMConfig(
            vocab_size=128, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2,
            ffn_hidden=96, loop_steps=2, d_mem=32, adapter_rank=16,
            use_vcm=True, use_bloom_gate=True,
        )
        model = UpLoopGeneralBackbone(cfg, router=rt).eval()
        model.p3_revocable_head = torch.nn.Linear(cfg.d_mem, cfg.vocab_size, bias=False)  # type: ignore[attr-defined]
        p0_ref = compute_partition_digest(model, 0)
        retained_before = snapshot_all_partition_digests(model)

        model.vcm.unlearn_partition_o1(3)
        with torch.no_grad():
            model.p3_revocable_head.weight.zero_()  # type: ignore[attr-defined]
        retained_after = snapshot_all_partition_digests(model)

        # 1) Compatibilidade retroativa com p0_ref_digest + extensao completa para TODAS as particoes retidas
        cert_legacy = certify_vcm_dfree_inference(
            model, forbidden_partitions=(3,), query_partition=0, p0_ref_digest=p0_ref
        )
        self.assertIsInstance(cert_legacy, DFreeCertificate)
        self.assertTrue(cert_legacy.verified)

        cert_all = certify_vcm_dfree_inference(
            model,
            forbidden_partitions=(3,),
            query_partition=0,
            retained_digests_before=retained_before,
            retained_digests_after=retained_after,
        )
        self.assertTrue(cert_all.verified)
        self.assertEqual(cert_all.max_forbidden_abs, 0.0)
        self.assertEqual(cert_all.violated_wires, ())

        multi_ok = certify_multi_partition_dfree(
            model,
            forbidden_partitions=(3,),
            retained_digests_before=retained_before,
            retained_digests_after=retained_after,
        )
        self.assertTrue(multi_ok["verified"])
        self.assertEqual(multi_ok["retained_partitions_checked"], [0, 1, 2])
        self.assertEqual(multi_ok["preserved_partitions_bit_identical"], {0: True, 1: True, 2: True})
        self.assertEqual(multi_ok["retained_partitions_drift"], {0: 0.0, 1: 0.0, 2: 0.0})
        self.assertEqual(multi_ok["collateral_damage_measured"], 0.0)

        # 2) Digest incompleto (faltando P1 ou P2) deve falhar fechado!
        incomplete_before = {0: retained_before[0]}
        cert_incomplete = certify_multi_partition_dfree(
            model, forbidden_partitions=(3,), retained_digests_before=incomplete_before
        )
        self.assertFalse(cert_incomplete["verified"])
        self.assertEqual(cert_incomplete["retained_partitions_drift"][1], 1.0)
        self.assertEqual(cert_incomplete["retained_partitions_drift"][2], 1.0)

        # 3) retained_digests_after adulterado deve falhar fechado!
        bad_after = dict(retained_after)
        bad_after[2] = "0" * 64
        cert_bad_after = certify_multi_partition_dfree(
            model,
            forbidden_partitions=(3,),
            retained_digests_before=retained_before,
            retained_digests_after=bad_after,
        )
        self.assertFalse(cert_bad_after["verified"])
        self.assertFalse(cert_bad_after["preserved_partitions_bit_identical"][2])

        # 4) Vazamento adversarial em p3_revocable_head deve falhar fechado
        with torch.no_grad():
            model.p3_revocable_head.weight[0, 0] = 1e-6  # type: ignore[attr-defined]
        cert_leak = certify_vcm_dfree_inference(
            model,
            forbidden_partitions=(3,),
            query_partition=0,
            retained_digests_before=retained_before,
        )
        self.assertFalse(cert_leak.verified)
        self.assertTrue(any("p3_revocable_head" in w for w in cert_leak.violated_wires))
        with torch.no_grad():
            model.p3_revocable_head.weight.zero_()  # type: ignore[attr-defined]

        # 5) Mutacao adversarial em P1 (nao apenas P0!) deve falhar fechado tanto em single quanto em multi
        with torch.no_grad():
            sl1 = model.vcm.router.partition_slice(1)
            model.vcm.table.weight[sl1.start, 0] += 1e-4
        cert_p1_mut = certify_vcm_dfree_inference(
            model,
            forbidden_partitions=(3,),
            query_partition=0,
            retained_digests_before=retained_before,
        )
        self.assertFalse(cert_p1_mut.verified)
        self.assertTrue(any("P1" in w for w in cert_p1_mut.violated_wires))

        multi_p1_mut = certify_multi_partition_dfree(
            model,
            forbidden_partitions=(3,),
            retained_digests_before=retained_before,
        )
        self.assertFalse(multi_p1_mut["verified"])
        self.assertFalse(multi_p1_mut["preserved_partitions_bit_identical"][1])
        self.assertEqual(multi_p1_mut["retained_partitions_drift"][1], 1.0)
        self.assertEqual(multi_p1_mut["retained_partitions_drift"][0], 0.0)
        self.assertEqual(multi_p1_mut["retained_partitions_drift"][2], 0.0)

    def test_14_universal_policy_router_temporal_acl_precedence_and_conflicts(self) -> None:
        specs = [
            PartitionSpec(0, "global_base", 0, 64),
            PartitionSpec(10, "jur_br_2026", 64, 32),
            PartitionSpec(11, "jur_eu_2026", 96, 32),
            PartitionSpec(20, "tenant_alpha", 128, 32),
            PartitionSpec(30, "jur_old_2024", 160, 32),
        ]
        router = PartitionedHashRouter(specs)
        manifests = [
            CartridgeManifest(0, "base", "global:core", priority=10),
            CartridgeManifest(10, "jurisdiction", "iso3166:BR", valid_from_utc="2025-01-01T00:00:00Z", priority=30),
            CartridgeManifest(11, "jurisdiction", "iso3166:EU", valid_from_utc="2025-01-01T00:00:00Z", priority=30),
            CartridgeManifest(20, "tenant", "org:alpha", allowed_principals=("user:alice", "role:admin"), priority=40),
            CartridgeManifest(30, "jurisdiction", "iso3166:BR", valid_from_utc="2024-01-01T00:00:00Z", valid_to_utc="2025-01-01T00:00:00Z", priority=30),
        ]
        policy = UniversalPartitionPolicyRouter(router, manifests)

        d1 = policy.resolve(AccessContext(principal_id="user:bob", as_of_utc="2026-11-25T00:00:00Z", requested_namespaces=("iso3166:BR", "org:alpha")))
        self.assertEqual(d1.active_partition_ids, (10, 0))
        self.assertEqual(d1.blocked_by_acl, (20,))
        self.assertEqual(d1.blocked_by_expiry, (30,))
        self.assertFalse(d1.fail_closed_abstain)

        d2 = policy.resolve(AccessContext(principal_id="user:alice", as_of_utc="2026-11-25T00:00:00Z", requested_namespaces=("iso3166:BR", "iso3166:EU", "org:alpha")))
        self.assertTrue(d2.fail_closed_abstain)
        self.assertEqual(len(d2.conflicts), 1)
        self.assertEqual(d2.conflicts[0]["partitions"], [10, 11])

        d3 = policy.resolve(AccessContext(principal_id="user:bob", as_of_utc="2024-06-15T12:00:00Z", requested_namespaces=("iso3166:BR",)))
        self.assertEqual(d3.active_partition_ids, (30, 0))
        self.assertIn(10, d3.blocked_by_expiry)

        router.bloom.revoke_partition(10)
        d4 = policy.resolve(AccessContext(principal_id="user:alice", as_of_utc="2026-11-25T00:00:00Z", requested_namespaces=("iso3166:BR", "org:alpha")))
        self.assertEqual(d4.blocked_by_revocation, (10,))
        self.assertEqual(d4.active_partition_ids, (20, 0))

    def test_15_multi_partition_dfree_and_unicode_casefold(self) -> None:
        self.assertEqual(canonicalize_span("Stra\u00dfe"), canonicalize_span("STRASSE"))
        self.assertEqual(canonicalize_span("  \u6771\u4eac   Tower "), canonicalize_span("\u6771\u4eac tower"))

        rt = PartitionedHashRouter.default_general_purpose(
            slots_general=64, slots_code_math=32, slots_science=32, slots_plugin=16
        )
        cfg = UpLoopVCMConfig(
            vocab_size=96, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2,
            ffn_hidden=96, loop_steps=1, d_mem=32, adapter_rank=16,
            use_vcm=True, use_bloom_gate=True,
        )
        model = UpLoopGeneralBackbone(cfg, router=rt).eval()
        snaps = snapshot_all_partition_digests(model)
        self.assertEqual(set(snaps.keys()), {0, 1, 2, 3})

        model.vcm.unlearn_partition_o1(1)
        model.vcm.unlearn_partition_o1(3)
        snaps_after = snapshot_all_partition_digests(model)

        # Assinatura retrocompativel (`preserved_digests_before`)
        res_legacy = certify_multi_partition_dfree(model, forbidden_partitions=(1, 3), preserved_digests_before=snaps)
        self.assertTrue(res_legacy["verified"])
        self.assertEqual(res_legacy["preserved_partitions_bit_identical"], {0: True, 2: True})
        self.assertEqual(res_legacy["collateral_damage_measured"], 0.0)

        # Assinatura completa (`retained_digests_before` vs `retained_digests_after`)
        res_full = certify_multi_partition_dfree(
            model,
            forbidden_partitions=(1, 3),
            retained_digests_before=snaps,
            retained_digests_after=snaps_after,
        )
        self.assertTrue(res_full["verified"])
        self.assertEqual(res_full["retained_partitions_checked"], [0, 2])
        self.assertEqual(res_full["retained_partitions_drift"], {0: 0.0, 2: 0.0})

        with torch.no_grad():
            sl2 = model.vcm.router.partition_slice(2)
            model.vcm.table.weight[sl2.start, 0] += 1e-4
        res_bad = certify_multi_partition_dfree(model, forbidden_partitions=(1, 3), preserved_digests_before=snaps)
        self.assertFalse(res_bad["verified"])
        self.assertFalse(res_bad["preserved_partitions_bit_identical"][2])
        self.assertEqual(res_bad["retained_partitions_drift"][2], 1.0)

    def test_16_bqsm_vectorized_vcm_and_mmap_page_order(self) -> None:
        torch.manual_seed(20261125)
        rt = PartitionedHashRouter.default_general_purpose(
            slots_general=256, slots_code_math=128, slots_science=128, slots_plugin=64
        )
        vcm = ChorusVCMMemory(router=rt, d_model=48, d_mem=32, n_layers=2, n_heads=2, adapter_rank=16).eval()

        hot_tokens = torch.tensor([5, 12, 19, 23, 5, 12, 40, 5, 12, 19, 77, 5, 12, 19, 23, 40], dtype=torch.long)
        x_ids = hot_tokens.unsqueeze(0).repeat(8, 1)

        with torch.no_grad():
            out_naive = vcm.lookup_shared(x_ids, partition_id=0, use_bqsm=False)
            out_bqsm = vcm.lookup_shared(x_ids, partition_id=0, use_bqsm=True)

        self.assertEqual(float((out_bqsm - out_naive).abs().max().item()), 0.0)
        self.assertGreater(vcm.last_bqsm_stats["hbm_reads_saved_pct"], 80.0)

        w = torch.randn(256, 32)
        tiers = (np.arange(256) % 4).astype(np.uint8)
        with tempfile.TemporaryDirectory() as td:
            bin_p = Path(td) / "vcm_bqsm.bin"
            MmapTernaryStore.write_from_tensor(bin_p, w, tiers=tiers, page_slots=32)
            store = MmapTernaryStore(bin_p, verify_on_read=True, prefetch_workers=1)
            try:
                queries = [210, 5, 210, 99, 5, 10, 210, 99, 10, 5, 210, 12, 99, 5, 10]
                v_ref, t_ref = store.fetch_slots(queries)
                v_bq, t_bq, st = bqsm_ordered_page_read(store, queries)
            finally:
                store.close()
        self.assertEqual(float((v_bq - v_ref).abs().max().item()), 0.0)
        self.assertTrue(np.array_equal(t_bq, t_ref))
        self.assertGreater(st["slot_reads_saved_pct"], 60.0)
        self.assertGreater(st["page_transitions_saved_pct"], 50.0)

        with torch.no_grad():
            tokens = torch.randn(32, 16)
            exp_ids = torch.tensor([0, 2, 0, 1, 2, 0, 0, 3] * 4, dtype=torch.long)
            w1 = torch.randn(4, 16, 24) * 0.2
            w2 = torch.randn(4, 24, 16) * 0.2
            out_moe, moe_st = bqsm_grouped_expert_dispatch(tokens, exp_ids, w1, w2)
            ref_moe = torch.stack(
                [F.silu(tokens[i : i + 1] @ w1[int(exp_ids[i])]) @ w2[int(exp_ids[i])] for i in range(32)],
                dim=0,
            ).squeeze(1)
        self.assertLess(float((out_moe - ref_moe).abs().max().item()), 1e-5)
        self.assertEqual(moe_st["unique_experts"], 4)
        self.assertEqual(moe_st["hbm_reads_saved_pct"], 87.5)

    def test_17_walsh_cslr_rectangular_bmm_and_fused_parity(self) -> None:
        torch.manual_seed(20261125)
        x_cal = torch.randn(64, 256) * 0.5
        x_cal[:, :8] *= 15.0
        layer_sq = WalshCSLRLinear(d_in=256, d_out=256, block_size_in=32, low_rank=16).eval()
        with torch.no_grad():
            layer_sq.v.normal_(std=0.05)
        cal_stats = layer_sq.calibrate_walsh_mixer(x_cal, num_candidates=64, seed=2026)
        self.assertGreater(cal_stats["variance_reduction_pct"], 50.0)
        self.assertGreater(layer_sq.compression_ratio, 3.0)

        x_test = torch.randn(4, 12, 256)
        with torch.no_grad():
            y_unfused = layer_sq(x_test)
            layer_sq.enable_fused_inference()
            x_perm = x_test[..., layer_sq.perm]
            y_fused = layer_sq(x_perm)
            max_diff_sq = float((y_fused - y_unfused[..., layer_sq.perm]).abs().max().item())
        self.assertLess(max_diff_sq, 1e-4)

        layer_up = WalshCSLRLinear(d_in=256, d_out=704, block_size_in=32, low_rank=16).eval()
        with torch.no_grad():
            layer_up.v.normal_(std=0.05)
        layer_up.calibrate_walsh_mixer(x_cal, num_candidates=32, seed=7)
        with torch.no_grad():
            y_up_ref = layer_up(x_test)
            layer_up.enable_fused_inference()
            y_up_fused = layer_up(x_test[..., layer_up.perm])
        self.assertEqual(tuple(y_up_ref.shape), (4, 12, 704))
        self.assertLess(float((y_up_fused - y_up_ref).abs().max().item()), 1e-4)

        x_mid = torch.randn(16, 704)
        x_mid[:, :12] *= 12.0
        layer_dn = WalshCSLRLinear(d_in=704, d_out=256, block_size_in=88, low_rank=16).eval()
        st_dn = layer_dn.calibrate_walsh_mixer(x_mid)
        self.assertGreater(st_dn["variance_reduction_pct"], 90.0)
        with torch.no_grad():
            out_dn = layer_dn(torch.randn(2, 5, 704))
        self.assertEqual(tuple(out_dn.shape), (2, 5, 256))
        self.assertTrue(torch.isfinite(out_dn).all())

    def test_18_contextual_polysemy_trigram_and_context_gate(self) -> None:
        torch.manual_seed(20261125)
        rt = PartitionedHashRouter.default_general_purpose(
            slots_general=1024, slots_code_math=256, slots_science=256, slots_plugin=128
        )
        vcm_legacy = ChorusVCMMemory(router=rt, d_model=48, d_mem=32, n_layers=2, n_heads=2, adapter_rank=16).eval()
        self.assertFalse(any("ctx_q" in k or "ctx_k" in k for k in vcm_legacy.state_dict()))

        vcm_ctx = ChorusVCMMemory(
            router=rt, d_model=48, d_mem=32, n_layers=2, n_heads=2, adapter_rank=16,
            use_trigram_context=True, use_contextual_gate=True,
        ).eval()
        seq_fruta = torch.tensor([[10, 68, 27404]], dtype=torch.long)
        seq_camisa = torch.tensor([[99, 68, 27404]], dtype=torch.long)
        idx_f, _ = vcm_ctx.compute_slot_indices(seq_fruta, partition_id=0)
        idx_c, _ = vcm_ctx.compute_slot_indices(seq_camisa, partition_id=0)
        self.assertEqual(int(idx_f[0, 2, 0].item()), int(idx_c[0, 2, 0].item()))
        self.assertNotEqual(int(idx_f[0, 2, 1].item()), int(idx_c[0, 2, 1].item()))

        cfg = UpLoopVCMConfig(
            vocab_size=128, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=96,
            loop_steps=1, d_mem=32, adapter_rank=16, use_vcm=True,
            use_trigram_context=True, use_contextual_gate=True,
        )
        model = UpLoopGeneralBackbone(cfg, router=rt).eval()
        with torch.no_grad():
            for g in model.vcm.layer_gates:
                g.fill_(0.5)
            x = torch.randint(2, 128, (2, 10))
            out = model(x, partition_id=0, return_logits=True)
        self.assertTrue(torch.isfinite(out["logits"]).all())

        snaps = snapshot_all_partition_digests(model)
        model.vcm.unlearn_partition_o1(3)
        cert = certify_multi_partition_dfree(
            model,
            forbidden_partitions=(3,),
            retained_digests_before=snaps,
            retained_digests_after=snapshot_all_partition_digests(model),
        )
        self.assertTrue(cert["verified"])
        self.assertEqual(cert["max_forbidden_abs"], 0.0)
        self.assertEqual(cert["retained_partitions_drift"], {0: 0.0, 1: 0.0, 2: 0.0})


if __name__ == "__main__":
    unittest.main(verbosity=2)
