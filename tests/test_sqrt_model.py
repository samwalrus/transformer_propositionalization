"""Unit tests for Sparsemax, Entmax-1.5, SQRT permutation invariance, losses, and rule extraction."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sqrt_sd.data.synthetic import (
    generate_coreference_benchmark,
    generate_multisubtype_benchmark,
    generate_planted_k_benchmark,
)
from sqrt_sd.data.witemizer import (
    EDGE_FK_PARENT_TO_CHILD,
    serialize_relational_dataset,
)
from sqrt_sd.models.losses import (
    cost_sparsity_loss,
    description_diversity_loss,
    nuisance_conditioned_loss,
    perturbation_emm_loss,
    set_wracc_loss,
    slot_diversity_loss,
    wracc_loss,
)
from sqrt_sd.models.mdl import compute_subgroup_list_mdl, evaluate_mdl_addition
from sqrt_sd.models.rule_extraction import (
    RelationalClause,
    evaluate_relational_clause,
    extract_subgroup_rules,
)
from sqrt_sd.models.sparse_attn import entmax15, masked_sparse_normalize, sparsemax
from sqrt_sd.models.sqrt import SQRTConfig, SQRTModel


def test_sparsemax_and_entmax15_properties_and_gradcheck() -> None:
    torch.manual_seed(0)
    z = torch.randn(4, 7, dtype=torch.float64, requires_grad=True)

    p_sm = sparsemax(z, dim=-1)
    p_em = entmax15(z, dim=-1)

    # Valid probability simplex with genuine zeros
    assert torch.all(p_sm >= 0.0)
    assert torch.all(p_em >= 0.0)
    assert torch.allclose(p_sm.sum(dim=-1), torch.ones(4, dtype=torch.float64), atol=1e-6)
    assert torch.allclose(p_em.sum(dim=-1), torch.ones(4, dtype=torch.float64), atol=1e-6)
    assert (p_sm == 0.0).any()
    assert (p_em == 0.0).any()

    # Exact Jacobian verification via finite differences
    assert torch.autograd.gradcheck(sparsemax, (z,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(entmax15, (z,), eps=1e-6, atol=1e-4)


def test_masked_sparse_normalize_respects_padding() -> None:
    logits = torch.tensor([[1.0, 2.0, 100.0, 50.0]], dtype=torch.float32)
    mask = torch.tensor([[True, True, False, False]])
    for mode in ("softmax", "entmax15", "sparsemax"):
        probs = masked_sparse_normalize(logits, mask, mode=mode)
        assert torch.allclose(probs[:, 2:], torch.zeros(1, 2))
        assert torch.allclose(probs.sum(dim=-1), torch.ones(1), atol=1e-5)


def test_sqrt_permutation_invariance() -> None:
    """SQRT must produce identical memberships under arbitrary permutations of input witems."""
    torch.manual_seed(42)
    cfg = SQRTConfig(
        vocab_size=32,
        num_tables=3,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        num_subgroups=2,
        dropout=0.0,
        pooling_attn="entmax15",
        use_edge_bias=True,
    )
    model = SQRTModel(cfg)
    model.eval()

    bsz, m = 3, 10
    tok = torch.randint(1, 32, (bsz, m))
    tbl = torch.randint(0, 3, (bsz, m))
    mask = torch.ones((bsz, m), dtype=torch.bool)
    mask[:, -2:] = False
    tok[:, -2:] = 0
    tbl[:, -2:] = -1

    # Symmetric random edge matrix with self-edges on diagonal
    edge = torch.randint(0, 6, (bsz, m, m))
    edge = torch.triu(edge, diagonal=1)
    edge = edge + edge.transpose(1, 2)
    for i in range(m):
        edge[:, i, i] = 1

    out1 = model(tok, mask, edge_matrix=edge, table_ids=tbl)

    # Permute the valid tokens randomly (keeping padded positions at the end)
    perm = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3, 8, 9])
    tok_p = tok[:, perm]
    tbl_p = tbl[:, perm]
    mask_p = mask[:, perm]
    edge_p = edge[:, perm][:, :, perm]

    out2 = model(tok_p, mask_p, edge_matrix=edge_p, table_ids=tbl_p)
    assert torch.allclose(out1.memberships, out2.memberships, atol=1e-5)
    assert torch.allclose(out1.rollout_attn.sum(dim=-1), torch.ones(bsz, 2), atol=1e-5)


def test_perturbation_emm_loss_unique_maximum_at_true_subgroup() -> None:
    """Verify s_bar*(1-s_bar)*(beta_in - beta_out) peaks strictly at true subgroup S*."""
    rng = np.random.default_rng(0)
    n = 4000
    s_true = np.zeros(n, dtype=bool)
    s_true[:1000] = True
    rng.shuffle(s_true)

    t = np.ones(n, dtype=np.float32)
    for grp in (True, False):
        idx = np.where(s_true == grp)[0]
        t[idx[: len(idx) // 2]] = -1.0
    y = (0.2 * t + 2.0 * s_true.astype(np.float32) * t).astype(np.float32)

    y_t = torch.tensor(y)
    t_t = torch.tensor(t)

    loss_true, diff_true = perturbation_emm_loss(torch.tensor(s_true.astype(np.float32))[:, None], y_t, t_t)
    loss_comp, _ = perturbation_emm_loss(torch.tensor((~s_true).astype(np.float32))[:, None], y_t, t_t)
    rand_s = torch.tensor(rng.random(n).astype(np.float32))[:, None]
    loss_rand, _ = perturbation_emm_loss(rand_s, y_t, t_t)

    assert diff_true.item() == pytest.approx(2.0, abs=1e-2)
    # True subgroup score = 0.25 * 0.75 * 2.0 = 0.375 -> loss = -0.375
    assert loss_true.item() == pytest.approx(-0.375, abs=1e-2)
    assert loss_true.item() < loss_rand.item()
    assert loss_true.item() < loss_comp.item()


def test_other_losses_finite_and_differentiable() -> None:
    logits = torch.randn(32, 3, requires_grad=True)
    s = torch.sigmoid(logits)
    y = torch.randint(0, 2, (32,)).float()
    z = torch.randn(32, 2)
    rollout = torch.softmax(torch.randn(32, 3, 10), dim=-1)
    costs = torch.rand(32, 10)

    l1 = wracc_loss(s, y, logits=logits, bce_weight=0.1)
    l2, _, _ = nuisance_conditioned_loss(s, y - y.mean(), z, orth_weight=0.25)
    l3 = cost_sparsity_loss(rollout, costs)
    l4 = slot_diversity_loss(s)

    total = l1 + l2 + l3 + l4
    total.backward()
    assert torch.isfinite(total)
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))


def test_set_wracc_loss_gamma_regimes() -> None:
    """Verify DSSD set_wracc_loss matches CN2 (gamma=0), DSSD (gamma=0.5), and independent (gamma=1)."""
    y = torch.tensor([1.0, 1.0, 0.0, 0.0])  # mean = 0.5 -> +0.5 on pos, -0.5 on neg

    # Case A: Two disjoint slots covering pos 0 and pos 1 respectively
    s_disjoint = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    # Case B: Two identical overlapping slots both covering pos 0 only
    s_overlap = torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])

    # At gamma=0 (CN2, 0 overlap reward): disjoint strictly beats overlap (2x reward!)
    l_dis_0 = set_wracc_loss(s_disjoint, y, overlap_gamma=0.0).item()
    l_ovl_0 = set_wracc_loss(s_overlap, y, overlap_gamma=0.0).item()
    assert l_dis_0 == pytest.approx(2.0 * l_ovl_0, rel=1e-5)

    # At gamma=0.5 (DSSD): overlap earns 1 + 0.5 = 1.5 vs disjoint 2.0
    l_dis_half = set_wracc_loss(s_disjoint, y, overlap_gamma=0.5).item()
    l_ovl_half = set_wracc_loss(s_overlap, y, overlap_gamma=0.5).item()
    assert l_ovl_half == pytest.approx(0.75 * l_dis_half, rel=1e-5)

    # At gamma=1.0 (no overlap discount): disjoint and overlap score identically
    l_dis_1 = set_wracc_loss(s_disjoint, y, overlap_gamma=1.0).item()
    l_ovl_1 = set_wracc_loss(s_overlap, y, overlap_gamma=1.0).item()
    assert l_dis_1 == pytest.approx(l_ovl_1, rel=1e-5)

    # For K=1, set_wracc_loss equals standard wracc_loss for every gamma
    s_single = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
    w_ref = wracc_loss(s_single, y).item()
    for g in (0.0, 0.3, 0.5, 1.0):
        assert set_wracc_loss(s_single, y, overlap_gamma=g).item() == pytest.approx(w_ref, rel=1e-5)


def test_description_diversity_loss_behavior() -> None:
    tok = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])
    mask = torch.ones_like(tok, dtype=torch.bool)
    # Identical attention across 2 slots -> cosine^2 == 1.0
    r_same = torch.tensor([[[0.5, 0.5, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]]] * 2)
    # Disjoint attention across 2 slots -> cosine^2 == 0.0
    r_diff = torch.tensor([[[0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]]] * 2)
    assert description_diversity_loss(r_same, tok, mask, vocab_size=5).item() == pytest.approx(1.0, abs=1e-4)
    assert description_diversity_loss(r_diff, tok, mask, vocab_size=5).item() == pytest.approx(0.0, abs=1e-4)


def test_variable_bound_clause_evaluation_on_2hop_chain() -> None:
    """Hard evaluator must separate 2-hop positives from unlinked hard negatives with 100% accuracy."""
    ds = generate_coreference_benchmark(depth=2, n_entities=120, seed=19)
    ser = serialize_relational_dataset(ds, max_hops=3)

    clause = RelationalClause(
        variables=["r1", "w1"],
        var_tables={"r1": "relatives", "w1": "workplaces"},
        atom_literals=[
            ("r1", "relatives", "role", "mother", "relatives__role__mother"),
            ("w1", "workplaces", "org_type", "hospital", "workplaces__org_type__hospital"),
        ],
        fk_links=[("r1", "w1", EDGE_FK_PARENT_TO_CHILD)],
    )
    assert "fk(r1, w1)" in clause.format_clause()
    prolog = clause.format_prolog(head_name="subgroup_1", target_var="X")
    assert prolog.startswith("subgroup_1(X) :- ")
    assert "has_relatives(X, R1)" in prolog
    assert "relatives_role(R1, mother)" in prolog
    assert "has_workplaces(R1, W1)" in prolog
    assert "workplaces_org_type(W1, hospital)" in prolog
    assert prolog.endswith(".")
    matched = evaluate_relational_clause(
        clause, ser.vocab, ser.token_ids, ser.entity_ids, ser.edge_matrix, ser.attention_mask
    )
    np.testing.assert_array_equal(matched, ser.subgroup_mask)


def test_multisubtype_zero_unigram_leakage() -> None:
    ds = generate_multisubtype_benchmark(n_entities=200, seed=7)
    ser = serialize_relational_dataset(ds, max_hops=2)
    X = ser.to_unigram_count_matrix().toarray()
    vocab_no_pad = ser.vocab[1:]
    for w in (
        "relatives__role__mother",
        "relatives__occupation__doctor",
        "relatives__role__uncle",
        "relatives__occupation__pilot",
    ):
        assert np.all(X[:, vocab_no_pad.index(w)] == 1.0)


def test_mdl_accepts_signal_rejects_noise_and_duplicates() -> None:
    """MDL must accept genuine subgroups, reject random noise, and reject duplicate rules."""
    rng = np.random.default_rng(0)
    n = 1000
    true_mask = np.zeros(n, dtype=bool)
    true_mask[:200] = True
    y = np.zeros(n, dtype=int)
    y[:190] = 1  # strong true subgroup (95% pos vs ~1% background)
    y[200:210] = 1

    clause = RelationalClause(
        variables=["r1"],
        var_tables={"r1": "relatives"},
        atom_literals=[
            ("r1", "relatives", "role", "mother", "relatives__role__mother"),
            ("r1", "relatives", "occupation", "doctor", "relatives__occupation__doctor"),
        ],
    )
    # 1. Real subgroup must yield large positive compression gain
    acc, gain, mdl_after = evaluate_mdl_addition([], [], clause, true_mask, y, vocab_size=50)
    assert acc is True
    assert gain > 200.0
    assert mdl_after.num_rules == 1

    # 2. Exact duplicate rule covers 0 new examples -> must be rejected!
    acc_dup, gain_dup, _ = evaluate_mdl_addition(
        [clause], [true_mask], clause, true_mask, y, vocab_size=50
    )
    assert acc_dup is False
    assert gain_dup <= 0.0

    # 3. Random noise mask on pure-noise y -> must be rejected!
    y_noise = (rng.random(n) < 0.25).astype(int)
    rand_mask = rng.random(n) < 0.20
    acc_noise, gain_noise, _ = evaluate_mdl_addition([], [], clause, rand_mask, y_noise, vocab_size=50)
    assert acc_noise is False
    assert gain_noise <= 0.0


def test_planted_k_benchmark_regimes() -> None:
    for k in (0, 1, 2, 3):
        ds = generate_planted_k_benchmark(k_true=k, n_entities=200, seed=10 + k)
        assert ds.schema.ground_truth["k_true"] == k
        assert len(ds.schema.ground_truth["planted_rules"]) == k
        if k == 0:
            assert ds.tables["target"]["is_subgroup"].sum() == 0
        else:
            assert ds.tables["target"]["is_subgroup"].sum() > 0


def test_nuisance_orth_shift_invariant_in_logits() -> None:
    """Shift-invariant logit orthogonality must exert zero gradient on an additive slot_bias."""
    from sqrt_sd.models.losses import nuisance_conditioned_loss

    torch.manual_seed(0)
    raw = torch.randn(64, 1)
    bias = torch.tensor([0.0], requires_grad=True)
    logits = raw + bias
    s = torch.sigmoid(logits)
    z = torch.randn(64, 3)
    r = torch.randn(64)
    _, _, orth = nuisance_conditioned_loss(s, r, z, orth_weight=0.1, logits=logits)
    orth.backward()
    assert bias.grad is not None
    assert abs(float(bias.grad.item())) < 1e-6


def test_cross_table_wordification_and_aggregates_and_corr_emm() -> None:
    """Smoke & property tests for cross-table Wordification, complex aggregates, and Correlation EMM."""
    from sqrt_sd.data.synthetic import (
        generate_aggregate_avg_benchmark,
        generate_aggregate_count_benchmark,
        generate_correlation_emm_benchmark,
    )
    from sqrt_sd.data.witemizer import wordification_feature_matrix
    from sqrt_sd.models.losses import correlation_emm_loss

    # 1. Cross-table Wordification emits __FK__ features across 3 tables
    ds_d2 = generate_coreference_benchmark(depth=2, n_entities=40, seed=7)
    _, v_xt = wordification_feature_matrix(ds_d2, word_att_length=2, cross_table=True)
    assert any("__FK__" in w for w in v_xt)

    # 2. Aggregate benchmarks & hybrid pooling forward pass
    for ds_agg in (
        generate_aggregate_count_benchmark(n_entities=80, seed=7),
        generate_aggregate_avg_benchmark(n_entities=80, seed=7),
    ):
        ser = serialize_relational_dataset(ds_agg, max_hops=2)
        cfg = SQRTConfig(
            vocab_size=len(ser.vocab),
            num_tables=len(ser.table_vocab),
            d_model=16,
            n_heads=2,
            n_layers=1,
            d_ff=32,
            pooling_agg="hybrid",
        )
        m = SQRTModel(cfg)
        out = m(
            torch.as_tensor(ser.token_ids[:8], dtype=torch.long),
            torch.as_tensor(ser.attention_mask[:8], dtype=torch.bool),
            edge_matrix=torch.as_tensor(ser.edge_matrix[:8], dtype=torch.long),
            table_ids=torch.as_tensor(ser.table_ids[:8], dtype=torch.long),
        )
        assert out.memberships.shape == (8, 1)
        assert out.agg_weights is not None and out.agg_weights.shape == (1, 3)

    # 3. Correlation EMM benchmark & differentiable loss
    ds_ce = generate_correlation_emm_benchmark(n_entities=200, rho_in=0.9, rho_out=0.0, seed=7)
    ser_ce = serialize_relational_dataset(ds_ce, max_hops=2)
    s_true = torch.as_tensor(ser_ce.subgroup_mask[:, None].astype(np.float32))
    loss_c, diff_c = correlation_emm_loss(
        s_true,
        torch.as_tensor(ser_ce.y, dtype=torch.float32),
        torch.as_tensor(ser_ce.treatment, dtype=torch.float32),
        direction="higher",
    )
    assert float(diff_c.item()) > 0.65
    assert float(loss_c.item()) < -0.10


def test_explicit_prop_dssd_ssdpp_and_metagol_ilp() -> None:
    """Verify explicit two-stage Prop->DSSD, Prop->SSD++, Noisy Popper-ILP, and real Metagol."""
    from sqrt_sd.baselines.sd_and_ilp import (
        run_metagol_ilp,
        run_noisy_popper_ilp,
        run_prop_then_dssd,
        run_prop_then_ssdpp,
    )

    ds = generate_coreference_benchmark(depth=1, n_entities=120, n_distractor_attrs=2, seed=11)
    tr = np.arange(80, dtype=np.int64)
    te = np.arange(80, 120, dtype=np.int64)

    dssd = run_prop_then_dssd(ds, tr, te, prop_method="word_cross_n2", num_subgroups=2)
    assert dssd["prop_feature_dim"] > 0
    assert dssd["top1_test_wracc"] > 0.10

    ssd = run_prop_then_ssdpp(ds, tr, te, prop_method="word_cross_n2", k_max=3)
    assert ssd["num_subgroups_found"] >= 1
    assert ssd["top1_test_wracc"] > 0.10

    pp = run_noisy_popper_ilp(ds, tr, te, max_hops=1)
    assert pp["test_wracc"] > 0.10

    mg = run_metagol_ilp(ds, tr, te, max_clauses=4, max_train_examples=40, timeout_sec=10, seed=11)
    assert mg["status"] in ("ok", "unavailable")
    if mg["status"] == "ok":
        assert mg["test_wracc"] > 0.10
        assert "target(" in mg["program"]


def test_coref_3way_inclusion_exclusion_and_var_cardinality_aggregates() -> None:
    """Verify shortcut-free 3-way co-ref zero Cross2 signal & variable-cardinality COUNT."""
    from sqrt_sd.baselines.official_baselines import (
        run_official_pysubgroup,
        run_pyg_rgcn_baseline,
    )
    from sqrt_sd.data.synthetic.aggregates import generate_aggregate_count_benchmark
    from sqrt_sd.data.synthetic.coreference import generate_coref_3way_benchmark
    from sqrt_sd.models.aggregate_rule_extraction import extract_and_evaluate_hard_rule

    # 1. Inclusion-exclusion 3-way co-ref: Cross2->DSSD must get ~0 WRAcc
    ds3 = generate_coref_3way_benchmark(n_entities=200, n_distractor_attrs=1, seed=42)
    tr = np.arange(140, dtype=np.int64)
    te = np.arange(140, 200, dtype=np.int64)
    res_x2 = run_official_pysubgroup(ds3, tr, te, prop_method="word_cross_n2", num_subgroups=2)
    assert abs(res_x2["top1_test_wracc"]) < 0.08

    # 2. Variable-cardinality COUNT: child counts must truly vary across entities,
    #    and executable conditional-aggregate Prolog extractor recovers exact rule
    ds_cnt = generate_aggregate_count_benchmark(
        n_entities=160, variable_cardinality=True, seed=7
    )
    counts_per_acct = ds_cnt.tables["orders"].groupby("account_id").size()
    assert counts_per_acct.nunique() > 3

    tr2 = np.arange(120, dtype=np.int64)
    te2 = np.arange(120, 160, dtype=np.int64)
    res_ca = run_official_pysubgroup(ds_cnt, tr2, te2, prop_method="cond_agg", num_subgroups=2)
    assert res_ca["top1_test_wracc"] > 0.12

    ser_cnt = serialize_relational_dataset(ds_cnt, max_hops=2)
    y_all = ds_cnt.tables["accounts"]["y"].to_numpy().astype(np.float32)
    # Give oracle soft predictions + attention on true order witems to test extractor end-to-end
    rollout = np.zeros((len(y_all), 1, ser_cnt.token_ids.shape[1]), dtype=np.float32)
    w_ids = {
        ser_cnt.vocab.index("orders__channel__wire"),
        ser_cnt.vocab.index("orders__status__flagged"),
    }
    for i in range(len(y_all)):
        hits = np.isin(ser_cnt.token_ids[i], list(w_ids))
        rollout[i, 0, hits] = 1.0 / max(1, int(hits.sum()))
    tr_out = {"memberships": y_all[tr2, None], "rollout_attn": rollout[tr2]}
    te_out = {"memberships": y_all[te2, None], "rollout_attn": rollout[te2]}
    hard = extract_and_evaluate_hard_rule(
        ds_cnt,
        ser_cnt,
        tr2,
        te2,
        tr_out,
        te_out,
        slot=0,
        allow_aggregates=True,
    )
    assert hard.rule_type == "cond_count"
    assert "aggregate_all(count," in hard.prolog
    assert hard.test_wracc > 0.15

    # 3. Official PyG R-GCN smoke test
    rgcn = run_pyg_rgcn_baseline(
        ser_cnt, tr2[:90], tr2[90:], te2, hidden_dim=16, num_layers=2, epochs=5, seed=7
    )
    assert rgcn["backend"] == "official_pyg_rgcn"
    assert np.isfinite(rgcn["test_wracc"])


def test_relsq_gnn_and_boosted_covering_smoke() -> None:
    """Verify RelSQ-GNN single-slot, causal occlusion extraction, and boosted MDL covering."""
    from sqrt_sd.models.relsq_gnn import (
        train_relsq_gnn_boosted_list,
        train_relsq_gnn_single_slot,
    )

    ds = generate_coreference_benchmark(depth=1, n_entities=120, seed=11)
    ser = serialize_relational_dataset(ds, max_hops=2)
    tr = np.arange(72, dtype=np.int64)
    va = np.arange(72, 96, dtype=np.int64)
    te = np.arange(96, 120, dtype=np.int64)

    res = train_relsq_gnn_single_slot(
        ds,
        ser,
        tr,
        va,
        te,
        d_model=24,
        n_layers=2,
        pooling_agg="existential",
        epochs=12,
        batch_size=32,
        lr=4e-3,
        seed=11,
    )
    assert res["num_params"] > 0
    assert np.isfinite(res["hard_test_wracc"])
    assert "subgroup_1(X) :- " in res["prolog"]

    boost = train_relsq_gnn_boosted_list(
        ds,
        ser,
        tr,
        va,
        te,
        k_max=2,
        d_model=24,
        n_layers=2,
        pooling_agg="existential",
        epochs=8,
        batch_size=32,
        lr=4e-3,
        seed=11,
    )
    assert 0 <= boost["k_found"] <= 2
    assert np.isfinite(boost["list_union_test_wracc"])


def test_neurosymbolic_baselines_smoke() -> None:
    """Verify Official Google NLM, PyTorch dILP, and Official Syflow run cleanly."""
    from sqrt_sd.baselines.neurosymbolic_baselines import (
        run_dilp_baseline,
        run_official_nlm_baseline,
        run_official_syflow_baseline,
    )

    ds = generate_coreference_benchmark(depth=1, n_entities=100, seed=13)
    ser = serialize_relational_dataset(ds, max_hops=2)
    tr = np.arange(60, dtype=np.int64)
    va = np.arange(60, 80, dtype=np.int64)
    te = np.arange(80, 100, dtype=np.int64)

    nlm = run_official_nlm_baseline(ser, tr, va, te, depth=2, hidden_dim=8, epochs=4, seed=13)
    assert nlm["backend"] == "official_google_nlm"
    assert np.isfinite(nlm["test_wracc"])

    dilp = run_dilp_baseline(ser, tr, va, te, n_steps=2, n_invented=4, epochs=6, seed=13)
    assert dilp["backend"] == "dilp_pytorch"
    assert np.isfinite(dilp["hard_test_wracc"])
    assert "dilp_target(X) :- " in dilp["prolog"]

    syf = run_official_syflow_baseline(ds, tr, te, prop_method="word_cross_n2", epochs=10, seed=13)
    assert syf["backend"] == "official_syflow_and_finder"
    assert np.isfinite(syf["top1_test_wracc"])


def test_segs_genomics_and_hedwig_smoke() -> None:
    """Verify SEGS ontology & PPI genomics generators and SEGS + Official Hedwig baselines."""
    from sqrt_sd.baselines.segs_hedwig import (
        run_official_hedwig_baseline,
        run_segs_baseline,
    )
    from sqrt_sd.data.segs_genomics import (
        generate_segs_ontology_benchmark,
        generate_segs_ppi_relational_benchmark,
    )

    ds_ont = generate_segs_ontology_benchmark(n_genes=180, seed=21)
    tr = np.arange(120, dtype=np.int64)
    te = np.arange(120, 180, dtype=np.int64)
    segs_res = run_segs_baseline(ds_ont, tr, te)
    assert segs_res["backend"] == "segs_2008"
    assert segs_res["top1_test_wracc"] > 0.03

    hed_res = run_official_hedwig_baseline(ds_ont, tr, te, beam=8, depth=2, timeout_sec=15)
    assert hed_res["backend"] == "official_hedwig_0.3.1"
    assert np.isfinite(hed_res["top1_test_wracc"])

    ds_ppi = generate_segs_ppi_relational_benchmark(n_genes=180, seed=22)
    assert "ppi_partners" in ds_ppi.tables
    assert ds_ppi.tables["genes"]["y"].mean() > 0.05


def test_gsea_and_gene_set_segs_baseline() -> None:
    """Verify exact weighted-KS GSEA (Subramanian 2005) and gene-set SEGS."""
    from sqrt_sd.baselines.gsea_baseline import compute_weighted_ks_es, run_preranked_gsea
    from sqrt_sd.baselines.segs_hedwig import run_segs_on_gene_sets

    genes = [f"G{i}" for i in range(200)]
    scores = np.linspace(3.0, -3.0, 200)
    y = np.zeros(200, dtype=np.int64)
    y[:40] = 1
    gene_sets = {
        "TRUE_PATHWAY": set(genes[:25]),
        "NOISE_PATHWAY": set(genes[60:100]),
        "COFACTOR_SET": set(genes[:35] + genes[100:120]),
    }

    es_true, _ = compute_weighted_ks_es(scores, np.array([g in gene_sets["TRUE_PATHWAY"] for g in genes]))
    assert es_true > 0.85

    res = run_preranked_gsea(genes, scores, gene_sets, min_size=10, max_size=100, n_perm=100, seed=7)
    assert res["results"][0]["term"] == "TRUE_PATHWAY"
    assert res["results"][0]["nes"] > 1.5

    tr = np.arange(0, 200, 2)
    te = np.arange(1, 200, 2)
    segs_res = run_segs_on_gene_sets(genes, y, gene_sets, tr, te, max_conjuncts=2, min_support=8)
    assert segs_res["top1_test_wracc"] > 0.08


def test_4way_coreference_benchmark_marginals_matched() -> None:
    """Verify 4-table 4-way parity has identical 1-, 2-, and 3-way marginals across pos and neg."""
    import pandas as pd
    from sqrt_sd.data.synthetic.coreference import generate_4way_coreference_benchmark

    ds = generate_4way_coreference_benchmark(n_entities=80, n_distractor_attrs=0, seed=7)
    y = ds.tables["target"]["y"].to_numpy()
    assert abs(float(y.mean()) - 0.25) < 0.05

    # Join full 4-table chains per entity and check every 3-way tuple count matches
    r = ds.tables["relatives"]
    w = ds.tables["workplaces"]
    p = ds.tables["projects"]
    g = ds.tables["grants"]
    merged = (
        r.merge(w, on="rel_id")
        .merge(p, on="work_id")
        .merge(g, on="proj_id")
    )
    pos_ids = set(ds.tables["target"].loc[ds.tables["target"]["y"] == 1, "target_id"])
    neg_ids = set(ds.tables["target"].loc[ds.tables["target"]["y"] == 0, "target_id"])
    e_pos = next(iter(pos_ids))
    e_neg = next(iter(neg_ids))

    # Map each column to its target-signal binary indicator (0-bits sample from background pools)
    sig = pd.DataFrame(
        {
            "target_id": merged["target_id"],
            "a": (merged["role"] == "mother").astype(int),
            "b": (merged["dept"] == "oncology").astype(int),
            "c": (merged["domain"] == "genomics").astype(int),
            "d": (merged["status"] == "funded").astype(int),
        }
    )
    sub_pos = sig[sig["target_id"] == e_pos]
    sub_neg = sig[sig["target_id"] == e_neg]
    assert len(sub_pos) == len(sub_neg) == 15

    cols = ["a", "b", "c", "d"]
    # Every 3-way marginal distribution of the target indicators must be identical
    for drop_idx in range(4):
        keep = [c for i, c in enumerate(cols) if i != drop_idx]
        c_pos = sub_pos.groupby(keep).size().sort_index()
        c_neg = sub_neg.groupby(keep).size().sort_index()
        assert c_pos.equals(c_neg)

    # Full 4-way positive witness (mother, oncology, genomics, funded) exists ONLY in positives
    wit = (sig["a"] == 1) & (sig["b"] == 1) & (sig["c"] == 1) & (sig["d"] == 1)
    assert set(sig.loc[wit, "target_id"]) == pos_ids


def test_count_unsolvable_avg_benchmark_properties() -> None:
    """Verify 2x2 XOR conditional AVG benchmark balances COUNT, RELAGGS, and 1-condition AVG."""
    from sqrt_sd.data.synthetic.aggregates import generate_count_unsolvable_avg_benchmark

    ds = generate_count_unsolvable_avg_benchmark(n_entities=200, seed=11)
    tgt = ds.tables[ds.schema.target_table]
    pk = ds.schema.tables[ds.schema.target_table].primary_key
    orders = ds.tables["orders"]
    y = tgt["y"].to_numpy()
    assert abs(float(y.mean()) - 0.25) < 0.05

    # Every account must have exactly 5 orders in each of the 4 (channel, status) cells
    for ch in ("wire", "card"):
        for st in ("flagged", "clear"):
            cell = orders[(orders["channel"] == ch) & (orders["status"] == st)]
            counts = cell.groupby(pk).size()
            assert (counts == 5).all() and len(counts) == len(tgt)

    # Variable total cardinality (21..25 due to 1..5 (ach, clear) filler orders)
    tot_counts = orders.groupby(pk).size()
    assert tot_counts.min() >= 21 and tot_counts.max() <= 25 and tot_counts.nunique() >= 4

    # Unconditional MAX/MIN/AVG on non-filler orders are matched across positives and negatives
    non_filler = orders[orders["channel"] != "ach"]
    for fn in ("mean", "max", "min"):
        vals = non_filler.groupby(pk)["amount_num"].agg(fn).reindex(tgt[pk]).to_numpy()
        assert abs(float(vals[y == 1].mean()) - float(vals[y == 0].mean())) < 15.0

    # Single-condition AVG(|wire) and AVG(|flagged) are ~400.0 with negligible pos-vs-neg difference
    for mask_cond in (orders["channel"] == "wire", orders["status"] == "flagged"):
        sub_avg = orders[mask_cond].groupby(pk)["amount_num"].mean().reindex(tgt[pk]).to_numpy()
        assert abs(float(sub_avg[y == 1].mean()) - float(sub_avg[y == 0].mean())) < 15.0
        assert abs(float(sub_avg.mean()) - 400.0) < 10.0

    # Only 2-condition AVG(amount_num | wire, flagged) separates positives (>= 400) from negatives (< 400)
    wf = orders[(orders["channel"] == "wire") & (orders["status"] == "flagged")]
    cond_avg = wf.groupby(pk)["amount_num"].mean().reindex(tgt[pk]).to_numpy()
    assert cond_avg[y == 1].min() >= 400.0
    assert cond_avg[y == 0].max() < 400.0


def test_quantitative_numeric_column_guard() -> None:
    """Categorical identifier codes (atomtype, bondtype, id) must be excluded from conditional AVG."""
    from sqrt_sd.models.aggregate_rule_extraction import is_quantitative_numeric_column

    vals = np.linspace(1.0, 100.0, 20)
    assert is_quantitative_numeric_column("atomtype", vals) is False
    assert is_quantitative_numeric_column("bond_type", vals) is False
    assert is_quantitative_numeric_column("driver_id", vals) is False
    assert is_quantitative_numeric_column("category_code", vals) is False
    assert is_quantitative_numeric_column("binary_flag", np.array([0.0, 1.0] * 10)) is False
    assert is_quantitative_numeric_column("amount_num", vals) is True
    assert is_quantitative_numeric_column("n_in_edges", np.array([0.0, 1.0, 2.0, 3.0, 4.0] * 3)) is True


def test_relsq_gnn_aggr_readout_and_extractor_ablations_smoke() -> None:
    """Verify RelSQ-GNN explicit aggr/readout flags, validation pruning, and extractor ablations."""
    from sqrt_sd.models.relsq_gnn import train_relsq_gnn_single_slot

    ds = generate_coreference_benchmark(depth=1, n_entities=120, seed=19)
    ser = serialize_relational_dataset(ds, max_hops=2)
    tr = np.arange(72, dtype=np.int64)
    va = np.arange(72, 96, dtype=np.int64)
    te = np.arange(96, 120, dtype=np.int64)

    for aggr, readout in (("add", "max"), ("mean", "max_attn")):
        r = train_relsq_gnn_single_slot(
            ds, ser, tr, va, te, d_model=16, n_layers=2, aggr=aggr, readout=readout, epochs=4, seed=19
        )
        assert np.isfinite(r["hard_test_wracc"])
        assert np.isfinite(r["soft_test_wracc"])
        assert "subgroup_1(X) :- " in r["prolog"]

    r_univ = train_relsq_gnn_single_slot(
        ds, ser, tr, va, te, d_model=16, n_layers=2, attribution_mode="univariate", epochs=1, seed=19
    )
    assert np.isfinite(r_univ["hard_test_wracc"])
    r_untr = train_relsq_gnn_single_slot(
        ds, ser, tr, va, te, d_model=16, n_layers=2, attribution_mode="untrained_occlusion", epochs=1, seed=19
    )
    assert np.isfinite(r_untr["hard_test_wracc"])


def test_row_entity_relsq_gnn_sparse_smoke() -> None:
    """Verify O(M) Row-Entity RelSQ-GNN builds sparse FK graphs without dense edge tensors and runs."""
    from sqrt_sd.models.row_entity_gnn import serialize_row_entity_dataset, train_row_entity_relsq_gnn

    ds = generate_coreference_benchmark(depth=2, n_entities=120, n_distractor_attrs=2, seed=17)
    rser = serialize_row_entity_dataset(ds, max_hops=3)
    assert len(rser.graphs) == 120
    # Verify O(M) FK edge count does not grow quadratically with attribute width
    g0 = rser.graphs[0]
    assert len(g0.fk_src) == len(g0.fk_dst)
    assert len(g0.fk_src) <= 4 * g0.num_rows

    tr = np.arange(72, dtype=np.int64)
    va = np.arange(72, 96, dtype=np.int64)
    te = np.arange(96, 120, dtype=np.int64)
    res = train_row_entity_relsq_gnn(
        ds, rser, tr, va, te, d_model=16, n_layers=2, epochs=5, batch_size=32, seed=17
    )
    assert res["vocab_size"] > 0
    assert np.isfinite(res["hard_test_wracc"])
    assert "subgroup_1(X) :- " in res["prolog"]


def test_word_cross_n4_and_uncapped_prefilter() -> None:
    """Verify 4-table Cross4 propositionalizer and uncapped WRAcc pre-filter solve 4-way parity."""
    from sqrt_sd.baselines.official_baselines import run_official_pysubgroup
    from sqrt_sd.data.synthetic.coreference import generate_4way_coreference_benchmark
    from sqrt_sd.data.witemizer import wordification_feature_matrix

    ds4 = generate_4way_coreference_benchmark(n_entities=160, n_distractor_attrs=0, seed=7)
    _, vocab4 = wordification_feature_matrix(ds4, word_att_length=4, max_hops=4, cross_table=True)
    assert any(w.count("__FK__") >= 3 for w in vocab4)

    tr = np.arange(112, dtype=np.int64)
    te = np.arange(112, 160, dtype=np.int64)
    res = run_official_pysubgroup(
        ds4,
        tr,
        te,
        prop_method="word_cross_n4",
        max_hops=4,
        max_features=None,
        wracc_prefilter_top=128,
        num_subgroups=1,
        depth=1,
    )
    assert res["top1_test_wracc"] > 0.14
    assert len(res["top1_test_mask"]) == len(te)


def test_numeric_literal_1to1_prolog_rendering() -> None:
    """Single-row 1-to-1 numeric child joins must render as numeric_literal (V =< theta), not avg_list."""
    import pandas as pd
    from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec
    from sqrt_sd.models.aggregate_rule_extraction import extract_and_evaluate_hard_rule

    rng = np.random.default_rng(5)
    n = 120
    score = rng.uniform(0.0, 20.0, size=n)
    y = (score <= 5.0).astype(int)
    schema = DatasetSchema(
        name="one_to_one_num",
        task_type="classification",
        target_table="items",
        target_column="y",
        tables={
            "items": TableSpec("items", "item_id", ["tier"]),
            "stats": TableSpec("stats", "stat_id", ["kind", "metric"]),
        },
        foreign_keys=[ForeignKey("stats", "item_id", "items", "item_id")],
    )
    items = pd.DataFrame({"item_id": np.arange(n), "tier": ["a"] * n, "y": y})
    stats = pd.DataFrame(
        {"stat_id": np.arange(n), "item_id": np.arange(n), "kind": ["main"] * n, "metric": score}
    )
    ds = RelationalDataset(schema=schema, tables={"items": items, "stats": stats})
    ser = serialize_relational_dataset(ds, max_hops=2)

    tr = np.arange(80, dtype=np.int64)
    te = np.arange(80, 120, dtype=np.int64)
    rollout = np.ones((n, 1, ser.token_ids.shape[1]), dtype=np.float32) / ser.token_ids.shape[1]
    tr_out = {"memberships": y[tr, None].astype(np.float32), "rollout_attn": rollout[tr]}
    te_out = {"memberships": y[te, None].astype(np.float32), "rollout_attn": rollout[te]}
    hard = extract_and_evaluate_hard_rule(
        ds, ser, tr, te, tr_out, te_out, slot=0, allow_aggregates=True
    )
    assert hard.rule_type == "numeric_literal"
    assert "avg_list" not in hard.prolog
    assert "=<" in hard.prolog
    assert hard.test_wracc > 0.14


def test_official_treeliker_hifi_smoke() -> None:
    """Verify official Java TreeLiker.jar (HiFi) executes cleanly if OpenJDK is available."""
    from sqrt_sd.baselines.official_baselines import run_official_treeliker

    ds = generate_coreference_benchmark(depth=1, n_entities=80, n_distractor_attrs=0, seed=11)
    tr = np.arange(56, dtype=np.int64)
    te = np.arange(56, 80, dtype=np.int64)
    res = run_official_treeliker(ds, tr, te, algorithm="hifi", timeout_sec=20)
    assert res["status"] in ("ok", "unavailable", "timeout")
    if res["status"] == "ok":
        assert res["prop_feature_dim"] > 0
        assert np.isfinite(res["top1_test_wracc"])
