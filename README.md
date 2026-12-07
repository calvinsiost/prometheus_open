# Prometheus / ProSys Open (`calvinsiost/prometheus_open`)

Codigo de inferencia *clean-room*, runtime nativo em Rust (`std`-only),
especificacao universal e verificadores deterministicos da familia
**Prometheus / ProSys** da **ECBYTS LTDA**, sob **GNU AGPL-3.0-only** com opcao
de **Licenca Comercial / Enterprise**.

> **Escopo (codigo apenas):** este repositorio contem exclusivamente o codigo de
> inferencia, o runtime Rust, a especificacao `SPEC_ECBT_UNIVERSAL_CORE.md` e os
> verificadores deterministicos. Pesos binarios futuros estao bloqueados para
> distribuicao publica aguardando deliberacao juridica especifica sobre AGPL-3.0
> secao 1 (*Corresponding Source*), modelo-base e patentes secao 11 (veja `MODEL_CARD.md`).

## Conteudo do Repositorio

- `ecbt_vcm/` - Pilares de memoria modular particionada (`Chorus-VCM`), roteador universal por escopo/vigencia/ACL (`UniversalPartitionPolicyRouter`), auditor `DFree(D) = 0.0` em todas as particoes retidas (`dfree_auditor.py`) e testes de inferencia (`test_ecbt_vcm.py`).
- `ecbt_runtime_rs/` - Runtime puro em Rust (`std`-only, zero crates externos) com formato `ECBTQ4` (`SHA-256`), modulo de referencia portatil forward-only (`a10_reference.py`), paridade real Rust vs PyTorch `< 1e-4` (`tests/fixtures/mini_a10_parity.json` + `model_a10.rs`) e exportador seguro (`--expected-sha256` obrigatorio, `io.BytesIO` zero-TOCTOU, `weights_only=True`).
- `ecbt_ai/` - Registro plugavel de verificadores (`verifier_registry.py`, `solver_engine.py`, `boolean_circuit_solver.py`) e utilitarios portaveis em `ecbt_common/` configurados via `PROMETHEUS_HOME`.
- `docs/SPEC_ECBT_UNIVERSAL_CORE.md`, `MODEL_CARD.md` e `pyproject.toml` - Especificacao arquitetural universal (incluindo `VCM-13T` como meta de arquitetura/roadmap), ficha tecnica e manifesto de dependencias.

## Configuracao Portavel (`PROMETHEUS_HOME`)

```bash
export PROMETHEUS_HOME=/caminho/para/prometheus_home
```

## Como Executar os Testes Locais (CPU <= 2 threads)

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest ecbt_vcm/test_ecbt_vcm.py
cd ecbt_runtime_rs && cargo check --offline && cargo test --offline -- --nocapture --test-threads=2
```

## Licenciamento e Conformidade

- Licenca aberta: **GNU AGPL-3.0-only** (`LICENSE`).
- **Interacao Remota em Rede (GNU AGPL-3.0 secao 13):** se voce modificar este
  software e permitir que usuarios interajam remotamente com a versao modificada
  por meio de uma rede de computadores, sua versao modificada deve oferecer de
  forma proeminente a todos esses usuarios acesso ao Codigo-Fonte Correspondente
  (*Corresponding Source*) sob a mesma licenca `AGPL-3.0-only`. Modificacoes
  privadas estritamente locais, sem interacao remota em rede com usuarios nem
  distribuicao, nao disparam a obrigacao da secao 13.
- Licenciamento Dual Comercial/Enterprise e trava de pesos: `LICENSE-DUAL.md`.
- Governanca: `CLA.md` (v2.0 com SHA-256), `TRADEMARKS.md`, `SECURITY.md`, `NOTICE`, `SBOM.cdx.json`, `MODEL_CARD.md`, `pyproject.toml`, `.gitattributes`.
