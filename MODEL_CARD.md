# MODEL CARD - Prometheus / ProSys (`calvinsiost/prometheus_open`)

- **Mantenedor:** ECBYTS LTDA (CNPJ `68.538.915/0001-99`)
- **Escopo deste repositorio:** Exclusivamente **codigo de inferencia, runtime nativo Rust, especificacao universal (`SPEC_ECBT_UNIVERSAL_CORE.md`) e verificadores deterministicos** (nenhum peso binario distribuido; zero rotinas de treino/otimizacao no pacote publico).
- **Licenca do Codigo:** Dual Licensing - **GNU AGPL-3.0-only** + **Licenca Comercial / Enterprise ECBYTS** (veja `LICENSE` e `LICENSE-DUAL.md`).
- **Especificacao Arquitetural:** `docs/SPEC_ECBT_UNIVERSAL_CORE.md`.

## 1. Arquitetura do Motor e Metas de Escala

- **Nucleo Modular (`ecbt_vcm/`):** memoria particionada `Chorus-VCM`, roteamento
  multi-escopo com ACL/RBAC e vigencia temporal (`UniversalPartitionPolicyRouter`),
  filtro canonico `Bloom-Gate`, quantizacao `Hadamard-BITCOS`, compressao
  `Walsh-CSLR` e despacho `BQSM`.
- **Runtime Nativo em Rust (`ecbt_runtime_rs/`):** runtime puro em Rust
  (`std`-only, 0 crates externos) com formato binario `ECBTQ4` verificado por
  `SHA-256`, conversor portatil autocontido (`a10_reference.py` + `export_pt_to_ecbtq4.py`)
  com `--expected-sha256` obrigatorio, leitura unica em memoria (`io.BytesIO`,
  zero TOCTOU) e `weights_only=True`.
- **Paridade Rust vs PyTorch Executada em Teste Obrigatorio:** o teste
  `model_a10::tests::pytorch_vs_rust_mini_a10_parity` carrega obrigatoriamente o
  fixture sintetico deterministico `ecbt_runtime_rs/tests/fixtures/mini_a10_parity.json`
  (`d=64`, `seed=20261125`, zero pesos treinados) gerado pelo forward-only
  `a10_reference.py` e exige tolerancia estrita `< 1e-4` em `hidden`, `logits` e
  decode incremental com `KV cache` (desvio maximo FP32 medido `< 1e-6`,
  `q4_logits_cosine_sim > 0.99`), falhando imediatamente caso o fixture falte ou divirja.
- **Verificadores Plugaveis (`ecbt_ai/`):** `VerifierRegistry`, motor matematico
  AST seguro (`solver_engine.py`) e circuitos logicos (`boolean_circuit_solver.py`).
- **Escala `VCM-13T` (Meta de Arquitetura / Roadmap):** `13T` representa
  exclusivamente uma **meta de arquitetura e roadmap futuro** para memoria
  particionada em NVMe, nunca um modelo ou checkpoint ja entregue.

## 2. Separacao Estrita: Geracao Neural vs Verificadores (`DEC-6A`)

Toda saida produzida pela pilha declara explicitamente sua proveniencia:

- **`CHECKED`:** resultado calculado ou provado por verificador deterministico
  externo ao modelo neural (ex.: `solver_engine.py`, `boolean_circuit_solver.py`).
- **`GROUNDED`:** resposta ancorada em cartucho assinado com prova `Merkle + DFree`.
- **`PROSE`:** geracao puramente neural, sujeita a erro e sem garantia deterministica.

A avaliacao tecnica separa estritamente a taxa de acerto puramente neural (`PROSE`)
da taxa de acerto da pilha com ferramentas/verificadores (`CHECKED`), sem misturar
metricas nem extrapolar resultados de verificadores para o nucleo neural.

## 3. Garantia Estrutural `DFree(D) = 0.0` em Todas as Particoes Retidas (Unlearning O(1))

Para qualquer conjunto de particoes revogadas ou nao autorizadas `D`, o auditor
`ecbt_vcm/dfree_auditor.py` (`certify_vcm_dfree_inference` e `certify_multi_partition_dfree`)
certifica em tempo de execucao (coberto por testes unitarios em `ecbt_vcm/test_ecbt_vcm.py`) que:

- contribuicao maxima das particoes revogadas `D` nos pesos ativos, `slot_active`,
  `Bloom-Gate`, `partition_adapters` e modulos anexados = `0.0` (`DFree(D) = 0.0`,
  `support(out) intersection D = empty`);
- **todas as particoes retidas auditadas** fora de `D` (comparadas via
  `retained_digests_before` vs `retained_digests_after` e digests ao vivo) mantem
  digest `SHA-256` bit-identico apos a revogacao (`drift == 0.0` em cada particao
  retida, `collateral_damage == 0.0`), falhando fechado se qualquer particao retida
  sofrer mutacao ou faltar na auditoria.

## 4. Governanca de Dados e Sala Limpa

- **0% `cc-by-nc`:** nenhum conjunto de dados com clausula nao comercial e
  admitido no pipeline comercial/aberto da familia Prometheus/ProSys.
- **Sala Limpa (`G2 = 0`):** separacao estrita entre treino, validacao e
  benchmarks fechados, sem segredos e sem PII.

## 5. Trava Juridica sobre Pesos Binarios Futuros (#03)

Pesos binarios futuros (`.pt`, `.pth`, `.bin`, `.ecbtq4`, `.gguf`, `.safetensors`)
estao **bloqueados para distribuicao publica** aguardando decisao juridica especifica
da ECBYTS LTDA sobre a aplicacao da **GNU AGPL-3.0 secao 1 (*Corresponding Source*)**,
proveniencia de modelo-base e **clausula de patentes (secao 11)**. Caso venham a
ser liberados futuramente por ordem expressa do titular, nunca entrarao no historico
Git e serao distribuidos separadamente com `SHA-256` oficial e licenca dedicada.
