# `SPEC_ECBT_UNIVERSAL_CORE` - Nucleo Universal Agnostico Prometheus / ProSys (`v1.0`)

> **Principio arquitetural:** o nucleo de inferencia e abstrato e agnostico a qualquer regiao, legislacao, area profissional, idioma ou usuario.
> **Escopo:** Contrato arquitetural unico valido para a familia **Prometheus / ProSys** (do runtime local `a10-Fast 206M` e arquitetura modular `VCM-M0 1,3B` ate a meta de arquitetura `VCM-13T`), distribuido sob Licenciamento Dual (`AGPL-3.0-only` + Licenca Comercial / Enterprise ECBYTS; veja `LICENSE` e `LICENSE-DUAL.md`).

---

## 1. Arquitetura em Camadas Desacopladas

```mermaid
flowchart TB
    IN["Entrada Agnóstica\n(Mensagem + AccessContext: principal, roles, as_of_utc, locale)"]
    PR["1. Roteador Universal de Cartuchos\nUniversalPartitionPolicyRouter\n(ACL/RBAC → Vigência Temporal → Precedência → Conflito Fail-Closed)"]
    VR["2. Registro Aberto de Verificadores\nVerifierRegistry (ABI Plugável por Área/Locale)\n(Lógica note-1 · Matemática · Código · Regras Regulatórias)"]
    CORE["3. Núcleo Neural Neutro (ECBT-Core)\nSem país, lei, moeda, empresa ou idioma chumbado\n(a10-Fast 206M · VCM-M0 1,3B · VCM-13T)"]
    DF["4. Auditor Estrutural DFree(D) + Merkle\nProva em runtime que support(saída) ∩ D = ∅\npara QUALQUER conjunto D revogado ou não autorizado"]
    OUT["Saída Padronizada com Proveniência\nCHECKED | GROUNDED | PROSE + Locale Adapter + Audit Receipt"]

    IN --> PR --> CORE
    IN --> VR --> OUT
    CORE --> DF --> OUT
```

---

## 2. Os 8 Contratos Inegociáveis do Núcleo Universal

| # | Dimensão Abstrata | Contrato Executável (`ECBT-Core`) | Implementação Atual / Status |
| :---: | --- | --- | --- |
| **1** | **Região & Jurisdição** | Cartuchos tipados por `scope="jurisdiction"` + `namespace` ISO (`iso3166:BR`, `iso3166:EU`, `iso3166:US-CA`). Zero código de país ou moeda no núcleo neural. | `CartridgeManifest` em [universal_policy.py](../ecbt_vcm/universal_policy.py) |
| **2** | **Legislação & Conformidade** | Em vez de codificar LGPD/GDPR/HIPAA no motor, o núcleo fornece **4 primitivas universais**: Unlearning `O(1)`, certificado `DFree(D)` multi-partição, redação PII por pacote regional e execução *local-first*. | `certify_multi_partition_dfree` + `CleanRoomGuard` |
| **3** | **Área / Domínio Profissional** | Qualquer especialidade (engenharia, medicina, contabilidade, direito, programação, meio ambiente) entra como **Cartucho (`scope="domain"`) + Plugin de Verificador (`VerifierPlugin`)**, nunca acoplado ao núcleo. | `VerifierRegistry` em [verifier_registry.py](../ecbt_ai/verifier_registry.py) |
| **4** | **Usuário & Inquilino (`Multi-Tenant`)** | 4 escopos fisicamente disjuntos (`base` · `tenant` · `user` · `session`) com checagem **RBAC/ABAC antes do lookup** (cartucho sem permissão nunca é lido) e esquecimento `O(1)` por usuário/documento. | `AccessContext` + `UniversalPartitionPolicyRouter` |
| **5** | **Tempo & Vigência (`Temporal Validity`)** | Todo cartucho carrega `valid_from_utc` e `valid_to_utc` (ISO-8601). Consultas avaliam `as_of_utc`: normas vencidas ou futuras são excluídas deterministicamente sem misturar versões. | Filtro temporal em `UniversalPartitionPolicyRouter.resolve()` |
| **6** | **Precedência & Conflitos (`Policy Lattice`)** | Cartuchos ativos são ordenados por `priority`. Se dois cartuchos ativos do **mesmo escopo e mesma prioridade** colidirem sem regra de desempate, o roteador aciona **`fail_closed_abstain=True`** e lista o conflito. | Detector de conflito determinístico em `PolicyDecision` |
| **7** | **Idioma, Escrita & `Locale`** | Protocolo de chat agnóstico (migrar de `Usuário:`/`Assistente:` para marcadores neutros no próximo SFT `2.048`); normalização Unicode `NFKC + casefold()` (`ß`, turco, CJK, RTL); moeda/decimal/unidades isolados em `LocaleContext`. | `canonicalize_span` (`casefold`) + `LocaleContext` |
| **8** | **Proveniência & Portabilidade** | Toda resposta declara explicitamente **`CHECKED`** (verificador/circuito formal), **`GROUNDED`** (cartucho assinado `Merkle + DFree`), ou **`PROSE`** (geração neural livre). Mesmo contrato arquitetural escala do runtime local `206M` ate a meta de arquitetura `VCM-13T`. | `ProvenanceLevel` + `VerifierRegistry` + `DFreeCertificate` |

---

## 3. Regra de Ouro de Isolamento (`DFree(D)` Universal)

Para qualquer requisição com conjunto de partições proibidas ou revogadas $D = D_{\text{revogadas}} \cup D_{\text{expiradas}} \cup D_{\text{sem\_permissao}}$:
1. O roteador bloqueia `D` **antes** de qualquer acesso à tabela VCM;
2. Para partições revogadas fisicamente em `O(1)`, o auditor `certify_multi_partition_dfree(model, D, preserved_digests)` prova em runtime que:
   - $\max_{w \in D} |w| = 0.0$ em tabela VCM, máscara `slot_active`, `Bloom-Gate`, `partition_adapters` e módulos anexados;
   - Cada partição preservada fora de `D` mantém **SHA-256 bit-idêntico** antes e depois da revogação (`collateral_damage == 0.0` medido, nunca literal).

---

## 4. Evolucao Arquitetural (Separacao Nucleo Neural vs Verificadores)

- **Implementado no nucleo aberto:** `universal_policy.py` + `verifier_registry.py` + `canonicalize_span(casefold)` + auditoria `DFree(D) = 0.0` em `ecbt_vcm/dfree_auditor.py` + runtime nativo `ecbt_runtime_rs/` (`Q4_0` com verificacao `SHA-256` e tolerancia de paridade `< 1e-4`).
- **Proximas etapas de protocolo:** migracao gradual de delimitadores de turno para marcadores neutros de papel e expansao de plugins de verificacao deterministicos por dominio (`CHECKED`).
- **Meta de arquitetura (`VCM-M0` -> `VCM-13T`, roadmap futuro):** escalar o roteador VCM nativamente sobre `CartridgeManifest` multi-escopo com multiplos cartuchos ativos simultaneamente (`base + jurisdiction + domain + tenant + user`).
